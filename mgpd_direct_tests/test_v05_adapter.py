"""Compare genuine v05 processing over a legacy readout mock and the direct wire model."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from calibration_campaign.backend import Stand
from calibration_campaign.campaign import Campaign
from calibration_campaign.counting import Counts, maj_table, pick_target
from calibration_campaign.scans import Scanner, noise_features
from calibration_campaign.scurve_v05 import ScurveScanner
from calibration_campaign.settings import Limits, Settings, SPECS, prepare
from calibration_campaign.storage import Store
from comparator_characterization.hardware import MGPDMeasurementBackend, ShotExecutionResult
from comparator_characterization.models import NoiseScanSettings
from lfsr_decoder import LFSRDecoder
from pixel_matrix import PX_FIELDS

from mgpd_direct.engine import MeasurementEngine, Mode, SessionState
from mgpd_direct.matrix import MIFI_FIELDS
from mgpd_direct.protocol import SafetyError
from mgpd_direct.simulator import Simulator, fixture_snapshot
from mgpd_direct.v05_adapter import DirectAdapter


PIXELS = ((16,0),(17,0),(16,31),(31,31))
WIDTH = 64
GLOBALS = tuple(range(544,544+WIDTH))
TRIM = (16,)*len(PIXELS)
MODE = ('CMP_B',300)
DECODER = LFSRDecoder(16)
RAW = {count:word for word,count in DECODER._decode_tables['left'].items()}


def expected_word(column, row, channel, threshold, local_trim, bias, signal):
    center = 574 + column % 3 + row % 2 + (local_trim-16)//4 + abs(bias-300)//100
    delta = abs(threshold-center)
    noise = max(0, 40 - 2*delta*delta)
    charge = min(900,max(0,120*(19-delta))) if signal else 0
    return RAW[noise+charge]


def fixture_detector(exposure):
    """Use on-wire programmed G/NUM/CTRL to generate the reference words."""
    pair = lambda address: exposure.kipix[address] + ((exposure.kipix[address+1] >> 4) & 3)*256
    bias = pair(0x14)
    channels = [[],[],[]]
    for pos, px in enumerate(exposure.pixels):
        r,c = divmod(pos,32)
        for i in range(3):
            value = 0xffff
            if c>=16 and px & 256:
                value = expected_word(c,r,i,pair(0x20-i*2),px>>(12+5*i)&31,bias,
                                      exposure.stimulus and bool(px & 1024))
            channels[i].append(value)
    return channels


class LegacyWireFixture:
    """Stand._read_selected runs against the original GET_PIXEL packed-word contract."""
    kind = 'simulated_legacy_wire'

    def __init__(self):
        native = object.__new__(MGPDMeasurementBackend)
        native.settings = NoiseScanSettings()
        native._decoder = DECODER
        native.client = SimpleNamespace(connection_generation=1)
        self.stand = Stand(native, {'masked':()}, None, Limits(pixels=PIXELS), compact=True)
        self.native = native
        self.calls = 0

    def acquire(self, mode, upper, trim, threshold, pixels, *, amplitude=None, signal=False, tile=(), settle=None):
        spec = SPECS[mode[0]]
        selected = {'low':0,'mid':1,'high':2}[spec.inferred_counter_key]
        lookup = dict(zip(PIXELS,trim))
        self.calls += 1
        self.native.client.get_pixel_word = lambda row,col,**_: (
            int(expected_word(col,row,selected,threshold,lookup[col,row],mode[1],signal and (col,row) in tile))
            << (selected*16))
        result = ShotExecutionResult(None,None,None if signal else 0,1000 if signal else 0,
                                     'fixture_nominal', {'origin':'SIMULATED'})
        self.native.prepare_readout = lambda pixels,request: (tuple(pixels),result)
        req = SimpleNamespace(n_injections=1000 if signal else None,shutter_duration_s=.01)
        return self.stand._read_selected(pixels,req,spec)


def setup(mode=Mode.DIRECT_FAST):
    settings = replace(Settings(), enable_live_gui=False, enable_pipeline=False, generate_plots=False,
                       scurve_search_step=4, scurve_fine_repeats=2, scurve_fine_repeats_max=2)
    limits = Limits(pixels=PIXELS, globals=GLOBALS, trims=(0,16,31), pilot_points=8, query_points=8,
                    verify_points=8, signal_points=8)
    prepared = prepare(settings, limits)
    snap = fixture_snapshot()
    model = Simulator(snap,source=fixture_detector)
    direct = DirectAdapter(MeasurementEngine(mode,simulator=model,snapshot=snap),prepared,settings,limits)
    return direct,settings,limits,prepared


class BridgeTests(TestCase):
    def test_pixel_fields_and_lfsr_consistent_with_original(self):
        self.assertEqual(MIFI_FIELDS,{k[3:]:(v.offset,v.width) for k,v in PX_FIELDS.items()})

    def test_both_direct_modes_match_legacy_word_order_in_all_windows(self):
        for mode in (Mode.DIRECT_COMPAT,Mode.DIRECT_FAST):
            direct,_,_,p=setup(mode)
            legacy=LegacyWireFixture()
            for comp in ('CMP_B','CMP_C','CMP_D'):
                for signal in (False,True):
                    opts = dict(amplitude=0, signal=signal,tile=PIXELS)
                    x=direct.acquire((comp,300),p['upper'][comp],TRIM,574,PIXELS[::-1],**opts)
                    y=legacy.acquire((comp,300),p['upper'][comp],TRIM,574,PIXELS[::-1],**opts)
                    for field in ('raw','flags','count'):
                        np.testing.assert_array_equal(getattr(x,field),getattr(y,field))
                    self.assertEqual(x.details['get_pixel_requests'],0)
                    self.assertEqual(y.details['get_pixel_requests'],4)
                    self.assertEqual(x.details['nominal_injections'],1000 if signal else None)
            self.assertTrue(direct.engine.staged.preserves_other_half(direct.engine.snapshot))
            self.assertEqual(direct.engine.simulator.exposures,6)
            direct.close()

    def test_mask_and_subset_does_not_change_physical_matrix(self):
        direct,_,_,p=setup()
        direct.native.bad_pixels=frozenset({(17,0)})
        a=direct.acquire(MODE,p['upper']['CMP_B'],TRIM,575,PIXELS)
        matrix=direct.engine.simulator.matrix
        b=direct.acquire(MODE,p['upper']['CMP_B'],TRIM,575,((31,31),))
        self.assertEqual(len(b.count),1)
        self.assertEqual(a.raw[-1],b.raw[0])
        self.assertEqual(matrix,direct.engine.simulator.matrix)
        self.assertEqual(a.flags[1],4)
        self.assertFalse(matrix[17] & (0x100|0x400))
        with self.assertRaises(SafetyError):
            direct.native.client.set_pixel_cfg(0,15,0)

    def test_adaptive_noise_and_maj_match(self):
        direct,s,l,p=setup()
        output=[]
        center=p['voltage']['CMP_B'][575]
        g=(569,574,578,584)
        for backend in (LegacyWireFixture(),direct):
            with Store(':memory:') as db:
                scanner=Scanner(backend,db,p,s,l)
                profile=scanner.noise('noise',MODE,TRIM,23,2,center=float(center))
                fit=noise_features(profile)
                measures=[]
                for k in (0,16,31):
                    br=scanner.count_scan(f'num{k}',MODE,(k,)*4,g)
                    measures.append(br.aggregate()[0])
                cube=np.zeros((4,32,len(g)))
                cube[:,(0,16,31),:]=np.asarray(measures).transpose(2,0,1)
                rows,votes,*_=maj_table(Counts(cube,np.zeros_like(cube),np.zeros_like(cube)),g,
                                       p['voltage']['CMP_B'][list(g)],float(center))
                output.append((db.present('noise'),profile.counts,fit,pick_target(rows),votes))
        a,b=output
        self.assertEqual(a[0],b[0])
        np.testing.assert_allclose(a[1],b[1],equal_nan=True)
        for k in ('center','width','saturated'):
            np.testing.assert_allclose(a[2][k],b[2][k],equal_nan=True)
        self.assertEqual(a[3],b[3])
        np.testing.assert_array_equal(a[4],b[4])
        self.assertTrue(np.isfinite(a[2]['center']).any())

    def test_adaptive_scurve_three_stages_match(self):
        direct,s,l,p=setup()
        c=p['voltage']['CMP_B'][575]
        outputs=[]
        for backend in (LegacyWireFixture(),direct):
            with Store(':memory:') as db:
                scanner=Scanner(backend,db,p,s,l)
                ScurveScanner(scanner).acquire('s',MODE,TRIM,PIXELS,0,np.full(4,c),1000,
                                               noise_width=np.full(4,1.))
                props,data=db.get('scurve_state/s')
                outputs.append((props['totals'],data,{n:db.present(n) for n,_ in db.scan_docs()}))
        a,b=outputs
        self.assertEqual(a[2],b[2])
        self.assertTrue({'s/search','s/sig','s/bg_sparse'} <= a[2].keys())
        self.assertTrue(a[0]['signal_frames']>0 and a[0]['background_frames']>0)
        for k in a[1]:
            if a[1][k].dtype.kind in ('U','S'):
                np.testing.assert_array_equal(a[1][k],b[1][k])
            else:
                np.testing.assert_allclose(a[1][k],b[1][k],equal_nan=True)

    def test_peripheral_current_selection_from_original_kpx_method(self):
        direct,s,l,p=setup()
        got=[]
        center=float(p['voltage']['CMP_B'][575])
        for backend in (LegacyWireFixture(),direct):
            with Store(':memory:') as db:
                scanner=Scanner(backend,db,p,replace(s,noise_profile='strict'),l)
                for bias in (100,300):
                    fit=noise_features(scanner.noise(f'p{bias}',('CMP_B',bias),TRIM,32,2))
                    db.put(f'current_pilot/B{bias}',{'target':center,'method':'fixture'},
                           center=fit['center'],width=fit['width'],saturated=fit['saturated'])
                    db.put(f'map/B{bias}/count2_reserve16',{},codes=np.array(TRIM))
                got.append(Campaign.optimal_current(SimpleNamespace(store=db, limits=l),'CMP_B'))
                self.assertEqual(len(db.get('selected_current/CMP_B')[0]['rows']),2)
        self.assertEqual(got,[300,300])

    def test_resume_uses_sqlite_and_new_connection_no_repeat_of_saved_frame(self):
        direct,s,l,p=setup()
        new,_,_,_=setup()
        u=p['upper']['CMP_B']
        grid=(572,575,578)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'r.sqlite'
            with Store(path) as db:
                db.scan('seed',dict(mode=MODE,trim=TRIM,pixel_indices=list(range(4)),grid=grid,repeats=1,
                    upper=u,window='AB',amplitude=None,signal=False,tile=(),settle=None,source=direct.kind))
                first=db.take('seed',grid[0],0,4,lambda:direct.acquire(MODE,u,TRIM,grid[0],PIXELS),direct.kind)
                direct.engine.link.faults.append((b'SPI READ CMD 86','disconnect'))
                with self.assertRaises(EOFError):
                    db.take('seed',grid[1],0,4,lambda:direct.acquire(MODE,u,TRIM,grid[1],PIXELS),direct.kind)
                self.assertEqual(direct.engine.state,SessionState.FAULT)
                self.assertEqual(db.present('seed'),{(grid[0],0)})
                self.assertEqual(db.failure_count(),1)
                failed_attempt=direct.engine.last_attempt
            with Store(path) as db:
                profile=Scanner(new,db,p,s,l).scan('seed',MODE,TRIM,grid,1)
                self.assertEqual(db.present('seed'),{(g,0) for g in grid})
                self.assertEqual(new.engine.simulator.exposures,2)
                saved=db.frame('seed',grid[0],0)
                self.assertEqual(saved.details['attempt_id'],first.details['attempt_id'])
                self.assertNotEqual(db.frame('seed',grid[1],0).details['attempt_id'],failed_attempt)
                self.assertNotEqual(new.engine.generation,first.details['connection_generation'])
                self.assertTrue(np.isfinite(profile.counts).all())
