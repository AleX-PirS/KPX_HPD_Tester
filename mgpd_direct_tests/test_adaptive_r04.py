"""Integration with the unchanged v05 runner and local fragmented Baget peers."""
from contextlib import contextmanager, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import socket
import sqlite3
from threading import Thread
import time
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from calibration_campaign.settings import Limits, Settings
from calibration_campaign.monitor_data import Reader

from mgpd_direct.adaptive import PIXEL_POLICY, adaptive_driver, pixel_policy, verify_resume
from mgpd_direct.duration_model import Workload
from mgpd_direct.matrix import unpack_config, pack_counter
from mgpd_direct.protocol import SafetyError, SpiClocks
from mgpd_direct.sequence_plan import BIAS_CODES, DACS, RunOptions
from mgpd_direct.probes import FEATURES, probe_options

import test_sequence as fixture
from test_v05_adapter import fixture_detector

_KIPIX = bytearray(fixture.KIPIX)
_KIPIX[0x14:0x18] = bytes.fromhex('2c 93 bc a3') # BIAS=300/TR=3, VB5=700
KIPIX = bytes(_KIPIX)


class AdaptivePeer(fixture.SequencePeer):
    def __init__(self, ctl, data, fault='', positive=True):
        super().__init__(ctl, data, fault)
        self.kipix = bytearray(KIPIX)
        self.matrix = fixture.MAP.words
        self.positive = positive
        self.fifo = None
        self.dropped = False
        self.shot_images = []

    def reply(self, body):
        if self.fault == 'partial_fifo' and len(self.shots) == 2 and body.startswith(b'SPI READ CMD 86'):
            self.dropped = True
            super().reply(body[:137])
            self.ctl.shutdown(socket.SHUT_WR)
            return
        super().reply(body)

    def _read(self, opcode, address):
        if opcode not in (85, 86, 87):
            return super()._read(opcode, address)
        if opcode == 85:
            self.shot_images.append(self.matrix)
            exposure = SimpleNamespace(kipix=self.kipix, pixels=self.matrix, stimulus=bool(self.ctrl))
            if self.positive:
                self.fifo = tuple(pack_counter(words) for words in fixture_detector(exposure))
            else:
                self.fifo = (bytes([255])*2048,)*3
        super()._read(opcode, address)
        return self.fifo[opcode-85]

    def _write(self, opcode, address, data):
        if opcode == 120:
            assert data.endswith(b'\x0d\x90\x0d\x90')
            self.matrix = unpack_config(data[:-4])
            assert self.matrix[0::32] == fixture.MAP.words[0::32]
            assert all(v == fixture.MAP.words[i] for i,v in enumerate(self.matrix) if i % 32 < 16)
            self.cfg.append(data)
            self.icr = 0x17950000
            return
        if opcode == 18:
            assert 0x8014 <= address <= 0x802F and address not in (0x8016, 0x8017)
            self.kipix_writes.append((address, data[0]))
            self.kipix[address-0x8000] = data[0]
            return
        return super()._write(opcode, address, data)


@contextmanager
def adaptive_peer(fault='', positive=True):
    a,b = socket.socketpair()
    c,d = socket.socketpair()
    peer = AdaptivePeer(b,d,fault,positive)
    thread = Thread(target=peer.serve, daemon=True)
    thread.start()
    try:
        accelerated = SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: None)
        with patch('socket.create_connection', side_effect=[fixture.FragmentedControl(a), c]) as dial, \
             patch('mgpd_direct.sequence.time', accelerated):
            yield peer, dial
    finally:
        a.close()
        c.close()
        thread.join(timeout=3)
        if peer.err or thread.is_alive():
            raise AssertionError(peer.err or 'synthetic local peer did not finish')


class AdaptiveTests(TestCase):
    setUp = fixture.CommissionTests.setUp
    approve = fixture.CommissionTests.approve
    start = fixture.CommissionTests.start
    plan = fixture.CommissionTests.plan
    grant = fixture.CommissionTests.grant

    def qualify(self, recovery=False):
        for stage in ('diagnose','configure','clock','background','signal'):
            with fixture.local_peer():
                self.start(stage, recovery_note=self.note if recovery and stage=='diagnose' else None)
            self.approve()
        with adaptive_peer():
            self.start('baseline')
        self.approve()
        path = self.plan(fixture.SequencePlan((fixture.Point('one'),fixture.Point('two'))))
        with adaptive_peer():
            self.start('trial',path,trial_note=self.note)
        self.approve()
        for field in DACS:
            self.grant('dac:'+field, BIAS_CODES if field == 'DAC_CMP_BIAS_LSB' else range(1024))
        for field, codes in PIXEL_POLICY.items():
            self.grant('pixel:'+field,codes)
        for comp in 'ABCD':
            self.grant(f'num:CMP{comp}_TR',range(32))

    def campaign(self, tag, *, resume=None, positive=True, fault='', stop=None):
        limits = Limits(pixels=((16,0),(17,0)), globals=tuple(range(570,581)), trims=(0,16,31),
                        pilot_points=3,query_points=3,verify_points=3,signal_points=3)
        settings = replace(Settings(), chip_id='SIMULATED_BAGET', single_comparator='CMP_D',
                           reference_policy='refresh', noise_profile='bounded', results_dir=str(self.root/tag),
                           enable_live_gui=False, enable_pipeline=True, generate_plots=False, preview_figures=False,
                           reference_global_code_min=570, reference_global_code_max=580, reference_anchor_expand=False,
                           export_analysis_archive=False)
        with adaptive_peer(fault, positive) as (peer,dial), redirect_stdout(StringIO()):
            result = self.work.run_adaptive(authorize='adaptive',options=RunOptions(),state_root=self.owner,
                simulation=True, factory=lambda source, grants: adaptive_driver(settings=settings,limits=limits,
                    mode='full_single', source=source, grants=grants, resume=resume, stop=stop, currents=(300,)))
        self.assertEqual(dial.call_count, 2)
        self.assertEqual([x.args[0][1] for x in dial.call_args_list],[7756,7757])
        self.assertEqual(bytes(peer.kipix),KIPIX)
        self.assertEqual(peer.matrix,fixture.MAP.words)
        self.assertNotIn(b'GOODBYE\r\n',peer.rx)
        return result, peer

    def test_two_full_v05_runs_choose_different_next_requests_from_wire_counts(self):
        self.qualify()
        a, pa = self.campaign('hits')
        self.approve()
        b, pb = self.campaign('nohits', positive=False)
        paths = [Path(result['adaptive']['path']) for result in (a,b)]
        def sequence(path):
            with sqlite3.connect(path/'raw'/'campaign.sqlite') as db:
                return db.execute('select scan,global_code,repeat,status from attempts order by id').fetchall()
        sa,sb = map(sequence,paths)
        self.assertNotEqual(sa,sb)
        self.assertNotEqual([r[1] for r in sa],[r[1] for r in sb])
        self.assertTrue(any(row[2] == 1 for row in sa))
        self.assertFalse(any(row[2] == 1 for row in sb))
        self.assertTrue(pa.cfg and pb.cfg)
        for result,path in zip((a,b),paths):
            doc = json.loads((path/'metadata'/'campaign.json').read_text())
            self.assertEqual(doc['acquisition_status'],'complete')
            self.assertTrue(doc['source'].startswith('local_baget_simulation_'))
            self.assertEqual(doc['source'],result['adaptive']['source'])
            monitor = Reader().read(path,path.parent.parent,('CMP_D',300))
            self.assertEqual(monitor['meta']['source'],doc['source'])
        with self.assertRaises(SafetyError):
            verify_resume(paths[0],'baget_v200_direct_incompatible')

    def test_partial_fifo_stops_then_v05_resumes_after_fresh_accepted_baseline(self):
        self.qualify()
        with self.assertRaises((EOFError, OSError)):
            self.campaign('resume', fault='partial_fifo')
        path, = (self.root/'resume'/'campaigns').iterdir()
        with sqlite3.connect(path/'raw'/'campaign.sqlite') as db:
            complete, = db.execute('select scan,global_code,repeat,metadata from shots').fetchall()
            self.assertEqual(db.execute("select count(*) from attempts where status='failed'").fetchone()[0],1)
        failed = self.work._attempts()[-1]
        self.assertEqual(len(list(failed.glob('*.frame'))), 1)
        self.assertTrue(self.work.status()['recovery_required'])
        with patch('socket.create_connection') as dial, self.assertRaises(SafetyError):
            self.work.run_adaptive(authorize='adaptive',options=RunOptions(),factory=lambda *_: None,state_root=self.owner)
        dial.assert_not_called()
        self.qualify(recovery=True)
        result, _ = self.campaign('resume',resume=path)
        self.assertEqual(Path(result['adaptive']['path']),path)
        with sqlite3.connect(path/'raw'/'campaign.sqlite') as db:
            existing = db.execute('select scan,global_code,repeat,metadata from shots where scan=? and global_code=? and repeat=?',
                                  complete[:3]).fetchone()
            self.assertEqual(existing,complete)
            self.assertEqual(db.execute("select count(*) from attempts where status='failed'").fetchone()[0],1)

    def test_probe_executes_without_candidate_grant_and_admits_only_on_measured_review(self):
        self.qualify()
        cap, = probe_options('25_5').capabilities - {'sequence'}
        self.assertNotIn(cap, self.work.status()['grants'])
        with adaptive_peer() as (peer,dial):
            result = self.work.run_probe('25_5',authorize='probe',state_root=self.owner)
        self.assertEqual(dial.call_count,2)
        self.assertEqual(len(peer.shots),4)
        self.assertEqual([p['arm'] for p in result['probe']['frames']],['reference']*2+['candidate']*2)
        self.assertIn(b'SPI READ CMD 85 ADDR 4660 SIZE 2048 FRQ 5 MHz\r\n',peer.rx)
        with self.assertRaises(SafetyError):
            self.work.review(self.note,decision='pass',reference='fixture',accepted_probe='hold_fclk')
        with self.assertRaisesRegex(SafetyError,'positive known-signal'):
            self.work.review(self.note,decision='pass',reference='test simulation only',accepted_probe='25_5')
        self.work.review(self.note,decision='pass',reference='test simulation only')
        self.assertNotIn(cap,self.work.status()['grants'])
        self.assertNotIn('fast:hold_fclk',self.work.status()['grants'])

    def test_v05_contract_full_and_grouped_injection_with_dynamic_num(self):
        self.qualify()
        settings = replace(Settings(), enable_live_gui=False)
        limits = Limits()
        results = []

        def verify_contract(mode, *, backend, **_):
            pixels = backend.pixels
            upper = backend.prep['upper']['CMP_D']
            trim = (16,)*len(pixels)
            groups = tuple(p for p in pixels if p[0] < 20 and p[1] < 4)
            results.append(backend.acquire(('CMP_D',300),upper,trim,575,pixels,
                                            amplitude=0, signal=True, tile=pixels))
            local = tuple(31 if p in groups else 16 for p in pixels)
            results.append(backend.acquire(('CMP_D',300),upper,local,575,groups,
                                            amplitude=0, signal=True, tile=groups))
            self.assertEqual(len(results[0].raw),len(pixels))
            self.assertEqual(len(results[1].raw),len(groups))
            return self.root/'contract'

        with adaptive_peer() as (peer,dial), patch('calibration_campaign.execute',verify_contract):
            self.work.run_adaptive(authorize='adaptive',options=RunOptions(),state_root=self.owner,simulation=True,
                factory=lambda source, grants: adaptive_driver(settings=settings,limits=limits,mode='scurves',
                                                                source=source,grants=grants))
        self.assertEqual(dial.call_count,2)
        mask = (1 << 8) | (1 << 10)
        full, grouped = peer.shot_images
        self.assertGreater(sum((word&mask)==mask for word in full),490)
        self.assertEqual(sum((word&mask)==mask for word in grouped),len(results[1].raw))
        self.assertEqual(grouped[16] >> 12 & 31,31)
        self.assertEqual(grouped[31] >> 12 & 31,16)
        self.assertEqual(results[1].details['nominal_injections'],1000)
        self.assertIsNone(results[1].details['actual_injections'])

    def test_stop_file_prevents_first_shutter_and_leaves_confirmable_result(self):
        self.qualify()
        marker = self.root/'STOP'
        marker.write_text('operator stop',encoding='ascii')
        result, peer = self.campaign('stop',stop=marker)
        self.assertEqual(result['adaptive']['status'],'stopped_at_point_boundary')
        self.assertEqual(peer.shots,[])
        self.assertEqual(peer.cfg,[])
        self.assertEqual(self.work.status()['next'],['review'])


class R04PolicyTests(TestCase):
    def test_grants_and_pixel_field_semantics(self):
        matrix = fixture.MAP.update_owned({(0,16):fixture.MAP.words[16] | 1024})
        with self.assertRaisesRegex(SafetyError,'pixel:TST_EN'):
            pixel_policy({})(fixture.MAP,matrix)
        self.assertTrue(pixel_policy({'pixel:TST_EN':{1}})(fixture.MAP,matrix))
        wrong_gain = fixture.MAP.update_owned({(0,16):fixture.MAP.words[16] | 5})
        with self.assertRaisesRegex(SafetyError,'unsupported code 5'):
            pixel_policy({'pixel:GAIN':{5}})(fixture.MAP,wrong_gain)

    def test_each_probe_changes_one_capability_and_duration_is_calculated(self):
        for feature in FEATURES:
            with self.subTest(feature=feature):
                self.assertEqual(len(probe_options(feature).capabilities-{'sequence'}),1)
        reference = Workload().estimate()
        candidate = Workload().estimate(SpiClocks(5,5,5))
        self.assertEqual(candidate['origin'],'CALCULATED_SCENARIO')
        self.assertAlmostEqual(reference['ms_per_frame_by_operation']['matrix_cfg'],32.824)
        self.assertAlmostEqual(reference['ms_per_frame_by_operation']['counter_fifo'],49.224)
        self.assertAlmostEqual(candidate['ms_per_frame_by_operation']['counter_fifo'],9.8448)
        grouped = Workload(i2c_commands_per_bank=9, i2c_cycles_per_bank=432).estimate()
        self.assertEqual(reference['exchanges_per_frame']-grouped['exchanges_per_frame'],42)
