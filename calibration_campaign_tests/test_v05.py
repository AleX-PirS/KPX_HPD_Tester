"""S-curve planning, metrology and raw acquisition tests without hardware."""

from collections import Counter
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from calibration_campaign import run_scurves
from calibration_campaign.backend import Emulator, Frame, INVALID_DECODE, READ_ERROR, SATURATED, VALID
from calibration_campaign.monitor_data import Reader, interpret
from calibration_campaign.observations import Origin, read_slots
from calibration_campaign.pipeline import pipeline
from calibration_campaign.scans import Scanner
from calibration_campaign.scurve_estimation import observations, transition
from calibration_campaign.scurve_plan import Point, mask_intervals, plan_pixel
from calibration_campaign.scurve_v05 import ScurveScanner
from calibration_campaign.settings import Limits, Settings, prepare
from calibration_campaign.storage import Store


MODE=("CMP_B",600)
SMALL=((16,0),(17,0),(18,0),(19,0))
G=np.arange(1023,-1,-1)


def raw_shape(g,center,extent,*,width=4.,peak=420.,sigma=1.6):
    sign=1 if g>=center else -1
    height=812. if sign>0 else 617.
    return round(height*np.clip((extent-abs(g-center))/width,0,1)+peak*np.exp(-.5*((g-center)/sigma)**2))


class TestHeads:
    kind="emulator"

    def __init__(self,pixels,shape=None,fault=None):
        self.where={p:j for j,p in enumerate(pixels)}
        self.calls=[]
        self.count=Counter()
        self.shape=shape or (lambda g,j: raw_shape(g,512+12*(j%4),77+3*(j%3)))
        self.fault=fault

    def acquire(self,mode,upper,trim,code,pixels,*,amplitude=None,signal=False,tile=(),**kwargs):
        self.calls.append((code,tuple(pixels),signal,tuple(tile)))
        values=[]
        flags=[]
        for p in pixels:
            j=self.where[p]
            self.count[code,j,signal]+=1
            r=self.count[code,j,signal]
            c=self.shape(code,j) if signal else 0
            flag=VALID
            if self.fault:
                c,flag=self.fault(code,j,r,signal,c)
            values.append(c)
            flags.append(flag)
        y=np.array(values,dtype=np.uint16)
        return Frame(y,y.copy(),np.array(flags,dtype=np.uint8),dict(get_pixel_requests=len(y),
            upo_acquisition_attempt_count=1,exposure_s=.010,connection_generation=1))


def setup(pixels=SMALL,**options):
    settings=Settings(generate_plots=False,export_analysis_archive=False,enable_live_gui=False,
                      preview_every=0,**options)
    limits=replace(Limits(),pixels=pixels)
    p=prepare(settings,limits)
    p["voltage"][MODE[0]]=np.arange(1024,dtype=float)*.5
    return settings,limits,p


def scan(db,settings,limits,prep,dev,centers=None, *, source=True):
    n=len(limits.pixels)
    center=np.array(centers) if centers is not None else 512+12*(np.arange(n)%4)
    width=np.full(n,.8)
    bounds=np.column_stack((center-4,center+4)) if source else None
    sc=Scanner(dev,db,prep,settings,limits)
    return ScurveScanner(sc).acquire("s",MODE,np.full(n,16),limits.pixels,0,
        center*.5,float(np.mean(center)*.5),noise_width=width,noise_bounds=bounds,
        noise_source="measured_same_map" if source else None)


class PlanTests(TestCase):
    def test_exact_zero_to_plateau_and_confirmed_margin(self):
        g=np.arange(712,408,-8)
        y=np.zeros(len(g))
        y[(g<=640)&(g>=448)]=900
        y[g==648]=237
        y[g==552]=1300
        p=plan_pixel(g,g*.5,y,np.ones(len(g)),np.zeros(len(g),bool),G,np.arange(1024)*.5,
                     center=276.,noise_bounds=(546,558))
        self.assertEqual(p.anchors[:4],(656,640,560,664))
        self.assertEqual(p.intervals[-1],(632,664))
        self.assertEqual(p.classes[g.tolist().index(648)],Point.TRANSITION)
        self.assertEqual(p.kind,"SEPARATED")
        y[g==648]=900
        p=plan_pixel(g,g*.5,y,np.ones(len(g)),np.zeros(len(g),bool),G,np.arange(1024)*.5,
                     center=276.,noise_bounds=(546,558))
        self.assertEqual(p.intervals[-1],(640,664))

    def test_unknown_coarse_records_are_not_zero_or_plateau(self):
        g=np.array([1023,1015,1007,999,991,983,975,967,959,0])
        y=np.array([0,0,np.nan,65534,825,832,500,0,0,0])
        sat=y==65534
        reason=np.where(np.isfinite(y),1,Origin.INVALID)
        p=plan_pixel(g,g*.5,y,reason,sat,G,np.arange(1024)*.5,center=492.,noise_bounds=None)
        self.assertEqual(p.classes[2],Point.INVALID)
        self.assertEqual(p.classes[3],Point.SATURATION)
        self.assertEqual(p.kind,"CONTINUOUS")
        self.assertGreaterEqual(p.bounds[1],1015)

    def test_actually_measured_voltage_reentry_widens_interval(self):
        g=np.r_[G[::8],0]
        v=np.arange(1024)*.5
        y=np.array([raw_shape(code,512,77) for code in g])
        v[605]=v[570]
        p=plan_pixel(g,v[g],y,np.ones(len(g)),np.zeros(len(g),bool),G,v,
                     center=256.,noise_bounds=(508,516))
        self.assertGreaterEqual(p.bounds[1],605)
        self.assertTrue(mask_intervals(G,p.intervals)[G==605].all())


class ShapeTests(TestCase):
    def test_common_plan_with_temporarily_absent_pixels(self):
        cfg,limits,prep=setup()
        dev=TestHeads(SMALL)
        with Store(":memory:") as db:
            profile,info=scan(db,cfg,limits,prep,dev)
            self.assertEqual([x[0] for x in dev.calls[:129]],[*range(1023,0,-8),0])
            self.assertTrue(all(x[1]==SMALL for x in dev.calls[:129]))
            self.assertTrue(all(x[3]==SMALL for x in dev.calls))
            self.assertTrue(info["physical_complete"].all())
            self.assertTrue(info["profile_complete"].all())
            self.assertTrue((info["detail_mode"]=="SEPARATED").any())
            self.assertTrue(np.all(info["plateau"][0]<info["plateau"][1]))
            self.assertGreater(np.nanmax(info["central_signal_max"]),np.nanmax(info["plateau"]))
            self.assertTrue((info["additional_repeats"]==0).all())
            for i,intervals in enumerate(info["intervals"]):
                bands=[(lo,hi) for lo,hi in intervals if lo>=0]
                require=mask_intervals(profile.codes,bands)
                self.assertTrue(np.isfinite(profile.counts[require,:2,i]).all())
                if len(bands)>1:
                    paid=np.isfinite(profile.counts[:,0,i]); active=np.flatnonzero(paid)
                    self.assertTrue((np.diff(active)>1).any())
            self.assertTrue(any(len(c[1])<4 for c in dev.calls[129:]))
            keys=db.present("s/sig")
            self.assertTrue(all((g,1-r) in keys for g,r in keys))

    def test_full_fallback_recovers_signal_between_coarse_codes(self):
        cfg,limits,prep=setup(pixels=SMALL[:1])
        dev=TestHeads(limits.pixels,lambda g,j: 500 if 513<=g<=517 else 0)
        with Store(":memory:") as db:
            profile,info=scan(db,cfg,limits,prep,dev,[515.])
            self.assertEqual(info["initial_plan_reason"][0],"no_coarse_response")
            self.assertEqual(info["detail_mode"][0],"CONTINUOUS")
            self.assertTrue(info["physical_complete"][0])
            self.assertTrue(np.isfinite(profile.counts[:,0,0]).all())
            self.assertTrue((profile.counts[profile.codes==515,0,0]>0).all())

    def test_overlapping_weak_profile_retains_shape_without_strict_v50(self):
        cfg,limits,prep=setup(pixels=SMALL[:1])
        dev=TestHeads(limits.pixels,lambda g,j: raw_shape(g,514,8,width=7,peak=860,sigma=2.))
        with Store(":memory:") as db:
            _,f=scan(db,cfg,limits,prep,dev,[514.])
            self.assertEqual(f["detail_mode"][0],"CONTINUOUS")
            self.assertTrue(f["physical_complete"][0])
            self.assertFalse(f["profile_complete"][0])
            self.assertTrue(np.isnan(f["v50_mv"]).any())

    def test_unseen_noise_peak_has_one_intermediate_search(self):
        cfg,limits,prep=setup(pixels=SMALL[:1])
        dev=TestHeads(limits.pixels,lambda g,j: raw_shape(g,514,82,sigma=.8,peak=900.))
        with Store(":memory:") as db:
            _,f=scan(db,cfg,limits,prep,dev,[514.],source=False)
            self.assertTrue(f["probed_pixels"][0])
            self.assertTrue(db.frame_count("s/noise_probe"))
            self.assertTrue(f["central_complete"][0])
            self.assertGreater(f["central_signal_max"][0],1000.)

    def test_clipped_and_saturation_do_not_publish_valid_levels(self):
        cfg,limits,prep=setup(pixels=SMALL[:2])
        def fault(g,j,r,s,c):
            return (65534,SATURATED|VALID) if j==1 and s and g==520 else (c,VALID)
        dev=TestHeads(limits.pixels,lambda g,j:raw_shape(g,1010 if j==0 else 520,35),fault)
        with Store(":memory:") as db:
            _,f=scan(db,cfg,limits,prep,dev,[1010.,520.])
            self.assertFalse(f["physical_complete"].any())
            self.assertEqual(f["profile_status"][1],"SATURATION")
            self.assertTrue(np.isnan(f["v50_mv"][:,1]).all())

    def test_repeat_three_and_four_are_addressed(self):
        cfg,limits,prep=setup(pixels=SMALL[:3])
        candidates={524:(1,(100,650,652)),536:(2,(120,620,370,380))}
        def fault(g,j,r,s,c):
            if s and g in candidates and j==candidates[g][0]:
                return candidates[g][1][min(r-1,len(candidates[g][1])-1)],VALID
            return c,VALID
        dev=TestHeads(limits.pixels,fault=fault)
        with Store(":memory:") as db:
            _,f=scan(db,cfg,limits,prep,dev)
            self.assertEqual(f["additional_repeats"].tolist(),[0,1,2])
            self.assertEqual(f["unstable_points"].tolist(),[0,0,0])
            saved={(g,r) for g,r in db.present("s/sig") if r>=2}
            self.assertEqual(saved,{(524,2),(536,2),(536,3)})
            self.assertTrue(all(len(read_slots(db.frame("s/sig",g,r).details,3))==1 for g,r in saved))

    def test_pipeline_and_sequential_preserve_decisions(self):
        pixels=Limits().pixels[:32]
        cfg,limits,prep=setup(pixels=pixels)
        out=[]
        for enabled in (False,True):
            dev=TestHeads(pixels)
            with pipeline(nullcontext(dev),enabled,4) as back, Store(":memory:") as db:
                _,f=scan(db,cfg,limits,prep,back)
                out.append((dev.calls,f))
        self.assertEqual(out[0][0],out[1][0])
        for k,r in out[0][1].items():
            if r.dtype.kind in "SU":
                np.testing.assert_array_equal(r,out[1][1][k])
            else:
                np.testing.assert_allclose(r,out[1][1][k],equal_nan=True)

    def test_resume_reuses_masks_and_completed_shutter(self):
        cfg,limits,prep=setup(pixels=SMALL[:1])
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"cut.sqlite"
            def fault(g,j,r,s,c):
                if g==500 and s and r==2:
                    raise ConnectionError("emulated connection break")
                if g==580 and s and r==1:
                    return c,READ_ERROR
                return c,VALID
            prior=TestHeads(limits.pixels,fault=fault)
            with Store(path) as db:
                with self.assertRaises(ConnectionError):
                    scan(db,cfg,limits,prep,prior)
                retained=db.frame_count("s/sig")
                self.assertGreater(retained,0)
                self.assertGreaterEqual(db.failure_count(),1)
            dev=TestHeads(limits.pixels)
            with Store(path) as db:
                _,b=scan(db,cfg,limits,prep,dev)
                self.assertTrue(b["physical_complete"].all())
                self.assertEqual(sum(r[3]=="failed" for r in db.attempt_rows()),1)
            clean=TestHeads(limits.pixels)
            with Store(":memory:") as db:
                _,a=scan(db,cfg,limits,prep,clean)
            np.testing.assert_allclose(a["v50_mv"],b["v50_mv"])
            self.assertLess(len(dev.calls),len(clean.calls))


class EstimatorTests(TestCase):
    def test_physical_local_fit_tolerates_close_recrossing_and_lut_fold(self):
        g=np.arange(80)
        v=g*.25
        v[[18,19]]=v[[19,18]]
        y=np.clip((v-3.)/.26*70,0,710)
        y[17],y[20]=385,341
        n=np.full(len(g),2)
        q=transition(g,v,y,n,np.zeros(len(g),bool),12.,1.,-1)
        self.assertEqual(q["status"],"COMPLETE_AND_VALID")
        self.assertAlmostEqual(q["v50_mv"],4.3,delta=.55)
        self.assertGreater(q["lut_reversals"],0)
        self.assertTrue(0<q["width_mv"]<4)

    def test_disagreeing_pairs_do_not_select_a_fake_majority(self):
        counts=np.array([[[100.],[102.],[700.],[702.]]])
        y,n,bad=observations(counts,np.zeros_like(counts,bool))
        self.assertTrue(bad[0,0])
        self.assertEqual(n[0,0],4)
        self.assertEqual(y[0,0],401.)


class MonitorTests(TestCase):
    def test_select_each_amplitude_from_saved_scurve(self):
        class Adapter(Emulator):
            def acquire(self,*args,**kwargs):
                result=super().acquire(*args,**kwargs)
                result.flags[(result.flags&INVALID_DECODE)!=0]=VALID
                return result
        with TemporaryDirectory() as root:
            cfg=Settings(results_dir=root,single_comparator="CMP_B",generate_plots=False,
                         export_analysis_archive=False,enable_live_gui=False,preview_every=0)
            limits=replace(Limits(),pixels=SMALL,report_interval_s=200.)
            dev=Adapter(prepare(cfg,limits),cfg,limits)
            with redirect_stdout(StringIO()):
                path=run_scurves(config=cfg,limits=limits,backend=dev,currents=(600,))
            self.assertTrue((path/"scurves/detail_v05.csv").is_file())
            for i,amplitude in enumerate((80,40,20)):
                data=Reader().read(path,Path(root),pix=SMALL[0],prefer_signal=True,signal_amplitude=amplitude)
                self.assertEqual(data["scan"]["amplitude"],i)
                curve=interpret(data,2.,{})["curve"]
                self.assertEqual(curve["signal_detail"]["intervals"].shape,(3,2))
                self.assertTrue(any(row[2]==-3 for row in curve["samples"]))
