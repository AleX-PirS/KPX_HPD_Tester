"""Adaptive science, provenance, restart and pipeline regressions without a stand."""

from contextlib import contextmanager, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from time import sleep
from unittest import TestCase

import numpy as np

from calibration_campaign import run_neural
from calibration_campaign.adaptive_noise import ANOMALOUS, COMPLETE, NO_RESPONSE, NoiseState, StopRule, remaining_voltage
from calibration_campaign.adaptive_scurve import AdaptiveScurveScanner, side_features
from calibration_campaign.backend import Frame, READ_ERROR, SATURATED, VALID
from calibration_campaign.monitor_data import Reader, interpret
from calibration_campaign.observations import Origin
from calibration_campaign.pipeline import pipeline
from calibration_campaign.reference import ReferencePlan
from calibration_campaign.scans import Replay, Scanner, load_profile, noise_features
from calibration_campaign.settings import Limits, Settings, prepare
from calibration_campaign.storage import Store, read_json
from calibration_campaign.strategies import NEURAL
from comparator_characterization.injection import build_injection_groups


MODE=("CMP_B",600)
PIXELS=((16,0),(17,0),(16,1),(17,1))


class Fixture:
    kind="emulator"

    def __init__(self,prep,limits,centers=None, *, delay=0, fault=None, shape=None):
        self.prep,self.limits=prep,limits
        self.index={p:i for i,p in enumerate(limits.pixels)}
        self.centers=np.resize([480.,510.,540.,570.] if centers is None else centers,len(self.index))
        self.calls=[]
        self.delay=delay
        self.fault=fault
        self.shape=shape
        self.threads=set()

    def acquire(self,mode,upper,trim,code,pixels,*,amplitude=None,signal=False,tile=(),settle=None):
        self.threads.add(get_ident())
        j=len(self.calls)
        p=np.array([self.index[x] for x in pixels])
        self.calls.append((mode,code,tuple(pixels),tuple(tile),tuple(trim),amplitude,signal))
        if self.delay:
            sleep(self.delay)
        base=self.centers[p]+2*(np.asarray(trim)[p]-16)
        noise=120*np.exp(-.5*((code-base)/3.)**2)
        if self.shape is not None:
            noise=self.shape(code,base,p)
        if signal:
            q=self.prep["pulses"][amplitude]["requested_voltage_step_v"]
            side=np.where(code<base,1.,1.4)
            distance=np.abs(code-base)
            noise=noise+970*np.clip((q*800*side-distance)/6,0,1)
        counts=np.rint(noise).astype(np.uint16)
        flags=np.full(len(p),VALID,dtype="u1")
        if self.fault:
            self.fault(j,code,counts,flags)
        return Frame(counts,counts.copy(),flags,dict(get_pixel_requests=len(p),upo_acquisition_attempt_count=1,
                      exposure_s=.010,connection_generation=1))


def build(root, *, full=True, **opts):
    settings=Settings(results_dir=str(root),single_comparator="CMP_B",
                      generate_plots=False,export_analysis_archive=False,enable_live_gui=False,
                      preview_every=0,**opts)
    if full:
        limits=replace(Limits(),pixels=PIXELS,report_interval_s=200.)
    else:
        limits=replace(Limits(),pixels=PIXELS,globals=tuple(range(480,600)),
                       trims=(0,8,12,16,20,24,31),report_interval_s=200.)
    prep=prepare(settings,limits)
    prep["voltage"]={c:900.-np.arange(1024)*.5 for c in prep["voltage"]}
    return settings,limits,prep


class NoiseTests(TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.settings,self.limits,self.prep=build(self.root)

    def profile(self, name, backend, settings=None, *, extension=False):
        with Store(self.root/(name+".sqlite")) as db:
            p=Scanner(backend,db,self.prep,settings or self.settings,self.limits).noise(
                name,MODE,np.full(4,16),64,3,expand=extension)
            d=dict(db.scan_docs())[name]
            reread=load_profile(db,name,d,self.prep["voltage"]["CMP_B"])
            np.testing.assert_array_equal(p.origin,reread.origin)
            for k,v in noise_features(p).items():
                np.testing.assert_allclose(v,noise_features(reread)[k],atol=1e-10,equal_nan=True)
            return p

    def test_complete_zero_provenance_and_smaller_group(self):
        b=Fixture(self.prep,self.limits)
        p=self.profile("adaptive",b)
        full=Fixture(self.prep,self.limits)
        q=self.profile("full",full,replace(self.settings,
            noise_individual_pixel_completion=False,noise_early_scan_termination=False))
        self.assertEqual(p.evidence["state"].tolist(),[COMPLETE]*4)
        self.assertLess(len(b.calls), len(full.calls))
        self.assertTrue(any(len(c[2])<4 for c in b.calls))
        self.assertTrue(all(c[3]==() and c[4]==(16,16,16,16) for c in b.calls))
        np.testing.assert_allclose(noise_features(p)["center"],noise_features(q)["center"])
        self.assertTrue((p.origin[:,0]==Origin.INFERRED_ZERO).any())
        self.assertFalse((p.origin[:,1]==Origin.INFERRED_ZERO).any())
        tail=p.origin==Origin.INFERRED_ZERO
        self.assertTrue(np.isnan(p.counts[tail]).all())
        self.assertTrue((p.model_counts()[tail]==0).all())

    def test_anchors_and_no_response_and_saturation(self):
        def detector(j,g,count,flags):
            if g==737 and len(flags)==4:
                flags[-1]|=SATURATED
        b=Fixture(self.prep,self.limits,[399,750,799,1100],fault=detector)
        p=self.profile("across",b,extension=True)
        self.assertEqual(p.evidence["state"][:3].tolist(),[COMPLETE]*3)
        self.assertEqual(p.evidence["state"][3],ANOMALOUS)
        self.assertTrue(np.isfinite(p.learned["center"][:3]).all())
        p=self.profile("fixed_band",Fixture(self.prep,self.limits,[399,750,799,1100]))
        self.assertEqual(p.evidence["state"][2:].tolist(),[NO_RESPONSE]*2)
        self.assertFalse(np.isfinite(p.learned["center"]).any())

    def test_short_gap_two_maxima_and_lut_revisit(self):
        g=np.arange(100)
        v=g*.5
        fixture=np.zeros(100)
        fixture[11:23]=[1,3,5,8,0,7,10,7,5,4,2,1]
        v[45:49]=v[15:19]
        lo,hi=remaining_voltage(g,v)
        s=NoiseState(1,StopRule(7,1.))
        for i in g:
            s.update(i,v[i],lo[i],hi[i],np.array([0]),fixture[i:i+1],np.array([False]))
        self.assertEqual(s.peak[0],17)
        self.assertGreaterEqual(s.end[0],48)
        self.assertFalse(s.anomalous[0])

    def test_narrow_and_remote_peaks(self):
        def shapes(g,center,p):
            z=np.rint(50*np.exp(-.5*((g-center)/.7)**2))
            z+=np.where(p==0, np.rint(155*np.exp(-.5*((g-683)/2.)**2)),0)
            return z
        p=self.profile("narrow",Fixture(self.prep,self.limits,shape=shapes))
        self.assertEqual(p.evidence["state"].tolist(),[COMPLETE]*4)
        self.assertIn(Origin.INFERRED_ZERO,p.origin[p.codes==683,0,0])
        self.assertAlmostEqual(p.learned["peak_center"][0],660.)
        self.assertFalse(p.learned["anomalous_profile"][0])

    def test_detected_far_lobe_requires_declared_prior_for_selection(self):
        x=np.arange(100)
        v=x*.5
        y=np.rint(120*np.exp(-.5*((x-18)/1.2)**2)+150*np.exp(-.5*((x-66)/1.8)**2))
        # A future LUT revisit prevents retiring the first lobe before
        # the distinct maximum has actually been observed.
        v[85]=v[18]
        lo,hi=remaining_voltage(x,v)
        for expected in (None,33.):
            s=NoiseState(1,StopRule(7,1.),expected,prior_halfwidth=5.)
            for g in x:
                s.update(g,v[g],lo[g],hi[g],np.array([0]),y[g:g+1],np.array([False]))
            s.finalize()
            self.assertTrue(s.anomalous[0])
            self.assertEqual(s.state[0],ANOMALOUS if expected is None else COMPLETE)
            if expected is not None:
                self.assertEqual(s.peak[0],66)

    def test_partial_provenance_and_addressed_resume(self):
        def interrupted(i,g,count,flags):
            if i==0:
                flags[1]=READ_ERROR
                count[0]=63
            if i==8:
                raise ConnectionError("generation lost")
        name="resume"
        b=Fixture(self.prep,self.limits,fault=interrupted)
        db_path=self.root/"resume.sqlite"
        with Store(db_path) as db:
            with self.assertRaises(ConnectionError):
                Scanner(b,db,self.prep,self.settings,self.limits).noise(
                    name,MODE,np.full(4,16),64,3,expand=False)
            done=db.present(name)
            self.assertEqual(db.failure_count(),2)
        with Store(db_path) as db:
            self.assertEqual(db.failure_count(),2)
            clean=Fixture(self.prep,self.limits)
            scanner=Scanner(clean,db,self.prep,self.settings,self.limits)
            p=scanner.noise(name,MODE,np.full(4,16),64,3,expand=False)
            self.assertEqual(clean.calls[0][1],max(g for g,r in done)+1)
            self.assertEqual(db.db.execute("SELECT COUNT(*) FROM rejected_shots").fetchone()[0],1)
            self.assertEqual(int(p.counts[0,0,0]),0)
            before=len(clean.calls)
            scanner.noise(name,MODE,np.full(4,16),64,3,expand=False)
            self.assertEqual(len(clean.calls),before)

    def test_replay_never_promotes_inferred_to_physical_read(self):
        b=Fixture(self.prep,self.limits)
        p=self.profile("full/16".replace("/","_"),b)
        with Store(self.root/"replay.sqlite") as db:
            Scanner(b,db,self.prep,self.settings,self.limits).noise("full/16",MODE,np.full(4,16),64,3,
                                                                  expand=False)
            replay=Replay(db,self.prep,self.settings,self.limits)
            upper=self.prep["upper"]["CMP_B"]
            f=replay.acquire(MODE,upper,(16,)*4,690,PIXELS,repeat=0)
            self.assertEqual(f.details["observation_origin"],[Origin.INFERRED_ZERO]*4)
            self.assertTrue(np.isnan(f.mean_input()).all())
            skipped=replay.acquire(MODE,upper,(16,)*4,401,PIXELS,repeat=1)
            self.assertEqual(skipped.details["observation_origin"],[Origin.SKIPPED_REPEAT]*4)
            self.assertEqual(replay.acquire(MODE,upper,(16,)*4,100,PIXELS).details["observation_origin"],
                             [Origin.OUTSIDE_RANGE]*4)
        self.assertTrue(p.evidence["complete"].all())

    def test_bounded_and_strict_geometry(self):
        for profile,name,n in (("bounded","backup",351),("strict","control",1024)):
            settings=replace(self.settings,measurement_profile=profile)
            with Store(":memory:") as db:
                b=Fixture(self.prep,self.limits)
                Scanner(b,db,self.prep,settings,self.limits).noise(name,MODE,np.full(4,16),64,3)
                self.assertEqual(len({c[1] for c in b.calls}),n)
                self.assertTrue(all(c[2]==PIXELS for c in b.calls))
            self.assertEqual(ReferencePlan.from_settings(settings,self.limits).trims,tuple(range(32)))


class SignalTests(TestCase):
    def test_complete_two_intervals_and_background_toggle(self):
        with TemporaryDirectory() as root:
            settings,limits,prep=build(root)
            measured=[]
            for sparse in (True,False):
                local=replace(settings,scurve_adaptive_background=sparse)
                b=Fixture(prep,limits)
                with Store(":memory:") as db:
                    sc=Scanner(b,db,prep,local,limits)
                    p,info=AdaptiveScurveScanner(sc).acquire("signal",MODE,np.full(4,16),PIXELS,0,
                                     900.-b.centers*.5,650.,noise_width=np.full(4,1.5))
                    self.assertTrue(info["profile_complete"].all(),info)
                    self.assertTrue(info["central_complete"].all())
                    self.assertTrue((abs(info["asymmetry"])>.05).all())
                    self.assertTrue((info["width_mv"]>0).all())
                    for j in range(len(PIXELS)):
                        ends=np.r_[info["g_zero"][:,j],info["g_plateau"][:,j]]
                        inside=(p.codes>=np.min(ends))&(p.codes<=np.max(ends))
                        self.assertTrue(np.isfinite(p.counts[inside,:,j]).all())
                    coarse=[c[1] for c in b.calls[:129]]
                    self.assertEqual(coarse,[*range(1023,0,-8),0])
                    self.assertTrue(all(c[3]==PIXELS for c in b.calls))
                    self.assertTrue(any(len(c[2])<len(c[3]) for c in b.calls))
                    measured.append(info["background_measured"].sum())
            self.assertLess(measured[0],measured[1])

    def test_transition_intervals_reject_clipped_unstable_missing_samples(self):
        g=np.arange(41)
        y=np.clip((g-8)*100,0,850).astype(float)
        v=-g*.25
        for damaged in ("good","missing","unstable","clipped","only_first"):
            obs=y.copy()
            n=np.full(len(g),2)
            if damaged=="missing":
                obs[13]=np.nan
            elif damaged=="unstable":
                obs[[13,14]]=[500,250]
            elif damaged=="clipped":
                obs[:9]=np.nan
            elif damaged=="only_first":
                n[10]=1
            f=side_features(g,v,obs,-11.,1,n)
            self.assertEqual(bool(f["complete"]),damaged=="good",damaged)

    def test_signal_scope_and_faults_by_pixel(self):
        with TemporaryDirectory() as root:
            settings,limits,prep=build(root)
            pts=[370.,515.,1017.,565.]

            class Boundary(Fixture):
                def acquire(self,mode,upper,trim,code,pixels,**kw):
                    frame=super().acquire(mode,upper,trim,code,pixels,**kw)
                    for j,xy in enumerate(pixels):
                        i=self.index[xy]
                        d=abs(code-pts[i])
                        background=round(120*np.exp(-.5*(d/3)**2))
                        if kw.get("signal"):
                            width=(16.,3.,5.,4.)[i]
                            frame.count[j]=round(970*np.clip((45-d)/width,0,1))+background
                            if i==3 and code==585:
                                frame.flags[j]|=SATURATED
                        else:
                            frame.count[j]=background
                            if i==1 and code==515:
                                frame.flags[j]=READ_ERROR
                    return frame

            b=Boundary(prep,limits,pts)
            with Store(":memory:") as db:
                sc=Scanner(b,db,prep,settings,limits)
                _,f=AdaptiveScurveScanner(sc).acquire("edges",MODE,np.full(4,16),PIXELS,0,
                                                        900.-np.array(pts)*.5,650.)
                self.assertTrue(f["profile_complete"][0])
                self.assertAlmostEqual(f["asymmetry"][0],0.,places=3)
                self.assertFalse(f["background_valid"][1])
                self.assertFalse(f["profile_complete"][2])
                self.assertFalse(f["profile_complete"][3])
                self.assertTrue(db.partial_counts("edges/bg_sparse"))

    def test_all_physical_injection_phases(self):
        px=Limits().pixels
        for pattern,count in (("all",1),("tile_2x2",4),("tile_4x4",16),("tile_8x8",64)):
            groups=build_injection_groups(px,pattern)
            self.assertEqual(len(groups),count)
            self.assertEqual(sorted(p for x in groups for p in x.active_pixels),sorted(px))
            self.assertEqual({len(g.active_pixels) for g in groups},{len(px)//count})


class PipelineTests(TestCase):
    def test_owner_bounded_queue_and_overlap(self):
        with TemporaryDirectory() as tmp:
            settings,limits,prep=build(tmp)
            instrument=Fixture(prep,limits,delay=.02)
            owner=[]

            @contextmanager
            def open_emulator():
                owner.append(get_ident())
                yield instrument
                owner.append(get_ident())

            with pipeline(open_emulator(),True,1) as p:
                self.assertTrue(p.work((1,1),sleep,.015))
                self.assertTrue(p.work((1,2),sleep,.005))
                self.assertFalse(p.work((1,3),sleep,0))
                p.acquire(MODE,1023,(16,)*4,480,PIXELS)
                self.assertIsNone(p.collect((1,1)))
                self.assertIsNone(p.collect((1,2)))
                self.assertGreater(p.metrics()["hardware_overlap_s"],0.)
                self.assertEqual(p.metrics()["peak_pending"],2)
            self.assertEqual(instrument.threads,set(owner))
            self.assertNotIn(get_ident(),instrument.threads)

    def test_worker_failure_is_explicit(self):
        from contextlib import nullcontext
        with pipeline(nullcontext(type("Dummy",(),{"kind":"emulator"})()),True,2) as p:
            p.work("bad",int,"invalid")
            p.work("good",int,"4")
            self.assertEqual(p.collect("good"),4)
            with self.assertRaises(ValueError):
                p.collect("bad")
            self.assertFalse(p.pending)

    def test_pipeline_decisions_match_sequential(self):
        from contextlib import nullcontext
        with TemporaryDirectory() as root:
            settings,limits,prep=build(root)
            outcomes=[]
            for enabled,workers in ((False,1),(True,1),(True,4)):
                b=Fixture(prep,limits)
                with pipeline(nullcontext(b),enabled,workers) as p,Store(":memory:") as db:
                    sc=Scanner(p,db,prep,settings,limits)
                    outcome=sc.noise("run",MODE,np.full(4,16),64,3,expand=False)
                    outcomes.append((b.calls,noise_features(outcome),outcome.origin))
            for calls,outcome,origin in outcomes[1:]:
                self.assertEqual(outcomes[0][0],calls)
                np.testing.assert_array_equal(outcomes[0][2],origin)
                for k,v in outcome.items():
                    np.testing.assert_allclose(outcomes[0][1][k],v,atol=1e-10,equal_nan=True)


class ExecutionTests(TestCase):
    def test_real_entry_points_replay_models_and_gui(self):
        with TemporaryDirectory() as root:
            settings,limits,prep=build(root,full=False,enable_pipeline=True)
            # Use the real G-voltage LUT here. This test passes through the
            # public entry points, SQLite publication, analyzer and monitor.
            prep=prepare(settings,limits)
            fixture=Fixture(prep,limits,[535.,544.,554.,560.])
            with redirect_stdout(StringIO()):
                path=run_neural(config=settings,limits=limits,backend=fixture,currents=(600,))
            with Store(path/"raw/campaign.sqlite",read_only=True) as db:
                entry=db.get("reference/B600")[0]
                self.assertEqual(entry["compatibility"]["reference_protocol"]["revision"],"noise-v04")
                traces=db.names("trace/B600/live/")
                self.assertTrue(set(NEURAL)<={n.rsplit("/",1)[1] for n in traces})
                self.assertTrue(all(db.get(n)[0]["shared_physical_NUM16"]=="shared_anchor/B600/live_NUM16"
                                    for n in traces))
                self.assertTrue(db.names("verify_map/B600/"))
                self.assertTrue(any(d.get("role")=="noise" for _,d in db.scan_docs()))
            data=Reader().read(path,Path(root),MODE,pix=PIXELS[0])
            gui=interpret(data,2.,{})
            self.assertIn("automaton",gui["layers"])
            self.assertTrue(np.isfinite(gui["layers"]["automaton"]).any())
            self.assertTrue((path/"features/adaptive_noise_v04.csv").is_file())
            self.assertEqual(read_json(path/"metadata/campaign.json")["analysis_status"],"complete")
