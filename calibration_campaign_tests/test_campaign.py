"""Integration and numerical regression without an active stand connection."""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock
import csv
import tempfile
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

import calibration_campaign as api
from calibration_campaign import analysis
from calibration_campaign.backend import Emulator, Frame, Stand, VALID, SATURATED, READ_ERROR, RAW_PRESENT
from calibration_campaign.campaign import read_campaigns
from calibration_campaign.counting import Counts, maj_table, pick_target
from calibration_campaign.frozen.core import empty, nn_forecast
from calibration_campaign.frozen.ranking import proposals
from calibration_campaign.scans import Scanner
from calibration_campaign.reference import legacy_settings
from calibration_campaign.settings import CURRENTS, ROOT, Limits, Settings, full_plan, prepare
from calibration_campaign.storage import Store, read_json, sha256
from calibration_campaign.strategies import NEURAL, Coordinate, Models, trajectory
from comparator_characterization.hardware import MGPDMeasurementBackend, ShotExecutionResult, ShotRequest

DATA = Path(__file__).with_name("data")
GRID = Limits(pixels=((16,0),(17,0),(16,4),(17,4)),
    globals=tuple(range(541,611)),trims=(0,8,16,20,24,31),pilot_points=34,query_points=42,
    verify_points=45,signal_points=36,report_interval_s=200)


def run(fn,config,limits=GRID,backend=None,**kwargs):
    config = legacy_settings(config)
    emu = backend or Emulator(prepare(config,limits),config,limits)
    with redirect_stdout(StringIO()),redirect_stderr(StringIO()):
        path = fn(config=config,limits=limits,backend=emu,**kwargs)
    return path,emu


def folder(path):
    return Store(path/"raw"/"campaign.sqlite",read_only=True)


class RegressionTests(TestCase):
    def test_real_plan_and_defaults(self):
        default=Settings.from_user()
        self.assertEqual(default.mode,"fast")
        self.assertEqual(default.chip_id,"NO_SENSOR")
        self.assertEqual(default.reference_repeat_policy,"adaptive_nonzero")
        self.assertEqual(default.single_comparator,"CMP_D")
        self.assertEqual(default.reference_policy,"reuse")
        self.assertTrue(default.resume)
        self.assertEqual(Limits().vb5,700)
        self.assertEqual(set(CURRENTS),set(range(100,601,100)))
        self.assertEqual(len(full_plan()),18)
        self.assertEqual(len(full_plan("CMP_D")),6)
        self.assertEqual(len(Limits().pixels),512)
        n=len(full_plan())*len(Limits().trims)*len(Limits().globals)*default.full_repeats
        self.assertEqual(n,1179648)
        self.assertEqual(n*512,603979776)

    def test_archived_maj_and_auto_targets(self):
        with np.load(DATA/"maj_v09.npz",allow_pickle=False) as a:
            counts=Counts(a["mean"],a["sat"],a["sem"])
            goals=a["global_codes"];v=a["volts"]
        rows,votes,p,a,orders,sat=maj_table(counts,goals,v,545.)
        fixed=int(goals[np.argmin(abs(v-545.))])
        self.assertEqual(fixed,573)
        self.assertEqual(pick_target(rows),570)
        self.assertEqual(pick_target(rows,2.),573)
        self.assertEqual(p[:,list(goals).index(570)].sum(),503)
        self.assertEqual(p[:,list(goals).index(573)].sum(),498)
        self.assertEqual((p.sum(0)==503).sum(),1)
        self.assertTrue(np.all(votes == counts.mean.argmax(1)))

    def test_frozen_inference_v09(self):
        m=Models()
        with np.load(DATA/"inference_v09.npz",allow_pickle=False) as expected:
            s=empty(len(expected["ci"]),expected["ci"],expected["target"])
            p=m.posterior(s,"stat_distance")
            idx=np.arange(len(s.y))
            for j,c in enumerate((16,24,17,5)):
                s.y[:,c],s.status[:,c],s.unc[:,c]=expected[f"y{j}"],expected[f"status{j}"],expected[f"unc{j}"]
                s.paid[:,c]=True
                p.update(idx,np.full(len(idx),c),s.y[:,c],s.status[:,c],s.unc[:,c])
            q=proposals(s,p,m,idx)
            np.testing.assert_array_equal(q.code,expected["proposal"])
            np.testing.assert_allclose(q.features,expected["features"],rtol=1e-6,atol=2e-7)
            np.testing.assert_allclose(p.forecast().mu,expected["stats"])
            for tol in (.5,2.,5.):
                for name in ("mlp64_32","physics_res"):
                    prediction=nn_forecast(m.nets[name,"standard"],s,tol)
                    for k,v in vars(prediction).items():
                        np.testing.assert_allclose(v,expected[f"{name}_{tol}_{k}"],rtol=1e-6,atol=2e-7)
                for method in ("stat","stat_distance",*NEURAL):
                    for step in (2,4):
                        priority,reason=m.priority(method,s,p,tol,step)
                        got=np.where(s.paid,-np.inf,priority).argmax(1)
                        np.testing.assert_array_equal(got,expected[f"{method}_{tol}_{step}"])
            for name in ("mlp64_32","physics_res"):
                direct=m.nets[name,"standard"].predict(s.y,s.paid,s.ci,s.targets,2.)
                for k,v in vars(direct).items():
                    np.testing.assert_allclose(v,expected[f"{name}_explicit_paid_{k}"],rtol=1e-6,atol=2e-7)

    def test_only_paid_values_can_change_next_move(self):
        m=Models()
        rng=np.random.default_rng(42)
        rows=4
        hidden=rng.normal(550,6,(rows,32))
        class Query:
            def __init__(self,table):
                self.table=table
                self.all_pixels=GRID.pixels
                self.active_codes=tuple(range(32))
            def __call__(self,k,r,c,predicted=None):
                from calibration_campaign.scans import FEATURES
                y=self.table[r,c]
                return {field:y if field=="center" else np.ones(len(r)) for field in FEATURES}
        for method in ("stat_distance",*NEURAL):
            _,a=trajectory(m,method,Query(hidden),("CMP_B",400),545.,Coordinate(545.,-1),stop=False)
            perturb=hidden+45.
            for i,j in zip(*np.nonzero(a["paid"]>=0)):
                c=a["paid"][i,j]
                perturb[i,c]=hidden[i,c]
            _,b=trajectory(m,method,Query(perturb),("CMP_B",400),545.,Coordinate(545.,-1),stop=False)
            np.testing.assert_array_equal(a["paid"],b["paid"])
            np.testing.assert_array_equal(a["choices"],b["choices"])
            self.assertFalse(np.array_equal(hidden,perturb))
            before=analysis.oracle_summary({"center":hidden},545.,a["choices"][-1])[1]
            after=analysis.oracle_summary({"center":perturb},545.,b["choices"][-1])[1]
            self.assertTrue(np.any(before != after))

    def test_zero_missing_saturated_and_nonmonotonic_lut(self):
        c=np.array([0,5,65534],"<u2")
        f=Frame(c,c,np.array([VALID,READ_ERROR,VALID|SATURATED],np.uint8),{})
        self.assertEqual(f.mean_input()[0],0)
        self.assertTrue(np.isnan(f.mean_input()[1:]).all())
        self.assertEqual(f.mean_input(True)[2],65534)
        v=np.array([540,542,541,539],float)
        a=np.array([[[0,0,0,0],[1,4,0,2],[5,4,3,2]]],float)
        ranking, votes, positive,*_=maj_table(Counts(a,a*0,a*0),tuple(range(4)),v,540.5)
        self.assertEqual(votes.shape,(1,4))
        self.assertTrue(positive.all())

    def test_native_calls_settling_epochs_and_counters(self):
        config=Settings()
        p=prepare(config,GRID)
        events=[]
        class Native:
            counter_key=None
            def initialize_standard_configuration(self,pixels,**kwargs):
                events.append(("init",kwargs))
            def configure_window(self,spec,upper):
                events.append(("window",spec.name,upper,self.counter_key))
            def set_threshold(self,spec,code):
                events.append(("threshold",code))
            def program_trim_map(self,spec,pixels,mapping):
                events.append(("map",len(pixels)))
            def program_scurve_pixel_configuration(self,pixels,**kwargs):
                events.append(("tile",kwargs["active_injection_pixels"]))
            def program_noise_pixel_configuration(self,pixels):
                events.append(("restore_noise",))
            def configure_test_pulse_amplitude(self,pulse):
                events.append(("ref",pulse))
            def acquire(self,pixels,request):
                events.append(("expose",request))
                return ([dict(column=c,row=r,measurement_valid=True,counter_decode_valid=True,
                              selected_counter_raw=7,selected_count=42,counter_saturated=False)
                         for c,r in pixels],ShotExecutionResult(None,None,None,None,"native",{}))
        native=Native()
        s=Stand(native,p,config,GRID,sleep=lambda t:events.append(("sleep",t)))
        live=s.pixels
        first=s.acquire(("CMP_D",600),1023,(16,16,16,16),575,live)
        s.acquire(("CMP_D",600),1023,(16,16,16,16),575,live)
        s.acquire(("CMP_D",600),1023,(16,16,16,16),576,live)
        s.acquire(("CMP_D",600),1023,(8,16,16,16),576,live[:1],
                  amplitude=0,tile=live[:1],signal=True)
        s.acquire(("CMP_B",100),1023,(16,16,16,16),576,live)
        self.assertEqual(first.count[0],42)
        self.assertEqual(first.flags[0],VALID|RAW_PRESENT)
        self.assertIn(("window","CD",1023,"low"),events)
        self.assertIn(("window","AB",1023,"high"),events)
        written=[e for e in events if e[0]=="threshold"]
        self.assertEqual(written,[("threshold",575),("threshold",576),("threshold",576)])
        self.assertTrue(all(b==("sleep",.001) for a,b in zip(events,events[1:]) if a[0]=="threshold"))
        expose=[e[1] for e in events if e[0]=="expose"]
        self.assertTrue(all(e.shutter_duration_s==.010 and not e.configure_get_shot_omr for e in expose))
        self.assertEqual(expose[-2].n_injections,1000)
        self.assertEqual([e[1] for e in events if e[0]=="map"],[1])
        self.assertTrue(all(e[1]["eo_overrides"]["DAC_CMP_VB5"]==700 for e in events if e[0]=="init"))
        self.assertEqual([e[1]["eo_overrides"]["DAC_CMP_BIAS_LSB"] for e in events if e[0]=="init"],[600,100])

    def test_native_adapter_reconnect_during_configuration(self):
        config = Settings()
        prep = prepare(config,GRID)
        native = mock.Mock()
        native._contains_transport_error.side_effect = MGPDMeasurementBackend._contains_transport_error
        native.settings.upo_reconnect_backoff_s = .2
        native.client.reconnect.return_value = 1
        native.set_threshold.side_effect = [ConnectionError("lost during write"),None]
        native.acquire.return_value = (
            [dict(column=c,row=r,measurement_valid=True,counter_decode_valid=True,
                  selected_counter_raw=7,selected_count=42,counter_saturated=False)
             for c,r in GRID.pixels], ShotExecutionResult(None,None,None,None,"native",{}))
        sleep = mock.Mock()
        stand = Stand(native,prep,config,GRID,sleep)
        result = stand.acquire(("CMP_C",200),1023,(8,16,16,16),575,GRID.pixels)
        self.assertEqual(native.initialize_standard_configuration.call_count,2)
        self.assertEqual(native.program_trim_map.call_count,2)
        native.client.reconnect.assert_called_once()
        native.shot_executor.recover_safe_state.assert_called_once_with(native.client)
        native.acquire.assert_called_once()
        self.assertEqual(result.details["adapter_recovery_events"][0]["phase"],"configuration")
        self.assertEqual(result.details["threshold_write"],1)

    def test_native_adapter_accounts_for_lost_readout(self):
        config = Settings()
        prep = prepare(config,GRID)
        native = mock.Mock()
        native._contains_transport_error.side_effect = MGPDMeasurementBackend._contains_transport_error
        native.settings.upo_reconnect_backoff_s = .2
        native.client.reconnect.return_value = 1
        shot = ShotExecutionResult(None,None,None,None,"native",{"upo_acquisition_attempt_count":1})
        native.acquire.side_effect = [([],shot),(
            [dict(column=c,row=r,measurement_valid=True,counter_decode_valid=True,
                  selected_counter_raw=7,selected_count=42,counter_saturated=False)
             for c,r in GRID.pixels],shot)]
        stand = Stand(native,prep,config,GRID,mock.Mock())
        result = stand.acquire(("CMP_C",200),1023,(16,16,16,16),575,GRID.pixels)
        self.assertEqual(result.details["upo_acquisition_attempt_count"],2)
        self.assertEqual(result.details["get_pixel_requests"],2*len(GRID.pixels))
        self.assertEqual(result.details["adapter_recovery_events"][0]["phase"],"pixel_readout")

    def test_native_reconnect_retries_and_restores_state(self):
        # Exercise the actual retry state machine, with the network at its boundary mocked.
        native=object.__new__(MGPDMeasurementBackend)
        native._main_fclk_mhz,native._measurement_fclk_mhz=100,5
        native.settings=SimpleNamespace(upo_reconnect_attempts=1,upo_reconnect_backoff_s=.2)
        native.client=mock.Mock(connected=True)
        native.client.set_fclk.return_value=True
        native.client.reconnect.return_value=1
        native.shot_executor=mock.Mock(upo_command_in_flight=False)
        native.shot_executor.execute.side_effect=[ConnectionError("mock lost socket"),None]
        native.status_callback=None
        native._restore_programmed_state_after_reconnect=mock.Mock()
        with mock.patch("comparator_characterization.hardware.time.sleep") as wait:
            _,events,clock=native._execute_shot_with_recovery(ShotRequest("noise","background",.010))
        wait.assert_called_once_with(.2)
        native._restore_programmed_state_after_reconnect.assert_called_once()
        native.client.reconnect.assert_called_once()
        self.assertEqual(len(events),1)
        self.assertTrue(clock["main_fclk_restored_before_get_pixel"])

    def test_shared_preflight_and_legacy_imports(self):
        from calibration_campaign.preflight import base_pixels
        from pixel_matrix import PIXEL_CODEC
        prepared = prepare(Settings(), GRID)
        matrix = base_pixels(prepared["config"])
        self.assertTrue(set(GRID.pixels) <= set(matrix))
        self.assertTrue(all(PIXEL_CODEC.unpack(word)["PX_GAIN"] == prepared["config"].gain_code for word in matrix.values()))
        self.assertEqual(prepared["nominal_n"], 1000)
        self.assertFalse((ROOT/"run_calibration_comparison.py").exists())
        self.assertFalse((ROOT/"calibration_comparison").exists())
        from comparator_characterization.high_level import env_paths
        loader=env_paths.load_paths
        with mock.patch.object(env_paths,"load_paths",side_effect=lambda path, **kw: loader(
                path if Path(path).exists() else ROOT/".env.example",**kw)):
            from comparator_characterization.high_level import run_noise_scan, run_scurve, run_reference_verification
        for module in (run_noise_scan,run_scurve,run_reference_verification):
            self.assertTrue(callable(module.main))


class ReferenceTests(TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cfg=Settings(results_dir=self.temp.name,generate_plots=False,export_analysis_archive=False)
        self.root=Path(self.temp.name)
        self.small=replace(GRID,globals=tuple(range(563,583)),pilot_points=12,
                           query_points=20,verify_points=20,signal_points=20)
        self.cur=(300,)

    def test_full_single_grid_and_selectors(self):
        for comp in ("CMP_B","CMP_C","CMP_D"):
            c=replace(self.cfg,single_comparator=comp)
            p,emu=run(api.run_full_single,c,self.small,currents=self.cur)
            with folder(p) as db:
                names=db.names("reference/")
                self.assertEqual(names,[f"reference/{comp[-1]}300"])
                entry=db.get(names[0])[0]
            count=len(self.small.trims)*len(self.small.globals)*2
            self.assertEqual(entry["n_shots"],count)
            with Store(self.root/"references"/entry["path"],read_only=True) as db:
                self.assertEqual(len(db.scan_docs()),len(self.small.trims))
                for name,doc in db.scan_docs():
                    self.assertEqual(len(db.present(name)),len(self.small.globals)*2)
                    self.assertEqual(set(doc["pixel_indices"]),set(range(len(self.small.pixels))))
            self.assertEqual({e[0][0] for e in emu.calls},{comp})

    def test_reuse_require_refresh_and_resume(self):
        base,emu=run(api.run_full_single,self.cfg,self.small,currents=self.cur)
        with folder(base) as db:
            base_entry=db.get("reference/D300")[0]
        again,e=run(api.run_full_single,self.cfg,self.small,currents=self.cur)
        self.assertEqual(e.calls,[])
        c=replace(self.cfg,reference_policy="require")
        _,d=run(api.run_full_single,c,self.small,currents=self.cur)
        self.assertFalse(d.calls)
        bad=replace(self.small,vb5=800)
        emulator=Emulator(prepare(c,bad),c,bad)
        with self.assertRaisesRegex(FileNotFoundError,"D300"):
            run(api.run_full_single,c,bad,backend=emulator,currents=self.cur)
        self.assertFalse(emulator.calls)
        idx=self.root/"references"/"reference_index.json"
        old=idx.read_bytes()
        refresh=replace(self.cfg,reference_policy="refresh")
        class DuringFull(Emulator):
            def acquire(self,mode,upper,trim,code,pixels,**kwargs):
                if trim[0]==0 and code==566:
                    raise ConnectionError("mid-full")
                return super().acquire(mode,upper,trim,code,pixels,**kwargs)
        faulty=DuringFull(prepare(refresh,self.small),refresh,self.small)
        with self.assertRaisesRegex(ConnectionError,"mid-full"):
            run(api.run_full_single,refresh,self.small,backend=faulty,currents=self.cur)
        in_progress=next((p,j) for p,j in read_campaigns(self.root)
                         if j["acquisition_status"]=="interrupted" and j["config"]["reference_policy"]=="refresh")
        self.assertEqual(idx.read_bytes(),old)
        self.assertTrue((self.root/"references"/base_entry["path"]).is_file())
        with folder(in_progress[0]) as db:
            pending=db.get("pending/D300")[0]
        with Store(self.root/"references"/pending["path"],read_only=True) as db:
            self.assertEqual(len(db.present("full/00")),6)
        amended,emu=run(api.run_full_single,refresh,self.small,currents=self.cur)
        self.assertEqual(amended,in_progress[0])
        self.assertTrue(not any(t[2][0]==0 and t[3]<566 for t in emu.calls))
        self.assertNotEqual(idx.read_bytes(),old)
        with folder(amended) as db:
            new=db.get("reference/D300")[0]
        self.assertNotEqual(new["path"],base_entry["path"])
        self.assertEqual(sha256(self.root/"references"/base_entry["path"]),base_entry["sha256"])
        with Store(self.root/"references"/new["path"],read_only=True) as db:
            faults=[r for r in db.attempt_rows() if r[3]=="failed"]
            self.assertEqual(len(faults),1)
            self.assertEqual(faults[0][1],566)

    def test_hard_process_exit_marks_unconfirmed_attempt(self):
        target = self.root/"abrupt.sqlite"
        child = """import os,sys
from calibration_campaign.storage import Store
with Store(sys.argv[1]) as db:
    db.scan('lost', {})
    db.take('lost', 570, 0, 1, lambda: os._exit(37), 'emulator')
"""
        result = subprocess.run([sys.executable,"-c",child,str(target)],cwd=ROOT,
                                capture_output=True,check=False)
        self.assertEqual(result.returncode,37)
        with Store(target) as db:
            self.assertEqual(db.present("lost"),set())
            rows = list(db.attempt_rows())
            self.assertEqual(rows[0][3],"uncertain")
            frame = Frame(np.array([0],"<u2"),np.array([0],"<u2"),np.array([VALID],"u1"),{})
            db.take("lost",570,0,1,lambda:frame,"emulator")
            self.assertEqual(db.present("lost"),{(570,0)})
            self.assertEqual([r[3] for r in db.attempt_rows()],["uncertain","complete"])

    def test_partial_export_does_not_change_acquisition(self):
        class Fault(Emulator):
            def acquire(self,mode,upper,trim,code,pixels,**kwargs):
                if trim[0]==0 and code==566:
                    raise ConnectionError("mid-full")
                return super().acquire(mode,upper,trim,code,pixels,**kwargs)
        with self.assertRaises(ConnectionError):
            run(api.run_full_single,self.cfg,self.small,
                backend=Fault(prepare(self.cfg,self.small),self.cfg,self.small),currents=self.cur)
        partial,meta=read_campaigns(self.root)[0]
        config=replace(self.cfg,export_analysis_archive=True)
        with mock.patch("calibration_campaign.campaign.backend_context",side_effect=AssertionError):
            result = api.run_analysis(config=config,source_path=partial)
        self.assertNotEqual(result,partial)
        self.assertEqual(read_json(partial/"metadata"/"campaign.json"),meta)
        with zipfile.ZipFile(result/"analysis_for_chat.zip") as z:
            self.assertTrue(any(x.startswith("raw/refs/") for x in z.namelist()))
            self.assertIsNone(z.testzip())

    def test_failed_analysis_does_not_repeat_shots(self):
        with mock.patch("calibration_campaign.analysis.analyze",side_effect=RuntimeError("test plot interruption")):
            with self.assertRaisesRegex(RuntimeError,"test plot interruption"):
                run(api.run_full_single,self.cfg,self.small,currents=self.cur)
        p,doc=read_campaigns(self.root)[0]
        self.assertEqual(doc["acquisition_status"],"complete")
        self.assertEqual(doc["analysis_status"],"interrupted")
        q,emu=run(api.run_full_single,self.cfg,self.small,currents=self.cur)
        self.assertEqual(p,q)
        self.assertEqual(len(emu.calls),0)

    def test_fast_query_resume_checkpoint(self):
        from calibration_campaign.strategies import Query
        settings=legacy_settings(self.cfg)
        prep=prepare(settings,self.small)
        file=self.root/"adaptive.sqlite"
        fault=Emulator(prep,self.cfg,self.small,interrupt=4,reconnect_at=2)
        arguments=(1,np.array([0,1]),np.array([16,24]))
        qn=("CMP_C",200)
        v=float(prep["voltage"]["CMP_C"][574])
        with Store(file) as s:
            query=Query(Scanner(fault,s,prep,settings,self.small),qn,v,"ad",Coordinate(v,-1))
            with self.assertRaises(ConnectionError):
                query(*arguments)
            self.assertEqual(len(s.present("ad/r1/bin+0/base")),4)
        emu=Emulator(prep,self.cfg,self.small)
        with Store(file) as s:
            query=Query(Scanner(emu,s,prep,settings,self.small),qn,v,"ad",Coordinate(v,-1))
            got=query(*arguments)
            calls=list(s.attempt_rows())
        paid=len(emu.calls)+4
        self.assertLessEqual(paid,self.small.query_points*self.cfg.fast_repeats)
        self.assertEqual(sum(r[3]=="failed" for r in calls),1)
        self.assertEqual(sum(r[-1].get("upo_acquisition_attempt_count",0)==2 for r in calls),1)
        self.assertEqual(got["center"].shape,(2,))


class ModeTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root=Path(cls.temp.name)
        cls.settings=Settings(results_dir=cls.temp.name,generate_plots=False,export_analysis_archive=False)
        cls.fast,cls.fast_emu=run(api.run_fast,cls.settings)
        cls.full,cls.full_emu=run(api.run_full_all,replace(cls.settings,single_comparator="CMP_B"))
        cls.stat,cls.stat_emu=run(api.run_statistical,cls.settings,currents=(300,))
        cls.neural,cls.neural_emu=run(api.run_neural,cls.settings,currents=(300,))
        cls.ver,cls.ver_emu=run(api.run_verification,cls.settings,currents=(300,),source_path=cls.fast)
        cls.scurves,cls.scurves_emu=run(api.run_scurves,cls.settings,currents=(300,),source_path=cls.fast)
        cls.semi,cls.semi_emu=run(api.run_semifull,cls.settings)
        cls.all,cls.all_emu=run(api.run_allinclusive,replace(cls.settings,single_comparator="CMP_C"))

    def test_all_modes_and_no_silent_subsets(self):
        for path in (self.fast,self.full,self.stat,self.neural,self.ver,self.scurves,self.semi,self.all):
            self.assertEqual(read_json(path/"metadata"/"campaign.json")["acquisition_status"],"complete")
        for path,label,count in ((self.fast,"fast_done/",18),(self.full,"reference/",18),
                                 (self.all,"reference/",18),(self.all,"fast_done/",18)):
            with folder(path) as db:
                self.assertEqual(len(db.names(label)),count)
        with folder(self.full) as db:
            self.assertEqual(len({n.split("/")[1][0] for n in db.names("reference/")}),3)
        d=read_json(self.semi/"metadata"/"campaign.json")["semifull_reference_plan"]
        self.assertIn(["CMP_D",600],d["modes"])
        self.assertEqual(len(d["modes"]),len({tuple(m) for m in d["modes"]}))
        self.assertEqual(len(d["modes"]),1 if d["optimum"]==600 else 2)

    def test_dedup_maps_and_standalone_signal(self):
        with folder(self.ver) as s:
            mapped=[s.get(x)[0]["ref"] for x in s.names("verify_map/")]
            self.assertEqual(len(set(mapped)),len(s.names("verification/")))
            self.assertLess(len(set(mapped)),len(mapped))
            self.assertTrue(all(s.get(name) for name in set(mapped)))
        with folder(self.scurves) as s:
            entries=s.names("signal/")
            self.assertTrue(entries)
            for x in entries:
                p,_=s.get(x)
                self.assertEqual(p["exposure_s"],.010)
                self.assertEqual(p["nominal_n"],1000)
                self.assertEqual(p["frequency_khz"],100)
                self.assertEqual(len(p["pulses"]),3)
            for _,doc in s.scan_docs():
                tile=doc["tile"]
                if tile:
                    slots={(r//4,(c-16)//4) for c,r in tile}
                    self.assertEqual(len(slots),len(tile))

    def test_actual_cost_and_maximum_query(self):
        with folder(self.neural) as db:
            all_traces=db.names("trace/D300/")
            self.assertEqual({x.rsplit("/",1)[1] for x in all_traces if "/live/" in x}&set(NEURAL),set(NEURAL))
            self.assertEqual({x.rsplit("/",1)[1] for x in all_traces if "/offline/" in x}&set(NEURAL),set(NEURAL))
            self.assertTrue(any(x.endswith("/full_fixed") for x in all_traces))
            for x in all_traces:
                spec,d=db.get(x)
                self.assertTrue((np.sum(d["paid"]>=0,axis=1)<=6).all())
                self.assertLessEqual(np.nanmax(d["points"]),64)
                self.assertEqual(spec["budgets"],[2,3,4,6])
                if spec["status"]=="offline":
                    self.assertGreater(spec["simulated_exposures"],0)
            scans=db.scan_docs()
            self.assertFalse(any("/offline/" in n for n,_ in scans))
            attempts=db.db.execute("SELECT COUNT(*) FROM attempts WHERE status='complete'").fetchone()[0]
        self.assertEqual(attempts,len(self.neural_emu.calls))
        metrics=pd.read_csv(self.neural/"metrics"/"accuracy.csv")
        self.assertIn("full_reference",metrics.evaluation.unique())
        self.assertTrue((metrics.n_valid<=metrics.population).all())
        self.assertTrue((metrics.coverage<=1.).all())

    def test_analysis_figures_and_portable_archive(self):
        before=(self.semi/"metrics"/"accuracy.csv").read_bytes()
        c=replace(self.settings,generate_plots=True,export_analysis_archive=True)
        with mock.patch("calibration_campaign.campaign.backend_context",side_effect=AssertionError):
            result=api.run_analysis(config=c,source_path=self.semi)
        self.assertNotEqual(result,self.semi)
        self.assertEqual(before,(result/"metrics"/"accuracy.csv").read_bytes())
        self.assertEqual(before,(self.semi/"metrics"/"accuracy.csv").read_bytes())
        names={p.stem for p in (result/"figures").rglob("*.png")}
        self.assertGreaterEqual(len(names),9)
        self.assertEqual(names,{p.stem for p in (result/"figures").rglob("*.svg")})
        self.assertIn("Синтетические",next((result/"figures").rglob("01_individual.svg")).read_text(encoding="utf-8"))
        extracted=self.root/"portable"
        with zipfile.ZipFile(result/"analysis_for_chat.zip") as z:
            self.assertIsNone(z.testzip())
            z.extractall(extracted)
        with zipfile.ZipFile(result/"analysis_overview.zip") as z:
            self.assertFalse(any(x.startswith("raw/") for x in z.namelist()))
        with (extracted/"manifests"/"files.csv").open() as manifest:
            for row in csv.DictReader(manifest):
                self.assertEqual(sha256(extracted/row["path"]),row["sha256"])
        # The path is not inside the original absolute reference directory.
        replayed = api.run_analysis(config=replace(c,results_dir=str(extracted/"elsewhere"),
                         generate_plots=False,export_analysis_archive=False),source_path=extracted)
        self.assertEqual(before,(replayed/"metrics"/"accuracy.csv").read_bytes())
