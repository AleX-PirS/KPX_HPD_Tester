from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import os
import sqlite3
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from calibration_campaign import run_full_single
from calibration_campaign.backend import Frame, READ_ERROR, SATURATED, VALID
from calibration_campaign.campaign import _config_signature
from calibration_campaign.monitor_data import Reader, interpret, readonly, status
from calibration_campaign.reference import ReferencePlan, assess_frame, legacy_settings
from calibration_campaign.reference_study import HistoricalView
from calibration_campaign.scans import Profile, Replay, Scanner
from calibration_campaign.settings import Limits, Settings, prepare
from calibration_campaign.storage import Store, read_json, utc, write_json
from calibration_campaign.time_model import estimate, estimate_v03
from run_calibration_campaign import launch_monitor


class Synthetic:
    kind = "emulator"

    def __init__(self, prep, pixels, fn, stop=None):
        self.prep,self.pixels,self.fn,self.stop=prep,pixels,fn,stop
        self.calls=[]

    def acquire(self, mode, upper, trim, code, pixels, **options):
        request=(trim[0],code)
        self.calls.append(request)
        if self.stop and self.stop(request,self.calls):
            raise ConnectionError("przerwanie testowe")
        indices=[self.pixels.index(p) for p in pixels]
        count,flags=self.fn(trim[0],code,indices)
        return Frame(np.array(count,"<u2"),np.zeros(len(pixels),"<u2"),
                     np.array(flags,"u1"),dict(exposure_s=.01,get_pixel_requests=len(pixels)))


class AdaptiveTests(TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.settings=Settings(results_dir=str(self.root),single_comparator="CMP_B",
                               generate_plots=False,export_analysis_archive=False,
                               measurement_profile="bounded",legacy_protocol=True,
                               scurve_amplitudes_mv=(20,40,80))
        self.limits=replace(Limits(),pixels=((16,0),(17,0),(16,1),(17,1)),
                            globals=(399,400,401,550,750,751,1023),trims=(0,16,31),
                            pilot_points=3,query_points=3,verify_points=3)
        self.prep=prepare(self.settings,self.limits)
        self.mode=("CMP_B",100)

    def verify_production_contract(self):
        p=ReferencePlan.from_settings(self.settings,Limits())
        self.assertEqual(p.codes,tuple(range(400,751)))
        self.assertEqual(p.trims,tuple(range(32)))
        self.assertEqual(len(p.codes)*len(p.trims),11232)
        old=ReferencePlan.from_settings(legacy_settings(self.settings),Limits())
        self.assertEqual(len(old.codes)*len(old.trims)*old.repeats,65536)

    def run_reference(self, backend, settings=None, **options):
        with redirect_stdout(StringIO()):
            path=run_full_single(config=settings or self.settings,limits=self.limits,
                                 backend=backend,currents=(100,),**options)
        with Store(path/"raw"/"campaign.sqlite",read_only=True,frozen=True) as db:
            entry=db.get("reference/B100")[0]
        return path,self.root/"references"/entry["path"],entry

    def test_exact_grid_and_every_num(self):
        self.verify_production_contract()

    def test_stop_after_first_and_retry_only_second(self):
        def fn(k,g,indices):
            return [int(g==550)]*len(indices),[VALID]*len(indices)
        options=replace(self.settings,reference_anchor_expand=False)
        raw=self.root/"partial.sqlite"
        target="full/16"
        points=(400,550,750)
        fault=Synthetic(self.prep,self.limits.pixels,fn,
                        stop=lambda request,history: history.count(request)==2)
        with Store(raw) as j:
            scanner=Scanner(fault,j,self.prep,options,self.limits)
            with self.assertRaises(ConnectionError):
                scanner.scan(target,self.mode,(16,)*4,points,2,profile=False,adaptive_reference=True)
            self.assertEqual(j.present(target),{(400,0),(550,0)})
        restored=Synthetic(self.prep,self.limits.pixels,fn)
        with Store(raw) as j:
            scanner=Scanner(restored,j,self.prep,options,self.limits)
            summary=scanner.scan(target,self.mode,(16,)*4,points,2,profile=False,adaptive_reference=True)
            self.assertEqual(restored.calls,[(16,550),(16,750)])
            self.assertEqual(summary["skipped"],2)
            self.assertEqual(summary["complete"],3)
            self.assertEqual(j.frame(target,400,0).details["reference_second"],"intentionally_skipped")
            self.assertIsNone(j.frame(target,400,1))
            self.assertEqual(j.frame(target,550,1).details["reference_second"],"recorded")

    def test_invalid_is_not_zero_and_saturation_is_positive(self):
        def fn(k,g,indices):
            if g==400:
                return [0]*len(indices),[VALID|SATURATED]*len(indices)
            if g==401:
                return [0]*len(indices),[READ_ERROR]*len(indices)
            return [0]*len(indices),[VALID]*len(indices)
        emulator=Synthetic(self.prep,self.limits.pixels,fn)
        with Store(self.root/"partial.sqlite") as db:
            scan=Scanner(emulator,db,self.prep,self.settings,self.limits)
            out=scan.scan("full/16",self.mode,(16,)*4,(400,401,550),2,profile=False,adaptive_reference=True)
            self.assertEqual((out["positive"],out["incomplete"],out["skipped"]),(1,1,1))
            self.assertEqual(len(emulator.calls),5)
            self.assertNotEqual(db.frame("full/16",401,0).details["reference_frame_status"],"zero")

    def test_anchor_expansion_both_sides_no_other_trim_expansion(self):
        def fn(k,g,indices):
            peaks=(400,399,751,None) if k==16 else (None,)*4
            return [int(peaks[i]==g) for i in indices],[VALID]*len(indices)
        path,source,entry=self.run_reference(Synthetic(self.prep,self.limits.pixels,fn))
        self.assertEqual(entry["coverage"]["additional_points"],3)
        self.assertEqual(entry["coverage"]["anchor_before"]["with_observed_response"],1)
        self.assertEqual(entry["coverage"]["anchor_after"]["with_observed_response"],3)
        self.assertEqual(entry["coverage"]["anchor_before"]["boundary_response"],1)
        self.assertTrue(entry["coverage"]["warnings"])
        with Store(source,read_only=True,frozen=True) as db:
            self.assertEqual(set(dict(db.scan_docs())),{"full/00","full/16","full/31","anchor/16"})
            self.assertIsNone(db.frame("full/00",399,0))
            replay=Replay(db,self.prep,self.settings,self.limits)
            upper=self.prep["upper"]["CMP_B"]
            g399=replay.acquire(self.mode,upper,(16,)*4,399,self.limits.pixels,repeat=1)
            skipped=replay.acquire(self.mode,upper,(16,)*4,401,self.limits.pixels,repeat=1)
            absent=replay.acquire(self.mode,upper,(16,)*4,550,self.limits.pixels,repeat=2)
            self.assertEqual(g399.count[1],1)
            self.assertFalse(skipped.flags.any())
            self.assertEqual(absent.details["historical_observation_status"],"unavailable")
            self.assertEqual(absent.details["historical_unavailable_samples"],4)
        self.assertTrue((path/"features"/"reference_B100.npz").is_file())

    def test_all_anchor_pixels_found_in_band(self):
        def fn(k,g,indices):
            return [int(k==16 and g==550)]*len(indices),[VALID]*len(indices)
        _,source,entry=self.run_reference(Synthetic(self.prep,self.limits.pixels,fn))
        self.assertEqual(entry["coverage"]["additional_points"],0)
        self.assertEqual(entry["coverage"]["anchor_after"]["with_observed_response"],4)
        with Store(source,read_only=True,frozen=True) as db:
            self.assertNotIn("anchor/16",dict(db.scan_docs()))

    def test_incomplete_frames_block_seal_but_are_preserved(self):
        def fn(k,g,indices):
            return [0]*len(indices),[READ_ERROR if k==31 and g==550 else VALID]*len(indices)
        with self.assertRaisesRegex(RuntimeError,"без публикации"):
            self.run_reference(Synthetic(self.prep,self.limits.pixels,fn))
        source=next((self.root/"references").rglob("*.sqlite"))
        with Store(source,read_only=True,frozen=True) as db:
            self.assertIsNone(db.get("seal"))
            self.assertEqual(db.get("reference_coverage")[0]["incomplete"],1)
            self.assertEqual(db.present("full/31") & {(550,0),(550,1)},{(550,0),(550,1)})

    def test_reference_policy_and_old_replay(self):
        def fn(k,g,indices):
            return [int(g==550)]*len(indices),[VALID]*len(indices)
        backend=lambda:Synthetic(self.prep,self.limits.pixels,fn)
        path,source,adaptive=self.run_reference(backend())
        strict=legacy_settings(self.settings)
        with self.assertRaises(FileNotFoundError):
            self.run_reference(backend(),replace(strict,reference_policy="require"))
        _,fixed,legacy=self.run_reference(backend(),strict)
        self.assertNotEqual(adaptive["path"],legacy["path"])
        view_backend=backend()
        self.run_reference(view_backend,replace(strict,reference_policy="require"))
        self.assertFalse(view_backend.calls)
        with Store(fixed,read_only=True,frozen=True) as db:
            view=HistoricalView(db)
            self.assertTrue(view.exposed("full/16",16,550,1))
            self.assertFalse(view.exposed("full/16",16,400,1))
            self.assertFalse(view.exposed("full/16",16,399,0))

    def test_model_counts_and_single_frame_uncertainty(self):
        model=estimate_v03("full_single",p_positive=.35)
        self.assertAlmostEqual(model["reference_exposures"],6*11232*1.35)
        self.assertEqual(estimate_v03("fast")["frames"],estimate("fast")["frames"])
        profile=Profile(np.array([400]),np.array([500.]),np.array([[[0.],[np.nan]]]),
                        np.zeros((1,2,1),bool))
        mean,sem,count=profile.aggregate()
        self.assertEqual(mean[0,0],0)
        self.assertTrue(np.isnan(sem[0,0]))
        self.assertEqual(count[0,0],1)


class MonitorTests(TestCase):
    def test_active_wal_read_and_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            campaign=root/"campaigns"/"fixture"
            source=campaign/"raw"/"campaign.sqlite"
            meta=dict(id="fixture",active_pixels=[(31,2),(16,0)],masked=[],
                      created=utc(),acquisition_status="running")
            write_json(campaign/"metadata"/"campaign.json",meta)
            doc=dict(mode=("CMP_B",100),trim=[16,16],pixel_indices=[0,1],grid=[500],repeats=1)
            progress=dict(comparator="CMP_B",bias_code=100,phase="pilot/B100/noise16/base",
                          global_code=500,utc=utc())
            write_json(campaign/"metadata"/"progress.json",progress)
            with Store(source) as journal:
                journal.scan(progress["phase"],doc)
                journal.take(progress["phase"],500,0,2,
                             lambda:Frame(np.array([73,11]),np.zeros(2),np.array([VALID,VALID]),{}),"emulator")
                self.assertGreater(source.with_name(source.name+"-wal").stat().st_size,0)
                view=Reader().read(campaign,root,pix=(31,2))
                data=interpret(view,2.,{})
                self.assertEqual(data["layers"]["count"][47],73)
                self.assertEqual(data["layers"]["count"][0],11)
                self.assertEqual(data["curve"]["samples"][0][-1],73)
                self.assertTrue(np.isnan(data["layers"]["repeat"]).all())
                self.assertEqual(journal.frame(progress["phase"],500,0).count[0],73)
            self.assertEqual(status(meta,dict(utc="2001-01-01T00:00:00+00:00")),"данные устарели")

    def test_readonly_and_busy_sqlite_recover(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"locked.sqlite"
            with sqlite3.connect(path) as writer:
                writer.execute("CREATE TABLE example (name TEXT)")
                with readonly(path) as observer:
                    with self.assertRaises(sqlite3.OperationalError):
                        observer.execute("INSERT INTO example VALUES ('rejected')")
                writer.execute("BEGIN EXCLUSIVE")
                with self.assertRaises(sqlite3.OperationalError):
                    with readonly(path) as observer:
                        observer.execute("SELECT COUNT(*) FROM example").fetchone()
                writer.rollback()
                with readonly(path) as observer:
                    self.assertEqual(observer.execute("SELECT COUNT(*) FROM example").fetchone()[0],0)

    def test_gui_configuration_does_not_change_science_identity(self):
        settings=Settings(mode="full_single")
        limits=Limits()
        prep=prepare(settings,limits)
        before=_config_signature(settings,limits,prep,"emulator",(100,))
        after=_config_signature(replace(settings,enable_live_gui=False,
                                gui_matrix_update_s=20,gui_workers=1),limits,prep,"emulator",(100,))
        self.assertEqual(before,after)

    def test_orchestrator_launch_is_optional_and_failure_isolated(self):
        with patch("run_calibration_campaign.subprocess.Popen") as popen:
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/"id"
                (path/"metadata").mkdir(parents=True)
                launch_monitor(path,Path(temp))
                self.assertIn("--campaign",popen.call_args.args[0])
                if os.name=="nt":
                    self.assertTrue(popen.call_args.kwargs["creationflags"])
                else:
                    self.assertTrue(popen.call_args.kwargs["start_new_session"])
