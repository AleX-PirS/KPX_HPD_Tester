"""Network-isolated comparison tests."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from calibration_campaign.backend import Frame, VALID
from calibration_campaign.settings import PIXELS, ROOT
from calibration_campaign.storage import Store, read_json
from backend_benchmark.acquire import Study, profile_check, run_next
from backend_benchmark.analysis import classification, paired
from backend_benchmark.cli import demo_study, linked_control
from backend_benchmark.demo import Synthetic
from backend_benchmark.plan import Criteria, budget, build, fixture_anchors, pilot_grid, preflight
from backend_benchmark.report import main_analysis, render, scaling
from backend_benchmark.timing import Timing


PIXELS_SUBSET=tuple((c,r) for c,r in PIXELS if c%4==0 and r%4==0)


class CompareTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg,cls.limits,cls.prep,cls.common=preflight(pixels=PIXELS_SUBSET)

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.addCleanup(patch.stopall)
        self.dial=patch("socket.create_connection",side_effect=AssertionError("network not allowed")).start()

    def study(self,name,short=False):
        plan=build("QUICK",self.common,fixture_anchors(),criteria=Criteria(accepted=True))
        if short:
            plan["rounds"]=[sequence[:5] for sequence in plan["rounds"]]
        return Study.create(self.root/name,plan,self.prep)

    def test_plans_budget_and_exact_repetitions(self):
        for profile in ("QUICK","STANDARD","EXTENDED"):
            plan=build(profile,self.common,fixture_anchors())
            estimate=budget(plan)
            totals=sum(len(p) for p in plan["rounds"])
            if profile=="QUICK":
                self.assertEqual([x["id"] for x in plan["blocks"]],["A1","B1","B2","A2"])
                self.assertTrue(400<=totals<=650)
            else:
                self.assertTrue(1300<=totals<=1900)
                for arm in plan["rounds"]:
                    self.assertEqual([x["code"] for x in arm if x["test"]=="T02"],list(range(750,399,-1)))
            for block in plan["blocks"]:
                matched=[x for x in plan["blocks"] if x["round"]==block["round"] and x["backend"]=="LEGACY"]
                self.assertEqual(len(matched),1)
                self.assertEqual(plan["rounds"][matched[0]["round"]],plan["rounds"][block["round"]])
            self.assertGreater(estimate["frames"],400)
        self.assertEqual(len(pilot_grid(self.common)),455)
        self.assertEqual(len(pilot_grid(self.common,8)),903)
        ext=build("EXTENDED",self.common,fixture_anchors(),options=("skip_reload","sclk_5"))
        self.assertEqual(len(ext["rounds"][2]),12)
        self.assertEqual(len([b for b in ext["blocks"] if b.get("feature")]),4)
        self.dial.assert_not_called()

    def test_plan_and_calibrated_axis_integrity(self):
        study=self.study("sealed",True)
        path=study.path/"plan.json"
        path.write_bytes(path.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError,"контрольная сумма"):
            Study(study.path)
        study=self.study("lut",True)
        data=np.load(study.path/"inputs/voltage_mv.npy")
        data[4]+=1
        np.save(study.path/"inputs/voltage_mv.npy",data)
        with self.assertRaises(ValueError):
            study.voltage()

    def test_failed_fifo_restart_new_instance_and_preserved_shots(self):
        study=self.study("resume",True)
        with self.assertRaisesRegex(EOFError,"FIFO"):
            run_next(study,fixture=Synthetic(seed=9,fault="fifo"))
        path=study.folder(study.next_block())/"raw/campaign.sqlite"
        with Store(path,read_only=True) as db:
            before=db.db.execute("SELECT payload FROM shots").fetchone()[0]
        reopened=Study(study.path)
        self.assertEqual(reopened.next_block()["id"],"A1")
        run_next(reopened,fixture=Synthetic(seed=37))
        self.assertEqual(reopened.next_block()["backend"],"DIRECT_COMPAT")
        with Store(path,read_only=True) as db:
            self.assertEqual(before,db.db.execute("SELECT payload FROM shots ORDER BY scan").fetchone()[0])
            self.assertEqual(db.db.execute("SELECT COUNT(*) from shots").fetchone()[0],5)
            self.assertEqual(db.db.execute("SELECT COUNT(*) from attempts WHERE status='failed'").fetchone()[0],1)
        self.dial.assert_not_called()

    def test_fault_exposure_configuration_missing_decode(self):
        for fault,issue in (("exposure","exposure_mismatch"),("configuration","configuration_mismatch"),
                            ("missing","missing_pixel"),("lfsr","invalid_lfsr")):
            study=self.study(fault,True)
            if fault in ("exposure","configuration"):
                with self.assertRaisesRegex(RuntimeError,issue):
                    run_next(study,fixture=Synthetic(fault=fault))
            else:
                run_next(study,fixture=Synthetic(fault=fault))
            first=study.folder(study.plan["blocks"][0])/"raw/campaign.sqlite"
            with Store(first,read_only=True) as db:
                frame=db.frame("P0001",study.plan["rounds"][0][0]["code"],0)
                self.assertIn(issue,frame.details["technical"])
        frame=Frame(np.array([2]),np.array([65535]),np.array([17],dtype="u1"),
                    dict(exposure_s=.01,counter="high"))
        evidence=profile_check(frame,self.common,{"id":"T","signal":False},1,True)
        self.assertIn("raw_decode_mismatch",evidence["technical"])

    def test_stop_and_replay_control_preserve_parent(self):
        study=self.study("parent")
        stop=Event()
        stop.set()
        from calibration_campaign.interfaces import StopRequested
        with self.assertRaises(StopRequested):
            run_next(study,fixture=Synthetic(),stop=stop)
        self.assertEqual(study.next_block()["id"],"A1")
        child=linked_control(study,direct="DIRECT_COMPAT")
        self.assertEqual(child.plan["control_parent"],study.manifest["plan_sha256"])
        self.assertLess(len(child.plan["rounds"][0]),len(study.plan["rounds"][0]))
        self.assertEqual(Study(study.path).manifest,study.manifest)

    def test_time_and_scaling_avoid_nested_sums(self):
        timing=Timing()
        timing.start_frame("T02")
        timing.add("wire:SPI_READ_FIFO_HIGH",.010,rx=2048)
        timing.add("fsm:readout_total",.012)
        timing.add("delay:shutter",.010)
        timing.add("v05:stand_acquire",.030)
        timing.add("sqlite_write",.030)
        parts=timing.finish_frame(.032)
        self.assertAlmostEqual(sum(parts.values()),.032)
        self.assertNotIn("fsm:readout_total",parts)
        self.assertEqual(timing.report()[0]["n"],1)
        a=scaling("LEGACY",[],dict(n=100,mean_s=1.1,valid_pixels=51200,
                                   parts={"upo_pixel_reads":30}),{}) 
        self.assertAlmostEqual(a[1]["forecast_cycle_s"],.8+64*.3)
        self.assertLess(a[1]["forecast_cycle_s"],64*1.1)

    def test_predeclared_pass_fail_inconclusive(self):
        pixels=PIXELS_SUBSET
        n=len(pixels)
        base=np.linspace(0,5,n)
        quiet=paired(base,base+.1,pixels)[0]
        shift=paired(base,base+4,pixels)[0]
        relative=paired(base,base+.005,pixels)[0]
        fields=("center","width","left","right","left_width","right_width","plateau_relative")
        settled=dict.fromkeys(fields,quiet)
        settled["plateau_relative"]=relative
        c=Criteria(accepted=True).__dict__
        self.assertEqual(classification(settled,settled,[],c)[0],"PASS")
        self.assertEqual(classification(dict(settled,center=shift),settled,[],c)[0],"FAIL")
        self.assertEqual(classification(dict(settled,width=shift),settled,[],c)[0],"FAIL")
        self.assertEqual(classification(settled,dict(settled,center=shift),[],c)[0],"INCONCLUSIVE")
        self.assertEqual(classification(settled,settled,["fifo"],c)[0],"FAIL")

    def test_measured_variability_shift_and_report(self):
        study=self.study("data")
        for i in range(4):
            run_next(study,fixture=Synthetic(seed=83+i,shift_codes=12. if i in (1,2) else 0.))
        outcome=main_analysis(study)
        comparison=outcome["comparatives"]["DIRECT_COMPAT"]
        self.assertEqual(comparison["status"],"FAIL")
        self.assertGreater(abs(comparison["metrics"]["center"]["median"]),2)
        report=render(study)
        self.assertTrue(report.is_file())
        self.assertEqual(len(list((report.parent/"figures").glob("*.svg"))),14)
        self.assertIn("Синтетические данные",report.read_text())
        self.assertTrue((report.parent/"customer/scaling.png").is_file())
        self.assertTrue(all(b["status"]=="complete" for b in outcome["blocks"]))

    def test_permutation_and_width_change_in_paid_profiles(self):
        plan=build("QUICK",self.common,fixture_anchors(),criteria=Criteria(accepted=True))
        for index,arm in enumerate(plan["rounds"]):
            plan["rounds"][index]=[row for row in arm if row["test"] in ("T02","T06")]
        study=Study.create(self.root/"geometry",plan,self.prep)
        for i in range(4):
            run_next(study,fixture=Synthetic(seed=i+4,width_factor=1.8 if i in (1,2) else 1.,
                                            permute=i in (1,2)))
        result=main_analysis(study)["comparatives"]["DIRECT_COMPAT"]
        self.assertGreater(result["metrics"]["width"]["median"],.5)
        self.assertGreater(result["metrics"]["map_pattern"]["mae"],0)
        self.assertEqual(result["status"],"FAIL")

    def test_asymmetric_pattern_detects_reversed_order_without_width_change(self):
        plan=build("QUICK",self.common,fixture_anchors(),criteria=Criteria(accepted=True))
        for index,arm in enumerate(plan["rounds"]):
            plan["rounds"][index]=[row for row in arm if row["test"] in ("T02","T06")]
        study=Study.create(self.root/"permutation",plan,self.prep)
        for i in range(4):
            run_next(study,fixture=Synthetic(seed=i+113,permute=i in (1,2)))
        result=main_analysis(study)["comparatives"]["DIRECT_COMPAT"]
        self.assertEqual(result["reason"],"asymmetric_map_response_mismatch")
        self.assertLess(result["metrics"]["map_pattern"]["spatial_correlation"],
                        result["metrics"]["map_pattern"]["legacy_spatial_correlation"])


class QtTests(TestCase):
    def test_existing_panel_opens_comparison(self):
        from PyQt6.QtWidgets import QApplication,QPushButton
        from backend_benchmark.gui import BenchmarkDialog,HardwareWindowV062
        app=QApplication.instance() or QApplication(["benchmark-test"])
        window=HardwareWindowV062()
        window.show()
        self.assertTrue(any("Сравнительная" in b.text() for b in window.findChildren(QPushButton)))
        dialog=BenchmarkDialog(window)
        dialog.show()
        app.processEvents()
        self.assertIn("экспозиций",dialog.plan_label.text())
        self.assertFalse(dialog.go.isEnabled())
        dialog.reject()
        window.close()
        app.processEvents()
