"""No hardware or Qt: release regressions of the direct-launch patch."""
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from calibration_campaign.storage import ProgressPublisher, read_json
from calibration_campaign.monitor_report_v8 import accuracy_frontier, report_html


class V81Test(unittest.TestCase):
    def test_latest_wins(self):
        started,release=Event(),Event()
        calls=[]
        from calibration_campaign.storage import write_progress_json
        def delayed(path,value,**kwargs):
            calls.append(value["committed"])
            if len(calls)==1:
                started.set()
                if not release.wait(5):
                    raise RuntimeError("test timed out")
            return write_progress_json(path,value,**kwargs)
        with tempfile.TemporaryDirectory() as t, patch("calibration_campaign.storage.write_progress_json",side_effect=delayed):
            path=Path(t)/"progress.json"
            writer=ProgressPublisher(path)
            try:
                writer.publish({"committed":1})
                self.assertTrue(started.wait(5))
                for i in range(2,101):
                    writer.publish({"committed":i})
            finally:
                release.set(); writer.close()
            self.assertEqual(calls,[1,100])
            self.assertEqual(read_json(path),{"committed":100})
            self.assertEqual(writer.metrics()["coalesced"],98)
            self.assertEqual(writer.metrics()["written"],2)

    def test_progress_io_error_does_not_abort(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"progress.json"
            with patch("calibration_campaign.storage.os.replace",side_effect=OSError("test I/O fault")):
                writer=ProgressPublisher(p)
                writer.publish({"committed":1})
                writer.close()
            self.assertEqual(writer.metrics()["failed"],1)
            self.assertFalse(p.exists())

    def test_compare_like_with_like(self):
        base=dict(comparator="CMP_B",bias_code=300,source="emulator",calibration_origin="REPLAY",
                  goal="nominal",target_mv=540.,evaluation="independent_control",population=100,
                  budget=8,coverage=.9,fraction_2_0=.7)
        data=pd.DataFrame([dict(base,method="a",rmse_mv=1.),
                           dict(base,method="b",rmse_mv=2.),
                           dict(base,method="c",rmse_mv=.5,coverage=.8),
                           dict(base,method="d",rmse_mv=.1,budget=16),
                           dict(base,method="e",rmse_mv=.1,evaluation="reference_same_observables")])
        r=accuracy_frontier(data).set_index("method")
        self.assertTrue(r.loc["a","pareto_accuracy_coverage"])
        self.assertFalse(r.loc["b","pareto_accuracy_coverage"])
        self.assertTrue(r.loc["c","pareto_accuracy_coverage"])
        self.assertTrue(r.loc["d","pareto_accuracy_coverage"])
        self.assertTrue(r.loc["e","pareto_accuracy_coverage"])
        self.assertIn("Нет метаданных",report_html([Path("/nonexistent")]))


if __name__=="__main__":
    unittest.main()
