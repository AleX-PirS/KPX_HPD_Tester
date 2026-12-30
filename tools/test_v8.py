"""V8 deterministic unit tests, no laboratory connection."""
import itertools, json, math, sys, tempfile, unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from calibration_campaign.settings import Settings,Limits,prepare
from calibration_campaign.storage import canonical,write_progress_json,write_json
from calibration_campaign.v8_joint import joint_codes,estimate_remaining
from kpx_v063.production import production_options
from calibration_campaign.release import verify_release


class V8Tests(unittest.TestCase):
    def test_default_and_clock_profiles(self):
        s=Settings.from_user();s.validate()
        self.assertTrue(s.version8)
        self.assertEqual((s.clock_sclk_mhz,s.clock_fclk_mhz),(10,50))
        self.assertEqual(s.model_mode,"replay")
        self.assertEqual(s.current_codes,(300,))
        self.assertEqual(s.comparators,("CMP_B","CMP_C","CMP_D"))
        self.assertEqual((s.noise_exposure_us,s.exposure_us),(2000,10000))
        for speed in (5,10):
            cfg=replace(s,clock_sclk_mhz=speed,clock_fclk_mhz=5*speed)
            for plan in production_options(cfg):
                self.assertEqual(plan.clocks.configure,5*speed)
                self.assertEqual(plan.clocks.standby,5*speed)
                self.assertEqual(plan.clocks.sclk.fifo,speed)
        with self.assertRaises(ValueError):
            production_options(replace(s,clock_sclk_mhz=20,clock_fclk_mhz=100))
        self.assertTrue(verify_release())

    def test_json_numpy(self):
        obj=json.loads(canonical({"int":np.int64(11),"bool":np.bool_(True),"array":np.array([1,2])}))
        self.assertEqual(obj,{"int":11,"bool":True,"array":[1,2]})
        with self.assertRaises(ValueError): canonical({"bad":np.float64(np.nan)})
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"progress.json"
            self.assertTrue(write_progress_json(p,{"committed":np.int64(7),"eta":np.nan},advisory=True))
            self.assertEqual(json.loads(p.read_bytes()),{"committed":7,"eta":None})
            with patch("calibration_campaign.storage.os.replace",side_effect=PermissionError("locked")),patch("calibration_campaign.storage.time.sleep"):
                self.assertFalse(write_progress_json(p,{"committed":8},advisory=True))
            self.assertEqual(json.loads(p.read_bytes())["committed"],7)
            with self.assertRaises(TypeError): write_json(p,{"bad":object()})
            self.assertFalse(write_progress_json(p,{"bad":object()},advisory=True))

    def test_dp_exact(self):
        r=np.random.default_rng(714)
        for n in (2,3,4):
            for lam in (0.,.25,1.,4.):
                for _ in range(8):
                    a=r.normal(540,5,(n,7));a[0,0]=np.nan
                    chosen=joint_codes(a,540.,2.,lam)
                    def rank(q):
                        v=a[np.arange(n),q]
                        if not np.isfinite(v).all():return (math.inf,math.inf)
                        return (-np.sum(abs(v-540)<=2),np.sum((v-540)**2)+lam*np.sum(np.diff(v)**2))
                    best=min(rank(q) for q in itertools.product(range(7),repeat=n))
                    actual=rank(tuple(chosen))
                    self.assertEqual(actual[0],best[0])
                    self.assertAlmostEqual(actual[1],best[1])
        self.assertIsNone(joint_codes([[1,2],[np.nan,np.nan]],1.,1.))

    def test_eta_no_false_scope_extrapolation(self):
        d={"progress_stages":{"by_kind":{"reference":2,"models":1}},
           "stages":{"reference/B300":{"status":"complete","elapsed_s":12}}}
        self.assertIsNone(estimate_remaining(d))
        d["stages"]["models/B300"]={"status":"complete","elapsed_s":2}
        self.assertEqual(estimate_remaining(d),12.)


if __name__=="__main__":
    unittest.main()
