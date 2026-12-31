"""V9 regression: no laboratory connection."""
import os, sqlite3, subprocess, sys, tempfile, unittest, time
from pathlib import Path
from dataclasses import replace
import numpy as np
from calibration_campaign.backend import Frame, VALID
from calibration_campaign.storage import Store
from calibration_campaign.v9_joint import optimize_target,choose_codes,suitability
from calibration_campaign_tests.test_v05 import setup, scan, TestHeads

def frame(n=8):
    a=np.arange(n,dtype=np.uint16)
    return Frame(a,a.copy(),np.full(n,VALID,dtype=np.uint8),{})

class V9Tests(unittest.TestCase):
    def test_exact_common_target(self):
        rng=np.random.default_rng(42)
        for _ in range(25):
            a=rng.normal(540,5,(3,6,5)); a[rng.random(a.shape)<.2]=np.nan
            t=optimize_target(a,1.4)
            x=a[np.isfinite(a)]
            e=np.unique(np.r_[x-1.4,x+1.4])
            def score(v):
                q,y=choose_codes(a,v); s=suitability(y,v,1.4)
                return int(s["all_hit"].sum()),int(s["hit"].sum())
            best=max(map(score,np.r_[e,(e[1:]+e[:-1])/2]))
            self.assertEqual(score(t),best)

    def test_durable_chain(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"db.sqlite"
            with Store(p,chain_commit=True) as db, sqlite3.connect(p) as read:
                db.scan("s",{})
                db.take("s",1,0,8,frame,"emulator")
                self.assertEqual(db.pending_shots,1)
                self.assertEqual(db.durable_shots_saved,0)
                self.assertEqual(read.execute("select status from attempts").fetchall(),[("started",)])
                db.take("s",2,0,8,frame,"emulator")
                self.assertEqual(read.execute("select status from attempts order by id").fetchall(),[("complete",),("started",)])
                self.assertEqual(db.durable_shots_saved,1)
                db.flush()
                self.assertEqual(read.execute("select count(*) from shots").fetchone()[0],2)

    def test_process_exit_never_accepts_uncommitted_frame(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"db.sqlite"
            subprocess.run([sys.executable,"-c",
              "from calibration_campaign.storage import Store; from calibration_campaign_tests.test_v9 import frame; import sys,os; "
              "db=Store(sys.argv[1],chain_commit=True); db.scan('s',{}); "
              "db.take('s',1,0,8,frame,'emulator'); db.take('s',2,0,8,frame,'emulator'); os._exit(23)",
              str(p)],check=False)
            with Store(p,chain_commit=True) as db:
                self.assertEqual(db.present("s"),{(1,0)})
                self.assertEqual([x[3] for x in db.attempt_rows()],["complete","uncertain"])
                db.take("s",2,0,8,frame,"emulator"); db.flush()
                self.assertEqual(db.present("s"),{(1,0),(2,0)})
                self.assertEqual(db.db.execute("PRAGMA quick_check").fetchone()[0],"ok")

    def test_scurve_quality_against_fixed(self):
        results=[]
        for quality in (False,True):
            s,l,p=setup(scurve_quality_repeats=quality)
            with tempfile.TemporaryDirectory() as d,Store(Path(d)/"db.sqlite",chain_commit=True) as db:
                dev=TestHeads(l.pixels)
                _,v=scan(db,s,l,p,dev)
                results.append((len(dev.calls),v))
        a,b=results
        self.assertLess(b[0],a[0])
        np.testing.assert_array_equal(a[1]["levels_reliable"],b[1]["levels_reliable"])
        np.testing.assert_allclose(a[1]["v50_mv"],b[1]["v50_mv"],equal_nan=True)
        self.assertGreater(b[1]["omitted_quality_repeats"].sum(),0)
        print(f"synthetic S-curves: {a[0]} -> {b[0]} physical calls, {b[1]['omitted_quality_repeats'].sum()} omitted reads")

    def test_joint_missing_is_not_success(self):
        a=np.array([[540.,540.,540.],[540.,np.nan,544.],[540.,540.,540.]])
        s=suitability(a,540.,2.)
        np.testing.assert_array_equal(s["all_hit"],[True,False,False])
        np.testing.assert_array_equal(s["complete"],[True,False,True])

if __name__=="__main__":
    unittest.main()
