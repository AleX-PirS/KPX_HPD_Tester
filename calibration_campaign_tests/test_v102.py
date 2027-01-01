"""V10.2 regression without a physical stand."""
import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from calibration_campaign.backend import Frame, VALID
from calibration_campaign.storage import Store
from calibration_campaign.observations import FrameLedger, SignalFIFOReuse, Origin, read_slots
from calibration_campaign.adaptive_noise import AdaptiveNoiseScanner
from calibration_campaign.scans import Scanner, load_profile, noise_features
from calibration_campaign_tests.test_v04 import build, Fixture, MODE
from calibration_campaign_tests.test_v05 import setup, scan, TestHeads

class DirectLike:
    kind="baget_test"
    def __init__(self,coords):
        self.coords=coords
        self.generation="one"
        self.calls=[]
    def reuse_generation(self): return self.generation
    def acquire(self,mode,upper,trim,code,pixels,**kw):
        self.calls.append((code,tuple(pixels)))
        coords=self.coords
        values=np.arange(100,100+len(coords),dtype=np.uint16)
        ix=[coords.index(p) for p in pixels]
        flags=np.full(len(coords),VALID,dtype="u1")
        buffers=tuple(bytes([i])*2048 for i in range(3))
        details=dict(connection_generation=self.generation,attempt_id=str(len(self.calls)),
            configuration_sha256="matrix",kipix_sha256="kipix",stimulus=True,
            counter="low",exposure_command_us=10000,nominal_injections=1000,
            buffer_sha256=[hashlib.sha256(b).hexdigest() for b in buffers],
            upo_acquisition_attempt_count=1,get_pixel_requests=0)
        return Frame(values[ix],values[ix],flags[ix],details,dict(buffers=buffers,
            eligible=coords,samples=(values,values,flags)))

class V102(unittest.TestCase):
    def test_direct_adapter_retains_full_wire_buffers_and_mask(self):
        from mgpd_direct.v05_adapter import DirectAdapter
        from mgpd_direct.engine import PhysicalFrame,SessionState
        from mgpd_direct.matrix import pack_counter
        from mgpd_direct.kpx import DirectStand
        coords=((16,0),(17,0),(18,0))
        words=np.arange(1024,dtype=np.uint16)
        buffers=tuple(pack_counter(tuple(map(int,words+i))) for i in range(3))
        meta=dict(buffer_sha256=[hashlib.sha256(b).hexdigest() for b in buffers],
                  connection_generation="generation",configuration_sha256="matrix",kipix_sha256="analog",stimulus=True)
        full=PhysicalFrame.from_buffers(buffers,meta)
        adapter=object.__new__(DirectAdapter)
        adapter.settings=SimpleNamespace(scurve_fifo_reuse=True)
        adapter.pixels=coords
        adapter.tile=coords
        adapter.ops={}
        adapter.native=SimpleNamespace(active_pixels=lambda p:tuple(x for x in p if x!=(17,0)),
              validate_pixels=lambda p:None,_decode_counter=lambda w:(w,True,False))
        adapter.pwm=SimpleNamespace(nominal_injections=lambda *a,**k:(1000,None))
        adapter.engine=SimpleNamespace(acquire=lambda **kw:full)
        req=SimpleNamespace(test_pulses=True,n_injections=1000,shutter_duration_s=.01)
        spec=SimpleNamespace(inferred_counter_key="low")
        frame=adapter._read_selected(((16,0),),req,spec)
        self.assertEqual(frame.count.tolist(),[16])
        self.assertEqual(frame.physical["eligible"],((16,0),(18,0)))
        self.assertEqual(frame.physical["samples"][0].tolist(),[16,18])
        self.assertEqual(frame.physical["buffers"],buffers)
        engine=SimpleNamespace(state=SessionState.CONFIGURED,generation="generation")
        owner=SimpleNamespace(stop=None,_call=lambda f:f(engine))
        stand=DirectStand(SimpleNamespace(owner=owner),adapter)
        self.assertEqual(stand.reuse_generation(),"generation")
        engine.state=SessionState.FAULT
        self.assertIsNone(stand.reuse_generation())

    def test_fifo_reuse_disjoint_masks_repeat_generation_and_sqlite(self):
        with tempfile.TemporaryDirectory() as t:
            s,l,p=build(t)
            coords=l.pixels;dev=DirectLike(coords)
            with Store(Path(t)/"data.sqlite",chain_commit=True) as db:
                sc=Scanner(dev,db,p,s,l)
                broker=SignalFIFOReuse(db,dev)
                def ledger(name):
                    return FrameLedger(sc,name,MODE,(16,)*4,(500,),coords,role="signal_fine",
                        amplitude=0,signal=True,tile=coords,reuse=broker)
                a,b,c,d,e=map(ledger,("sig","ext","overlap","repeat","generation"))
                a.read(500,0,[0,1],reason="first")
                frame=b.read(500,0,[2,3],reason="extension")
                self.assertEqual(frame.count.tolist(),[102,103])
                self.assertEqual(read_slots(frame.details,4).tolist(),[2,3])
                self.assertEqual(len(dev.calls),1)
                self.assertEqual(db.reused_saved,1)
                self.assertEqual(db.exposures_known,1)
                self.assertEqual(db.alias_source(("ext",500,0)),("sig",500,0))
                buffers,mask,metadata=db.physical_fifo(("sig",500,0))
                self.assertEqual(len(b"".join(buffers)),6144)
                self.assertEqual(sum(b.bit_count() for b in bytes.fromhex(mask)),4)
                c.read(500,0,[1],reason="overlap")
                d.read(500,1,[2],reason="repeat")
                dev.generation="two"
                e.read(500,0,[3],reason="generation change")
                db.flush()
                self.assertEqual(len(dev.calls),4)
                self.assertEqual(db.physical_count(),4)
                self.assertEqual(db.db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0],4)
                self.assertEqual(db.db.execute("SELECT COUNT(*) FROM physical_fifo").fetchone()[0],4)
                self.assertEqual(db.db.execute("PRAGMA integrity_check").fetchone()[0],"ok")
                query=db.db.execute("EXPLAIN QUERY PLAN SELECT global_code,repeat,COUNT(*) FROM attempts WHERE scan=? AND status='partial' GROUP BY global_code,repeat",("sig",)).fetchall()
                self.assertIn("partial_attempts_by_scan",str(query))
            with Store(Path(t)/"data.sqlite",read_only=True) as db:
                self.assertEqual(db.frame("ext",500,0).count.tolist(),[102,103])
                self.assertEqual(db.physical_count(),4)

    def test_noise_coarse_reconstruct_and_fallback(self):
        with tempfile.TemporaryDirectory() as t:
            s,l,p=build(t)
            codes=tuple(range(400,650))
            def run(name,policy,centers):
                dev=Fixture(p,l,centers=centers)
                with Store(Path(t)/(name+".sqlite")) as db:
                    sc=Scanner(dev,db,p,replace(s,noise_start_policy=policy),l)
                    a=AdaptiveNoiseScanner(sc).acquire("full/16",MODE,np.full(4,16),codes=codes)
                    md=db.get("noise_state/full/16")[0]["coverage"]
                    b=load_profile(db,"full/16",dict(db.scan_docs())["full/16"],p["voltage"][MODE[0]])
                    np.testing.assert_array_equal(a.origin,b.origin)
                    return a,md,len(dev.calls)
            ref,_,n=run("dense","full",[480,490,500,510])
            coarse,md,m=run("coarse","coarse",[480,490,500,510])
            self.assertLess(m,n)
            self.assertTrue(md["unmeasured_prefix_codes"])
            self.assertFalse(md["coarse_fallback"])
            np.testing.assert_allclose(noise_features(ref)["center"],noise_features(coarse)["center"],equal_nan=True)
            prefix=np.isin(coarse.codes,md["unmeasured_prefix_codes"])
            self.assertTrue((coarse.origin[prefix]==Origin.NOT_MEASURED).all())
            _,md,_=run("fallback","coarse",[480,490,500,1100])
            self.assertTrue(md["coarse_fallback"])
            self.assertEqual(md["unmeasured_prefix_codes"],[])

    def test_eta_only_from_observed_stage_types(self):
        from calibration_campaign.v8_joint import estimate_remaining
        doc=dict(progress_stages={"by_kind":{"reference":3,"scurves":2}},stages={
            "reference/0":{"status":"complete","elapsed_s":100},
            "scurves/0":{"status":"complete","elapsed_s":200}})
        self.assertEqual(estimate_remaining(doc),400.)
        self.assertEqual(estimate_remaining(doc,active_kind="reference",active_elapsed_s=60,current_scan_eta_s=50),350.)
        del doc["stages"]["scurves/0"]
        self.assertIsNone(estimate_remaining(doc))
    def test_adjacent_pair_and_unchanged_deterministic_estimator(self):
        results=[]
        with tempfile.TemporaryDirectory() as t:
            for order in ("passes","paired"):
                s,l,p=setup(scurve_quality_repeats=False,scurve_repeat_order=order)
                with Store(Path(t)/(order+".sqlite")) as db:
                    _,v=scan(db,s,l,p,TestHeads(l.pixels))
                    rows=db.db.execute("SELECT global_code,repeat FROM attempts WHERE scan='s/sig' AND repeat<2 ORDER BY id").fetchall()
                    for i in range(0,len(rows),2):
                        self.assertEqual(rows[i][0],rows[i+1][0])
                        self.assertEqual((rows[i][1],rows[i+1][1]),(0,1))
                    results.append(v)
            np.testing.assert_allclose(results[0]["v50_mv"],results[1]["v50_mv"],equal_nan=True)

if __name__=="__main__": unittest.main()
