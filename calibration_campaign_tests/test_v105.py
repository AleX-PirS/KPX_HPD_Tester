"""Focused publication-validation tests. No physical commands are dispatched."""
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from calibration_campaign import paper_validation as pv
from calibration_campaign.settings import Settings,Limits,prepare
from calibration_campaign.scans import Profile,FEATURES
from calibration_campaign.storage import Store,read_json


class V105(unittest.TestCase):
    def test_exact_bit_fit_and_pwl_missing(self):
        y=np.stack([540+pv.X@np.array([0,1.3,1.7,-2.,3.,5.]),
                    535+pv.X@np.array([0,1.,2.,4.,8.,16.])])
        np.testing.assert_allclose(pv.predict_anchors(y,pv.ANCHORS),y,atol=1e-10)
        y[1,15]=np.nan
        self.assertTrue(np.isnan(pv.predict_anchors(y,pv.ANCHORS)[1]).all())
        self.assertTrue(np.isnan(pv.predict_anchors(y,pv.ANCHORS,True)[1]).all())
        self.assertTrue(np.isfinite(pv.predict_anchors(y,pv.SEVEN)[1]).all())
        self.assertEqual(pv.nearest(np.full((1,32),np.nan),540)[0],-1)

    def test_joint_exact_and_robust(self):
        # closest separate codes fail the common gap; a joint alternative works
        a=np.full((2,3,2,32),np.nan)
        a[:,0,0,0]=539.4;a[:,0,0,1]=540.8
        a[:,1,0,0]=540.5
        a[:,2,0,0]=540.7
        a[1,0,0,1]=540.9
        a[0,:,1,0]=540.;a[1,0,1,0]=543.
        n,ok=pv.joint_codes(a,540.,2.,1.)
        self.assertTrue(ok[0]);self.assertEqual(n[0,0],1)
        self.assertFalse(ok[1])
        self.assertTrue(pv.joint_codes(a[:1],540.)[1][1])

    def test_bipolar_constraint(self):
        y=np.tile(np.linspace(535,545,32),(3,1))
        center=np.full(3,540.)
        edges=np.array([[520.,523.,np.nan],[560.,563.,np.nan]])
        n,k,h,d=pv.bipolar_codes(y,540.,center,edges)
        self.assertEqual(n[-1],-1);self.assertEqual(k[-1],-1)
        self.assertTrue(np.all(abs(pv.picked(y,k)[:2]-540)<=2))
        self.assertNotEqual(n[0],k[0])

    def test_independent_code_scale(self):
        x=np.arange(1024);raw=400.+.25*x+.4*np.sin(x)
        smooth=400.+.25*x
        codes=np.arange(540,583)
        counts=1000*np.exp(-.5*((codes-561.2)/2.5)**2)
        p=Profile(codes,smooth[codes],counts[:,None,None],np.zeros((len(codes),1,1),bool))
        a=pv.center_scales(p,smooth,raw)
        self.assertAlmostEqual(a["center_code"][0],561.2,delta=.1)
        self.assertAlmostEqual(a["code_fit_smooth"][0],a["smooth_fit"][0],delta=.03)
        self.assertNotAlmostEqual(a["code_fit_raw"][0],a["code_fit_smooth"][0],delta=.01)

    def test_source_requires_complete(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/"metadata").mkdir()
            (p/"metadata"/"campaign.json").write_text('{"mode":"allinclusive","acquisition_status":"interrupted"}')
            with self.assertRaises(ValueError):pv.source_metadata(p,300)

    def test_orchestration_and_export_with_stub_acquisition(self):
        # Deliberately stub the physical scanner, keeping real models,
        # planner, stage orchestration, SQLite, exports and archive.
        cfg=replace(Settings.from_user(),comparators=pv.COMPS,current_codes=(300,),nominal_bias_lsb=300,
                    scurve_amplitudes_mv=pv.AMPS,enable_pipeline=False,masked_pixels=(),
                    scurve_fifo_reuse=True,scurve_repeat_order="paired",min_free_mib=0)
        coords=((16,0),(20,0),(24,0),(28,0));limits=replace(Limits(),pixels=coords)
        prep=prepare(cfg,limits)
        table=540.+(np.arange(32)[None,:]-16.)*.6+np.arange(4)[:,None]*.2
        data={}
        for c in pv.COMPS:
            fields={k:table.copy() for k in pv.SCALES}
            fields.update(status=np.ones_like(table),map_maj_abstain=np.full(4,16),map_count2_balance=np.full(4,15))
            for amp in pv.AMPS:fields[f"edge_{int(amp)}"]=np.stack([table[:,16]-amp,table[:,16]+amp])
            data[c]=(dict(nominal=540.,coordinate=dict(origin_mv=540.,sign=1.),reference_physical_frames=77),fields)
        class FakeNoise:
            calls=[]
            interrupted=False
            def __init__(self,scanner):self.sc=scanner
            def acquire(self,name,mode,trim,*,pixels=None,center=None,**kw):
                self.calls.append(name)
                if name=="anchors/B300/04" and not type(self).interrupted:
                    type(self).interrupted=True
                    raise TimeoutError("synthetic interruption")
                comps=tuple(pixels if pixels is not None else coords)
                j=np.array([coords.index(p) for p in comps])
                y=table[j,np.asarray(trim)[j]]
                lut=self.sc.prepared["voltage"][mode[0]]
                codes=np.arange(400,751)
                counts=np.maximum(2.,1000*np.exp(-.5*((lut[codes,None]-y[None,:])/1.5)**2))
                a={k:np.ones(len(j)) for k in FEATURES};a["center"]=y;a["status"][:]=1;a["width"][:]=1.5;a["amplitude"][:]=1000
                return Profile(codes,lut[codes],counts[:,None,:],np.zeros((len(codes),1,len(j)),bool),learned=a)
        class FakeSignal:
            def __init__(self,sc):self.sc=sc
            def acquire(self,name,mode,trim,pixels,amplitude,center,nominal,**kw):
                v=np.stack([center-pv.AMPS[amplitude],center+pv.AMPS[amplitude]])
                return None,dict(v50_mv=v,levels_reliable=np.isfinite(v))
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"campaign";path.mkdir()
            backend=SimpleNamespace(kind="synthetic",hardware_profile={})
            with patch.object(pv,"reference_data",return_value=data),patch.object(pv,"pipeline",side_effect=lambda cm,*a:cm),\
                 patch.object(pv,"AdaptiveNoiseScanner",FakeNoise),patch("calibration_campaign.adaptive_noise.AdaptiveNoiseScanner",FakeNoise),\
                 patch.object(pv,"ScurveScanner",FakeSignal):
                with self.assertRaises(TimeoutError):
                    pv._run(cfg,backend,Path(t),539.7,limits,prep,dict(id="test"),coords,np.arange(4),{},"sig",path,None,False)
                self.assertEqual(read_json(path/"metadata"/"campaign.json")["acquisition_status"],"interrupted")
                out=pv._run(cfg,backend,Path(t),539.7,limits,prep,dict(id="test"),coords,np.arange(4),{},"sig",path,None,True)
                self.assertEqual(FakeNoise.calls.count("anchors/B300/00"),1)
            self.assertEqual(out,path)
            doc=read_json(path/"metadata"/"campaign.json")
            self.assertEqual(doc["analysis_status"],"complete")
            self.assertTrue((path/"analysis_for_chat.zip").is_file())
            with Store(path/"raw"/"campaign.sqlite",read_only=True) as db:
                self.assertEqual(len(db.names("trajectory/")),6)
                for name in db.names("trajectory/"):
                    _,a=db.get(name);self.assertEqual(a["paid"].shape,(4,4))
                self.assertTrue(db.has_item("pte/fifo_0"))
                self.assertTrue(db.has_item("pte/fifo_1"))
                self.assertEqual(db.db.execute("PRAGMA quick_check").fetchone()[0],"ok")
            self.assertEqual(len(list((path/"figures").glob("*.png"))),4)

if __name__=="__main__":
    unittest.main()
