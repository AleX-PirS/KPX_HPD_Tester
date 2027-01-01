"""V10 offline wire and source/metric/plan regression."""
import sys,tempfile,unittest,socket,time
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from threading import Thread
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"mgpd_direct_tests"))
from calibration_campaign import csa
from calibration_campaign.settings import Settings,Limits,prepare
from calibration_campaign.storage import write_json
import EO_cfg
from kpx_v063.production import ProductionOwner,controls,production_options,working_matrix,standard_kipix
from pixel_matrix import PIXEL_CODEC
from mgpd_direct.protocol import SafetyError
from test_v75c import ProductionPeer,fixture

def config(**extra):
    domains=tuple((k,(150,300) if k=="DAC_CSA_RES_FB" else (EO_cfg.DEFAULT_FIELD_VALUES[k],)) for k in csa.CSA_FIELDS)
    kw=dict(csa_scan=True,csa_gain_codes=(1,10,31),csa_dac_domains=domains,
            single_comparator="CMP_D",comparators=("CMP_D",),current_codes=(300,),scurve_amplitudes_mv=(120,),
            masked_pixels=((17,0),),generate_plots=False)
    kw.update(extra)
    return replace(Settings.from_user(),**kw)

class V10(unittest.TestCase):
    def test_plan_and_metrics(self):
        s=config();s.validate()
        self.assertEqual(csa.plan_size(s),6)
        self.assertEqual([x[1] for x in csa.build_plan(s)],[1,10,31,1,10,31])
        with self.assertRaises(ValueError):replace(s,csa_gain_codes=(0,)).validate()
        with self.assertRaises(ValueError):replace(s,csa_dac_domains=(("DAC_CSA_RES_FB",(9999,)),)).validate()
        data=dict(v50_mv=np.array([[400.,400.],[600.,600.]]),levels_reliable=np.array([[1,0],[1,1]]),profile_complete=np.array([True,False]))
        noise=dict(center=np.array([500.,500.]),width=np.array([2.,2.]))
        out=csa.derive_metrics(data,noise,120)
        self.assertAlmostEqual(out["gain_secant_mv_per_ke"][0],100/(120*csa.ELECTRONS_PER_MV/1000))
        self.assertTrue(np.isnan(out["gain_secant_mv_per_ke"][1]))
        self.assertTrue(np.isnan(out["enc_estimate_e"][1]))

    def test_source_scope(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"campaigns"/"source";coords=[[16,0],[17,0]]
            doc=dict(mode="allinclusive",acquisition_status="complete",active_pixels=coords,
                     config=dict(comparators=["CMP_D"],current_codes=[300]),hardware_profile=dict(standard_fields={"DAC_CSA_RES_FB":300}))
            write_json(p/"metadata"/"campaign.json",doc)
            write_json(p/"joint"/"recommended_trim_300.json",dict(status="verified_selected_paths",current=300,
                       comparators=["CMP_D"],active_coordinates=coords,installed_codes={"CMP_D":[12,18]},
                       verified_center_mv={"CMP_D":[540,541]},target_mv=540))
            self.assertEqual(len(csa.source_candidates(Path(t),"CMP_D",(300,))),1)
            self.assertFalse(csa.source_candidates(Path(t),"CMP_B",(300,)))
            self.assertFalse(csa.source_candidates(Path(t),"CMP_D",(400,)))
            self.assertEqual(csa.load_reference(p,"CMP_D",300)["source_res_fb"],300)
            doc["acquisition_status"]="interrupted";write_json(p/"metadata"/"campaign.json",doc)
            self.assertFalse(csa.source_candidates(Path(t),"CMP_D",(300,)))

    def test_csa_execution_and_resume(self):
        from calibration_campaign_tests.test_v05 import TestHeads,raw_shape
        from calibration_campaign.storage import Store
        from calibration_campaign.backend import VALID
        class Head(TestHeads):
            def __init__(self,pixels,interrupt=False):
                super().__init__(pixels,shape=lambda g,j:raw_shape(g,575+j,65),
                       fault=lambda g,j,r,signal,c: (c if signal else round(4000*np.exp(-.5*((g-575-j)/2)**2)),VALID))
                self.conditions=[]
                self.interrupt=interrupt
            def configure_csa(self,mode,gain,fields):
                self.conditions.append(gain)
                if self.interrupt and gain==31:
                    raise RuntimeError("interrupted test")
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"campaigns"/"source";coords=[[16,0],[18,0]]
            doc=dict(mode="allinclusive",acquisition_status="complete",active_pixels=coords,
                     config=dict(comparators=["CMP_D"],current_codes=[300]),hardware_profile=dict(standard_fields={"DAC_CSA_RES_FB":300}))
            write_json(p/"metadata"/"campaign.json",doc)
            write_json(p/"joint"/"recommended_trim_300.json",dict(status="verified_selected_paths",current=300,
                       comparators=["CMP_D"],active_coordinates=coords,installed_codes={"CMP_D":[12,18]},
                       verified_center_mv={"CMP_D":[540,541]},target_mv=540))
            cfg=config(results_dir=t,csa_gain_codes=(1,31),csa_dac_domains=tuple((k,(EO_cfg.DEFAULT_FIELD_VALUES[k],)) for k in csa.CSA_FIELDS),enable_pipeline=True)
            lim=Limits(pixels=tuple(map(tuple,coords)))
            dev=Head(lim.pixels,interrupt=True)
            with self.assertRaisesRegex(RuntimeError,"interrupted test"):
                csa.execute_csa(cfg,dev,{300:p},"CSA_FAST",limits=lim)
            output=next((Path(t)/"csa_campaigns").iterdir())
            dev=Head(lim.pixels)
            csa.execute_csa(cfg,dev,{300:p},"CSA_FAST",resume_from=output,limits=lim)
            self.assertEqual(dev.conditions,[31])
            self.assertEqual(csa.read_json(output/"metadata"/"campaign.json")["acquisition_status"],"complete")
            self.assertTrue((output/"analysis"/"pixel_parameters.csv").is_file())
            with Store(output/"raw"/"campaign.sqlite",read_only=True) as db:
                self.assertEqual(len(db.names("csa/000000/result/q")),1)

    def test_wire_csa(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);a,b=socket.socketpair();c,d=socket.socketpair()
            peer=ProductionPeer(b,d,'')
            thread=Thread(target=peer.serve,daemon=True);thread.start()
            clock=SimpleNamespace(monotonic=time.monotonic,sleep=lambda _:None)
            s=config();owner=ProductionOwner(ipv4="10.3.69.106",logs=p/"logs",leases=p/"state",clock=clock,settings=s)
            ctl=fixture.FragmentedControl(a);ctl.family=socket.AF_INET
            try:
                with patch("socket.create_connection",side_effect=[ctl,c]),patch("mgpd_direct.sequence.time",clock):
                    owner.connect();owner.apply(controls(s),production_options(s)[1])
                    limits=Limits(pixels=((16,0),(17,0),(18,0)))
                    prep=prepare(s,limits);active=((16,0),(18,0))
                    with owner.backend().open(prep,s,limits) as stand:
                        for current,gain,fields in csa.build_plan(s):
                            mode=("CMP_D",current)
                            stand.configure_csa(mode,gain,fields)
                            for signal,amp in [(False,None),(True,0)]:
                                f=stand.acquire(mode,prep["upper"]["CMP_D"],(19,20),575,active,
                                                signal=signal,amplitude=amp,tile=active if signal else (),
                                                joint_trims={"CMP_D":(19,20)})
                                self.assertEqual(len(f.count),2)
                                self.assertEqual(PIXEL_CODEC.extract(peer.matrix[16],"PX_GAIN"),gain)
                                self.assertEqual(PIXEL_CODEC.extract(peer.matrix[18],"PX_CMPD_TR"),20)
                                self.assertEqual(peer.matrix[17]&0x500,0)
                                reg={0x8000+i:x for i,x in enumerate(peer.kipix)}
                                target=reg.copy()
                                for k,v in fields.items():EO_cfg._pack_field(target,k,v)
                                self.assertEqual(reg,target)
                    owner.close()
                    self.assertEqual(peer.matrix,working_matrix(s.masked_pixels).matrix.words)
                    self.assertEqual(bytes(peer.kipix),standard_kipix(peer.original_kipix))
            finally:
                if owner._thread and not owner.failed:owner.close()
                a.close();c.close();thread.join(3)
                self.assertFalse(thread.is_alive());self.assertFalse(peer.err)

if __name__=="__main__":unittest.main()
