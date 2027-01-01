import unittest,tempfile,zipfile
from dataclasses import replace
from pathlib import Path
import numpy as np
from calibration_campaign import csa
from calibration_campaign.settings import Settings,Limits
from calibration_campaign.storage import Store,write_json,read_json
from calibration_campaign.scurve_estimation import transition,edge_background,secondary_plateau
from calibration_campaign.csa_gain_calibration import select_codes
from calibration_campaign_tests.test_v05 import TestHeads,raw_shape
import EO_cfg

class V101(unittest.TestCase):
    def test_external_plateau_with_secondary(self):
        g=np.arange(1024);v=g*.9;center=500.
        y=np.clip((v-300)/8,0,1)*1120
        y+=np.clip((v-454)/6,0,1)*1500
        y+=30000*np.exp(-.5*((v-center)/2)**2)
        n=np.full(len(g),2);bad=np.zeros(len(g),bool)
        side=transition(g,v,y,n,bad,center,2.,-1,nominal_n=1000)
        self.assertEqual(side["reason"],"measured_bracket")
        self.assertAlmostEqual(side["v50_mv"],304.,delta=1)
        self.assertAlmostEqual(side["plateau"],1120.,delta=1)
        extra,ratio,_=secondary_plateau(v,y,n,center,2.,-1,side,1000)
        self.assertAlmostEqual(extra,2620.,delta=1)
        self.assertGreater(ratio,2.)
        bg=np.full(len(g),np.nan);self.assertEqual(edge_background(v,bg,side),"background_incomplete")
        idx=np.argmin(abs(v-side["v50_mv"]));bg[idx]=0
        self.assertIsNone(edge_background(v,bg,side))
        bg[idx]=200;self.assertEqual(edge_background(v,bg,side),"background_at_transition")
    def test_nonmonotonic_and_missing(self):
        codes=np.array([1,2,8,17,31])
        data={120.:np.array([[10,10,10],[9.9,10.1,10],[10.6,9.4,np.nan],[10,10,10],[9,9,9]]),
              80.:np.array([[10,10,10],[9.9,10.1,10],[10.6,9.4,np.nan],[11,11,11],[9,9,9]])}
        sel,states,target=select_codes(codes,data,8,(120.,))
        self.assertEqual(sel.tolist(),[17,17,-1]);self.assertEqual(states[2],"unresolved")
        sel,_,_=select_codes(codes,data,8,(80.,120.))
        self.assertEqual(sel.tolist(),[2,2,-1])
    def test_csa_simulated_campaign_archive_resume(self):
        class Head(TestHeads):
            def __init__(self,pixels,interrupt=False):
                super().__init__(pixels,shape=lambda g,j:raw_shape(g,575+j,65),
                    fault=lambda g,j,r,signal,c: (c if signal else round(4000*np.exp(-.5*((g-575-j)/2)**2)),1))
                self.interrupt=interrupt;self.conditions=[]
            def configure_csa(self,mode,gain,fields):
                self.conditions.append(gain)
                if self.interrupt and gain==17:raise RuntimeError("interrupted test")
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"campaigns"/"source";coords=[[16,0],[18,0]]
            doc=dict(mode="allinclusive",acquisition_status="complete",active_pixels=coords,
                     config=dict(comparators=["CMP_D"],current_codes=[300]),hardware_profile=dict(standard_fields={"DAC_CSA_RES_FB":300}))
            write_json(p/"metadata"/"campaign.json",doc)
            write_json(p/"joint"/"recommended_trim_300.json",dict(status="verified_selected_paths",current=300,
                       comparators=["CMP_D"],active_coordinates=coords,installed_codes={"CMP_D":[12,18]},
                       verified_center_mv={"CMP_D":[540,541]},target_mv=540))
            cfg=replace(Settings.from_user(),results_dir=t,csa_scan=True,csa_gain_codes=(8,17),
                  csa_dac_domains=tuple((k,(EO_cfg.DEFAULT_FIELD_VALUES[k],)) for k in csa.CSA_FIELDS),
                  single_comparator="CMP_D",comparators=("CMP_D",),current_codes=(300,),scurve_amplitudes_mv=(120,),
                  masked_pixels=(),generate_plots=False,enable_live_gui=False,export_analysis_archive=True)
            lim=Limits(pixels=tuple(map(tuple,coords)));dev=Head(lim.pixels,True)
            with self.assertRaisesRegex(RuntimeError,"interrupted test"):
                csa.execute_csa(cfg,dev,{300:p},"CSA_FAST",limits=lim)
            result=next((Path(t)/"csa_campaigns").iterdir());dev=Head(lim.pixels)
            csa.execute_csa(cfg,dev,{300:p},"CSA_FAST",resume_from=result,limits=lim)
            self.assertEqual(dev.conditions,[17])
            self.assertEqual(read_json(result/"metadata"/"campaign.json")["analysis_status"],"complete")
            with zipfile.ZipFile(result/"analysis_for_chat.zip") as z:
                self.assertIsNone(z.testzip())
                for f in ("raw/campaign.sqlite","analysis/gain_calibration_summary.csv","metadata/campaign.json","manifests/files.csv"):self.assertIn(f,z.namelist())
            with zipfile.ZipFile(result/"analysis_overview.zip") as z:self.assertNotIn("raw/campaign.sqlite",z.namelist())
            # Data are reprocessed with the saved calibration, no hardware.
            from calibration_campaign.csa_reanalysis import run
            dst=Path(t)/"recomputed";run(result,dst)
            self.assertFalse((dst/"raw/campaign.sqlite").exists())
            self.assertTrue((dst/"analysis_recomputed.zip").is_file())
            with Store(result/"raw/campaign.sqlite",read_only=True) as db:self.assertGreater(db.frame_count("csa/000000/q0/search"),0)

if __name__=="__main__":unittest.main()
