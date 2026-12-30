"""Focused mask and charge tests. No external connection."""
import sys,tempfile,unittest, socket, time
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from threading import Thread
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"mgpd_direct_tests"))
from calibration_campaign.settings import Settings,Limits,prepare,PIXELS
from calibration_campaign.scans import Scanner
from calibration_campaign.charge import charge_context,charge_columns,charge_view,input_e,equivalent_e
from calibration_campaign.campaign import _physical_reference_spec
from calibration_campaign.monitor_data import summary,LAYERS
from calibration_campaign.release import verify_release
from kpx_v063.production import ProductionOwner,controls,production_options,working_matrix
from pixel_matrix import PIXEL_CODEC
from mgpd_direct.protocol import SafetyError
from test_v75c import ProductionPeer,fixture


class V83Tests(unittest.TestCase):
    def test_mask_propagation(self):
        s=Settings.from_user()
        mask=((17,0),(31,31))
        s=replace(s,masked_pixels=mask)
        lim=Limits()
        prep=prepare(s,lim)
        self.assertEqual(set(prep["masked"]),set(mask))
        self.assertEqual(set(prep["hardware_bad_pixels"]),set(mask))
        scan=Scanner(None,None,prep,s,lim)
        self.assertEqual(len(scan.pixels),510)
        self.assertNotIn((17,0),scan.index)
        matrix=working_matrix(mask).matrix.words
        for c,r in mask:
            f=PIXEL_CODEC.unpack(matrix[r*32+c])
            self.assertEqual((f["PX_MASK"],f["PX_TST_EN"],f["PX_GAIN"]),(0,0,4))
        self.assertEqual(PIXEL_CODEC.extract(matrix[16],"PX_MASK"),1)
        self.assertTrue(all(matrix[r*32+c]==0 for r in range(32) for c in range(16)))
        a=_physical_reference_spec(("CMP_D",300),s,lim,prep,"emulator")
        clean=replace(s,masked_pixels=())
        b=_physical_reference_spec(("CMP_D",300),clean,lim,prepare(clean,lim),"emulator")
        self.assertNotEqual(a,b)
        with self.assertRaises(ValueError): replace(s,masked_pixels=PIXELS).validate()
        with self.assertRaises(ValueError): replace(s,masked_pixels=((15,0),)).validate()
        with self.assertRaises(ValueError): prepare(s,Limits(pixels=((17,0),)))

    def test_charge(self):
        m={"charge_context":charge_context(4)}
        self.assertAlmostEqual(float(input_e(20)),1248.3018149,places=5)
        self.assertAlmostEqual(float(input_e(80)),4993.2072596,places=5)
        self.assertAlmostEqual(float(equivalent_e(2.7,m)),100.)
        self.assertAlmostEqual(float(equivalent_e(2.437,{"charge_context":charge_context(8)})),100.)
        self.assertTrue(np.isnan(equivalent_e(1,{"limits":{"gain":19}})))
        d=pd.DataFrame(dict(width_mv=[2.7],center_mv=[540.],target_mv=[537.3]))
        out=charge_columns(d,m,"features/noise_results.csv")
        self.assertAlmostEqual(out.enc_est_e[0],100.)
        self.assertAlmostEqual(out.center_relative_target_est_e[0],100.)
        self.assertNotIn("enc_est_e",d)
        s=pd.DataFrame(dict(applied_mv=[40.],v50_mv=[550.],noise_center_mv=[540.],width_10_90_mv=[2.7]))
        q=charge_columns(s,m,"scurves/parameters.csv")
        self.assertAlmostEqual(q.v50_relative_noise_est_e[0],10000./27)
        self.assertAlmostEqual(q.scurve_sigma_est_e[0],100./2.5631031311)
        self.assertNotIn("v50_relative_noise_est_e",charge_columns(s.drop(columns="noise_center_mv"),m,"scurves/parameters.csv"))
        v={"meta":m,"target":540.,"layers":{"threshold":np.array([542.7,np.nan]),"width":np.array([2.7,np.nan])},
           "curve":{"samples":[(500,545.4,0,17)],"target":540.},"voltage":[545.4,None],
           "stats":{"mean":542.7,"median":542.7,"std":0.,"rms":542.7,"width":2.7}}
        c=charge_view(v,0)
        self.assertAlmostEqual(c["curve"]["samples"][0][1],100.)
        self.assertAlmostEqual(c["layers"]["threshold"][0],100.)
        self.assertEqual(v["curve"]["samples"][0][1],545.4)
        self.assertTrue(np.isnan(c["layers"]["width"][1]))

    def test_wire_mask(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            a,b=socket.socketpair(); c,d=socket.socketpair()
            peer=ProductionPeer(b,d,'')
            thread=Thread(target=peer.serve,daemon=True);thread.start()
            clock=SimpleNamespace(monotonic=time.monotonic,sleep=lambda _:None)
            mask=((17,0),)
            s=replace(Settings.from_user(),masked_pixels=mask,current_codes=(300,))
            owner=ProductionOwner(ipv4="10.3.69.106",logs=p/"logs",leases=p/"state",clock=clock,settings=s)
            ctl=fixture.FragmentedControl(a);ctl.family=socket.AF_INET
            try:
                with patch("socket.create_connection",side_effect=[ctl,c]),patch("mgpd_direct.sequence.time",clock):
                    owner.connect()
                    owner.apply(controls(s),production_options(s)[1])
                    self.assertEqual(peer.matrix[17]&0x500,0)
                    limits=Limits(pixels=((16,0),(17,0),(18,0)))
                    prep=prepare(s,limits)
                    active=((16,0),(18,0))
                    with owner.backend().open(prep,s,limits) as stand:
                        for signal,amp,trim in [(False,None,16),(True,0,20),(False,0,20),(False,None,31)]:
                            frame=stand.acquire(('CMP_D',300),prep['upper']['CMP_D'],(trim,trim),575,active,signal=signal,amplitude=amp,tile=active if amp is not None else ())
                            self.assertEqual(len(frame.count),2)
                            self.assertEqual(peer.matrix[17]&0x500,0)
                    self.assertEqual(peer.matrix[17]&0x500,0)
                    owner.close()
                    self.assertEqual(peer.matrix,working_matrix(mask).matrix.words)
            finally:
                if owner._thread and not owner.failed: owner.close()
                a.close();c.close();thread.join(3)
                self.assertFalse(thread.is_alive())
                self.assertFalse(peer.err)


if __name__=="__main__": unittest.main()
