"""Focused V8.2 regression tests; never connect to the external stand."""
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from calibration_campaign.monitor_data import campaign_scope, monitor_mode, Reader
from calibration_campaign.settings import Settings, CURRENTS
from calibration_campaign.storage import write_json
from calibration_campaign.strategies import Models, current_model_context
from calibration_campaign.frozen.core import empty
from mgpd_direct.sequence_plan import BIAS, kipix_target
from mgpd_direct.registers import KIPIX_DACS,dac_fields


def meta(comps,codes):
    return {"mode":"allinclusive","config":{"version8":True,
            "comparators":list(comps),"current_codes":list(codes)}}


class V82Tests(unittest.TestCase):
    def test_exact_scope_single_current_and_multi_current(self):
        for comps,codes in [(("CMP_B","CMP_C","CMP_D"),(300,)),
                            (("CMP_C",),(550,150,275,250,450)),
                            (("CMP_B","CMP_D"),(100,250,600))]:
            d=meta(comps,codes)
            self.assertEqual(campaign_scope(d),(comps,codes))
            self.assertEqual(monitor_mode(d,{}),(comps[0],codes[0]))
            self.assertEqual(monitor_mode(d,{"comparator":comps[-1],"bias_code":codes[-1]}),(comps[-1],codes[-1]))
            self.assertEqual(monitor_mode(d,{"comparator":"CMP_A","bias_code":400}),(comps[0],codes[0]))
            self.assertEqual(monitor_mode(d,{},(comps[-1],codes[-1])),(comps[-1],codes[-1]))
        self.assertEqual(campaign_scope({}),((),()))
        self.assertEqual(campaign_scope({"mode":"full_single","config":{"single_comparator":"CMP_C"}}),(("CMP_C",),CURRENTS))

    def test_reader_uses_saved_v81_scope_even_before_progress(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            d=meta(("CMP_C","CMP_D"),(350,))
            d["software_version"]="v8.1"
            write_json(p/"metadata"/"campaign.json",d)
            self.assertEqual(Reader().read(p,p,status_only=True)["mode"],("CMP_C",350))
            self.assertEqual(Reader().read(p,p,wanted_mode=("CMP_D",350),status_only=True)["mode"],("CMP_D",350))

    def test_range_and_reject_duplicates(self):
        s=Settings.from_user()
        replace(s,current_codes=(100,150,250,351,450,550,600)).validate()
        self.assertEqual(replace(s,current_codes=(150,350)).target_bias,150)
        self.assertEqual(replace(s,current_codes=(150,300,550)).target_bias,300)
        for bad in ((),(99,),(601,),(150,150),(150.5,),(True,)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(s,current_codes=bad).validate()

    def test_dac_preserves_trim_and_neighbors(self):
        off=KIPIX_DACS[BIAS]-0x8000
        baseline=bytearray([0xA7]*60)
        baseline[off+1]=0xA3
        for current in (100,150,250,351,550,600):
            result=kipix_target(baseline,{BIAS:current},allow_intermediate=True)
            self.assertEqual(dac_fields(*result[off:off+2]),(current,3))
            self.assertEqual(result[:off],baseline[:off])
            self.assertEqual(result[off+2:],baseline[off+2:])
            self.assertEqual(result[off+1]&0xcf,baseline[off+1]&0xcf)
        for current in (99,601):
            with self.assertRaises(ValueError):
                kipix_target(baseline,{BIAS:current},allow_intermediate=True)
        with self.assertRaises(ValueError):
            kipix_target(baseline,{BIAS:350})

    def test_intermediate_models_are_local_and_finite(self):
        source=Models()
        original=source.source.prior.mean.copy()
        local,i,context=source.for_current(250)
        self.assertEqual(context,current_model_context(250))
        self.assertEqual((context["lower"],context["upper"],context["upper_weight"]),(200,300,.5))
        self.assertTrue(np.allclose(local.source.prior.mean[i],(original[1]+original[2])/2))
        self.assertTrue(np.array_equal(source.source.prior.mean,original))
        self.assertIs(source.for_current(300)[0],source)
        state=empty(2,np.full(2,i),np.full(2,5.))
        for method in ("stat_distance","binary","full","mlp","physics","direct","pair"):
            prior=local.posterior(state,method)
            prior.update(np.arange(2),np.full(2,16),np.array([3.,4.]),np.zeros(2,int),np.ones(2))
            state.y[:,16]=[3.,4.]
            state.paid[:,16]=True
            scores,_=local.priority(method,state,prior,2.,1)
            self.assertEqual(scores.shape,(2,32))
            self.assertTrue(np.isfinite(scores).any(),method)


if __name__=="__main__":
    unittest.main()
