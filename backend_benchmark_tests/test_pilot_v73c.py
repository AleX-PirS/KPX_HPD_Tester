"""Network-free regression of sparse noise, paired signal and paid-pilot resume."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from backend_benchmark.plan import (CASES, analyze_pilot, find_anchors, maps, pilot_grid,
                                    preflight, refine_pilot_grid, build, budget)
from backend_benchmark.acquire import point_document, read_pilot_samples, run_pilot
from calibration_campaign.backend import Frame, VALID
from calibration_campaign.storage import Store, read_json


class PilotTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.common=preflight()[3]
        cls.grid=pilot_grid(cls.common)

    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup);self.path=Path(tmp.name)
        self.addCleanup(patch.stopall)
        patch('socket.create_connection',side_effect=AssertionError('network forbidden')).start()

    def values(self,p):
        n=len(self.common['pixels']);g=p['code'];a=np.zeros(n,dtype=float)
        if p['arm'] not in ('signal','background'):
            center=495+(p['bias']-300)//100+(int(p['map'])-16)
            if abs(g-center)<=20:a[:200]=1000-abs(g-center)*20
            # Majority remains zero; a few saturated or missing samples are NaN.
            if abs(g-center)<=8:a[200:206]=np.nan
        else:
            if abs(g-495)<=10:a[:200]=3000
            if p['signal'] and 450<=g<=550:
                a[:400]+=1000
        return a

    def samples(self):
        result={}
        for p in self.grid:result.setdefault(p['arm'],{})[p['code']]=self.values(p)
        return result

    def test_sparse_noise_and_paired_signal(self):
        s=self.samples();self.assertTrue(all(np.nanmedian(v)==0 for v in s['300/16'].values()))
        a,d=analyze_pilot(s,self.common)
        self.assertIn(a['noise']['300/16'],(479,495,511))
        self.assertTrue(440<=a['signal_left']<=465 and 535<=a['signal_right']<=565)
        self.assertNotEqual(a['plateau'],495)
        self.assertEqual(d['signal']['maximum_delta'],2000)
        self.assertTrue(d['signal']['anchor_is_planning_not_fitted_plateau'])
        self.assertEqual(a['zero'],751)

    def test_no_signal_and_no_noise_are_not_success(self):
        s=self.samples();s['signal']={g:v.copy() for g,v in s['background'].items()}
        with self.assertRaisesRegex(ValueError,'сигнальный отклик'):find_anchors(s,self.common)
        s=self.samples();s['300/16']={g:np.zeros_like(v) for g,v in s['300/16'].items()}
        with self.assertRaisesRegex(ValueError,'шумовая область'):find_anchors(s,self.common)

    def test_refine_is_deterministic_paired_and_no_duplicates(self):
        s=self.samples();r=refine_pilot_grid(self.common,self.grid,s)
        self.assertEqual(r,refine_pilot_grid(self.common,self.grid,s))
        self.assertLessEqual(len(r),32)
        self.assertEqual(len({p['id'] for p in r}),len(r))
        self.assertTrue(all(p['code'] not in s[p['arm']] for p in r))
        self.assertEqual({p['code'] for p in r if p['arm']=='signal'},
                         {p['code'] for p in r if p['arm']=='background'})

    def save(self,path,points):
        with Store(path/'raw/campaign.sqlite') as db:
            for p in points:
                db.scan(p['id'],point_document(p,self.common,maps(self.common['pixels']),'LEGACY'))
                if (p['code'],0) in db.present(p['id']):continue
                a=self.values(p);flags=np.where(np.isfinite(a),VALID,0).astype('u1')
                values=np.nan_to_num(a).astype('u2')
                db.take(p['id'],p['code'],0,len(a),lambda:Frame(values,np.zeros_like(values),flags,
                         {'technical':[]}),'LEGACY')

    def test_migrate_paid_pilot_and_resume_without_remeasure(self):
        self.save(self.path,self.grid)
        stock={'matrix_sha256':'test'};calls=[];outer=self
        class Provider:
            stop=Event()
            @contextmanager
            def open(self,*args):yield None,{'backend':'LEGACY'}
        provider=Provider();provider.stock=stock
        def fake_measure(path,points,*args,**kwargs):
            calls.append([p['id'] for p in points]);outer.save(path,points)
        with patch('backend_benchmark.acquire.measure',side_effect=fake_measure):
            with self.assertRaisesRegex(ValueError,'исходные настройки'):
                run_pilot(self.path,provider=provider,resume=True)
            run_pilot(self.path,provider=provider,resume=True,allow_legacy_migration=True)
            self.assertEqual(len(calls),1);self.assertTrue(all(p.startswith('R') for p in calls[0]))
            self.assertEqual(read_json(self.path/'pilot_analysis.json')['reused_coarse'],455)
            run_pilot(self.path,provider=provider,resume=True)
            self.assertEqual(len(calls),1)

    def test_saved_point_mismatch_is_rejected(self):
        self.save(self.path,self.grid[:1])
        wrong=dict(self.grid[0],bias=600)
        with self.assertRaisesRegex(ValueError,'не соответствует'):
            read_pilot_samples(self.path,[wrong],self.common,allow_missing=True)

    def test_main_plan_has_paired_dense_background_and_repeats(self):
        a=find_anchors(self.samples(),self.common)
        p=build('QUICK',self.common,a,comparison=('DIRECT_COMPAT','DIRECT_FAST'))
        self.assertGreater(budget(p)['frames'],0)
        for arm in p['rounds']:
            signal={x['code'] for x in arm if x['test']=='T05' and x['signal']}
            bg={x['code'] for x in arm if x['test']=='T05' and not x['signal']}
            repeat={x['code'] for x in arm if x['test']=='T05' and x['repeat']==1}
            for key in ('signal_left','signal_right'):
                self.assertIn(a[key],signal & bg & repeat)
