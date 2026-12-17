"""An empty ear channel, a short hem and excess depth are independent observations."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from hair_nape import open_ears, survey, fit


class Profile:
    def __init__(self):
        self.mask=np.zeros((240,300),bool)
        self.mask[60:210,135:180]=True
        self.offset=0.

    def xy(self,p):
        return np.stack([-p[...,2]+self.offset,100.-p[...,1]],axis=-1),p[...,0]


class Nape(unittest.TestCase):
    def setUp(self):
        self.bounds=np.array([[[-83.,-55.,-110.],[-68.,5.,-76.]],
                              [[68.,-55.,-110.],[83.,5.,-76.]]])
        self.views=[None,Profile(),None,Profile()]
        y=np.broadcast_to(np.linspace(44.,-70.,65),(40,65)).copy()
        y[::2]=np.linspace(-48.,-64.,65)
        x=np.linspace(-29.,29.,len(y))[:,None]*np.ones_like(y)
        back=np.full_like(y,-145.)
        self.skin=np.stack([x,y,back],axis=-1)
        self.p=self.skin.copy()
        self.p[...,2]-=35.*np.clip(np.arange(y.shape[1])/12.,0.,1.)

    def test_require_a_visible_gap_and_hair_behind_it_on_both_sides(self):
        self.assertEqual(open_ears(self.bounds,self.views),[1.,1.])
        for i in [1,3]:
            view=self.views[i]
            view.mask[:,70:125]=True
            self.assertIsNone(open_ears(self.bounds,self.views))
            view.mask[:]=False
            self.assertIsNone(open_ears(self.bounds,self.views))
            self.views[i]=Profile()
        self.views[3].offset=260.
        self.assertIsNone(open_ears(self.bounds,self.views))

    def test_short_cut_uses_physical_scale_not_tessellation(self):
        baseline=survey(self.p,self.bounds,self.skin)
        self.assertTrue(0<baseline['amount']<1)
        for k in [.73,1.3]:
            q=survey(np.repeat(self.p*k,3,axis=1),self.bounds*k,
                     np.repeat(self.skin*k,3,axis=1))
            self.assertAlmostEqual(q['amount'],baseline['amount'])
            self.assertAlmostEqual(q['endsMm'],k*baseline['endsMm'])

    def test_leave_long_wide_and_already_tapered_hair_alone(self):
        p=self.p.copy()
        p[:,-1,1]=-125.
        self.assertIsNone(survey(p,self.bounds,self.skin))
        p=self.p.copy()
        p[:,:,0]*=4.
        self.assertIsNone(survey(p,self.bounds,self.skin))
        p=self.p.copy()
        p[p[:,:,1]<-45.,2]=-147.
        self.assertIsNone(survey(p,self.bounds,self.skin))
        self.assertIsNone(survey(p[:6],self.bounds,self.skin[:6]))

    def test_tip_follows_skull_with_stationary_roots_and_no_touch_on_a_tie(self):
        body=SimpleNamespace(ears=SimpleNamespace(bounds=self.bounds),center=np.array([0.,0.,-60.]),
                             axes=np.ones(3),surface=lambda d,margin:self.skin)
        p=self.p.copy()
        fit(body,p,self.views,{'gatheredRegions':[{}]})
        np.testing.assert_array_equal(p,self.p)
        stats={}
        fit(body,p,self.views,stats)
        self.assertGreater(stats['nape']['guides'],0)
        np.testing.assert_array_equal(p[:,0],self.p[:,0])
        self.assertTrue((p[:,-1,2]>self.p[:,-1,2]).all())
        self.assertTrue((p[:,-1,2]<self.skin[:,-1,2]).all())
        self.assertTrue(np.all(np.isfinite(p)))
