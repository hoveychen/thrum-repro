"""Hairline roots, the arch over the ear, fibre shading and the edge followers."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'pipeline')]
from base import unit


class Sphere:
    """A scalp of radius 80 mm around the origin with a fixed ear on each side."""
    center=np.zeros(3)
    axes=np.ones(3)
    ipd=64.

    def surface(self,direction,envelope=False):
        return self.center+unit(direction)*80.

    def normal(self,p):
        return unit(p-self.center)

    class ears:
        @staticmethod
        def at(x):
            x=np.asarray(x,float)
            return (np.full(x.shape,-60.),np.full(x.shape,-105.),np.full(x.shape,6.),np.full(x.shape,95.))


def radial(p):
    return np.linalg.norm(p,axis=-1)-80.


class HairlineTest(unittest.TestCase):
    def guide(self,lift=9.):
        # Run over the crown 9 mm above the skin, rising from the root.
        a=np.linspace(0.,1.2,65)
        out=np.stack((np.zeros_like(a),np.cos(a),-np.sin(a)),1)
        height=lift*np.minimum(1.,a/.02)
        return out*(80.+height)[:,None]

    def test_edge_root_section_returns_to_the_skin(self):
        from hair_streams import hug_hairline
        p=np.stack((self.guide(),self.guide()))
        before=p.copy()
        hug_hairline(Sphere(),p,np.array([0.,30.]))
        arc=np.pad(np.cumsum(np.linalg.norm(np.diff(before[0],axis=0),axis=1)),(1,0))
        # Edge guide: flat on the skin along the root, untouched past 35 mm.
        self.assertLess(radial(p[0])[arc<10.].max(),1.e-6)
        np.testing.assert_allclose(p[0][arc>35.],before[0][arc>35.])
        self.assertTrue(np.all(np.diff(radial(p[0])[(arc>10.)&(arc<35.)])>=-1.e-9))
        # An interior root keeps the reconstructed height.
        np.testing.assert_array_equal(p[1],before[1])

    def test_partial_edge_weight_and_no_edge(self):
        from hair_streams import hug_hairline
        p=self.guide()[None].copy()
        hug_hairline(Sphere(),p,np.array([8.]))
        # Half weight at 8 mm from the border, inside the first 10 mm of arc.
        self.assertAlmostEqual(radial(p[0,1]),.5*radial(self.guide()[1]),places=4)
        q=self.guide()[None].copy()
        hug_hairline(Sphere(),q,np.array([20.]))
        np.testing.assert_array_equal(q,self.guide()[None])


class HelixTest(unittest.TestCase):
    def track(self,y):
        # Swept back past the ear on the +X side, from a root above it.
        z=np.linspace(-20.,-140.,65)
        p=np.stack((np.full(65,85.),np.full(65,y),z),1)
        p[:4,1]=40.
        return p

    def test_layer_at_the_helix_is_carried_over_the_ear(self):
        from hair_streams import over_helix
        p=np.stack((self.track(0.),self.track(-60.),self.track(30.)))
        before=p.copy()
        over_helix(Sphere(),p)
        mid=np.argmin(abs(p[0,:,2]+82.5))
        self.assertGreater(p[0,mid,1],12.)
        self.assertGreater(p[0,mid,1],before[0,mid,1])
        # Root, points ahead of the ear and the locks behind it are unchanged.
        np.testing.assert_array_equal(p[0,:3],before[0,:3])
        np.testing.assert_allclose(p[0,p[0,:,2]>-30.],before[0,before[0,:,2]>-30.])
        np.testing.assert_array_equal(p[1],before[1])
        np.testing.assert_array_equal(p[2],before[2])
        # x and z are never moved.
        np.testing.assert_array_equal(p[...,[0,2]],before[...,[0,2]])

    def test_root_below_the_ear_is_left_alone(self):
        from hair_streams import over_helix
        p=self.track(0.)[None].copy()
        p[0,:4,1]=-40.
        before=p.copy()
        over_helix(Sphere(),p)
        np.testing.assert_array_equal(p,before)


class OcclusionTest(unittest.TestCase):
    def data(self):
        # Guide 0 runs inside the mass (z<0); its follower lies outside it.
        a=np.linspace(0.,.5,9)
        ray=np.stack((np.cos(a),np.sin(a),np.zeros(9)),1)
        guide=np.stack((ray*81.,ray*81.))
        guide[0,:,2]=-5.
        follower=guide.copy()
        follower[0,:,2]=5.
        follower[1]=ray*95.
        g=SimpleNamespace(points=guide)
        data=SimpleNamespace(positions=follower.astype('f'),ids=np.array([0,1]),loose=np.zeros(0,int))
        return g,data

    def test_follower_uses_its_own_location_and_skin_contact(self):
        import hair_cards,hair_strands
        g,data=self.data()
        light=lambda s,g,p,n:np.where(p[...,2]<0,.5,.95)
        with patch.object(hair_cards,'transmittance',light),\
             patch.object(hair_strands,'tuft_opacity',return_value=(np.zeros(0,int),None)):
            value=hair_strands.fibre_occlusion(Sphere(),g,data)
        # Resting on the skin (1 mm) and exposed: isolated coverage.
        np.testing.assert_allclose(value[0],1.)
        # Exposed but 15 mm off the skin keeps its measured value.
        np.testing.assert_allclose(value[1],.95)

    def test_dark_fibre_on_skin_and_tuft_shade(self):
        import hair_cards,hair_strands
        g,data=self.data()
        data.positions[0,:,2]=-5.
        light=lambda s,g,p,n:np.where(p[...,2]<0,.5,.95)
        tuft=(np.array([1]),np.full((1,9),1.))
        with patch.object(hair_cards,'transmittance',light),\
             patch.object(hair_strands,'tuft_opacity',return_value=tuft):
            value=hair_strands.fibre_occlusion(Sphere(),g,data)
        np.testing.assert_allclose(value[0],.5)
        np.testing.assert_allclose(value[1],.95*(1.-.138))
        data.loose=np.array([1])
        with patch.object(hair_cards,'transmittance',light),\
             patch.object(hair_strands,'tuft_opacity',return_value=tuft):
            value=hair_strands.fibre_occlusion(Sphere(),g,data)
        np.testing.assert_allclose(value[1],.95)


class ForeheadTest(unittest.TestCase):
    """Mirror agreement in refine_forehead. Portrait sampling is replaced by a table."""
    def run_refine(self,edges,angles,height=64.,prior=.7,**cfg):
        import hair_reconstruction as hr
        n,m=len(angles),200
        b=np.linspace(0.,1.,m)
        p=np.zeros((n,m,3))
        p[:,:,1]=height
        known=(np.arange(m)[None]<np.asarray(edges)[:,None]).astype('f')
        s=SimpleNamespace(ipd=64.,axes=np.ones(3),cfg={'hairlineMm':1.6,**cfg},photo={})
        with patch.object(hr,'portrait',return_value=(None,np.ones((2,2)),np.zeros(2),1.,'portrait')),\
             patch.object(hr,'front',side_effect=lambda q:q[...,:2]),\
             patch.object(hr,'sample',return_value=known):
            return hr.refine_forehead(s,None,p,b,np.broadcast_to(np.asarray(prior,float),n).copy(),angles)

    def test_symmetric_correction_is_kept(self):
        angles=np.linspace(-.5,.5,20)
        out=self.run_refine(np.full(20,155),angles)
        self.assertTrue(np.all(out>.72))
        np.testing.assert_allclose(out,out[::-1])

    def test_one_sided_step_falls_back_to_the_prior(self):
        angles=np.linspace(-.5,.5,20)
        edges=np.where(angles<0,155,0)
        out=self.run_refine(edges,angles)
        np.testing.assert_allclose(out,.7)
        # Without a mirrored spoke layout the portrait still decides alone.
        skew=np.linspace(-.5,.6,20)
        out=self.run_refine(np.where(skew<0,155,0),skew)
        self.assertGreater(out[0],.72)

    def test_temple_edge_needs_the_recipe(self):
        # A visible edge 19 mm above the eyes could be a fringe. Only a
        # recipe for combed-back hair accepts it as the root line.
        angles=np.r_[np.linspace(-1.1,-.8,15),np.linspace(.8,1.1,15)]
        edges=np.full(30,190)
        np.testing.assert_allclose(self.run_refine(edges,angles,19.),.7)
        out=self.run_refine(edges,angles,19.,temples=1.)
        self.assertTrue(np.all(out>.9))
        # The forehead itself is unaffected.
        middle=np.linspace(-.5,.5,20)
        np.testing.assert_allclose(self.run_refine(np.full(20,155),middle),
                                   self.run_refine(np.full(20,155),middle,temples=1.))

    def test_uneven_side_studies_do_not_notch_one_temple(self):
        # The portrait agrees on both sides but one side study starts lower.
        angles=np.r_[np.linspace(-1.1,-.8,15),np.linspace(.8,1.1,15)]
        prior=np.where(angles>0,.6,.7)
        out=self.run_refine(np.full(30,190),angles,19.,prior,temples=1.)
        np.testing.assert_allclose(out[4:11],out[::-1][4:11],atol=1e-6)
        self.assertTrue(np.all(out[19:26]>.9))

    def test_temples_is_absent_by_default(self):
        from hair_config import settings
        self.assertNotIn('temples',settings({}))
        self.assertEqual(settings({'temples':1.})['temples'],1.)
        for bad in (1.2,-1,True,'auto'):
            with self.assertRaises(ValueError):settings({'temples':bad})


class LayoutTest(unittest.TestCase):
    """An exposed edge root follows a long neighbour instead of a short stub."""
    def run_layout(self,border):
        import hair_anchors
        n=4000
        rng=np.random.default_rng(1)
        roots=np.c_[rng.uniform(-.5,.5,(n,2)),np.zeros(n)]
        pts=np.zeros((2,9,3))
        pts[0,:,1]=np.linspace(0.,10.,9)
        pts[1,:,1]=np.linspace(0.,100.,9)
        pts[1,:,0]=.3
        g=SimpleNamespace(points=pts,fine=np.zeros(2,bool),fringe=np.zeros(2,bool),observed=np.zeros(2,int))
        s=SimpleNamespace(cfg={'children':n//2,'flyaways':0.,'seed':0},density=lambda q:np.ones(len(q)),
                          v=roots,tri=np.repeat(np.arange(n)[:,None],3,1))
        bary=np.tile([1.,0.,0.],(n,1))
        with patch.object(hair_anchors,'distribute',return_value=(roots,np.arange(n),bary)),\
             patch.object(hair_anchors,'border_distance',return_value=np.full(n,border)):
            ids=hair_anchors.layout(s,g)[0]
        return np.bincount(ids,minlength=2)

    def test_edge_roots_avoid_short_guides(self):
        inner=self.run_layout(40.)
        edge=self.run_layout(0.)
        self.assertGreater(inner[0],.3*inner.sum())
        self.assertLess(edge[0],.02*edge.sum())
        self.assertGreaterEqual(edge[0],1)


class Bounded(Sphere):
    """The same scalp with an ear box on each side, as Ears.bounds stores it."""
    class ears(Sphere.ears):
        bounds=np.array([[[-95.,-56.,-107.],[-67.,7.,-61.]],
                         [[67.,-56.,-107.],[95.,7.,-61.]]])


class BandTest(unittest.TestCase):
    """lower_hairline_band: the layer over the hairline band comes down."""
    def run_band(self,distance,height):
        import hair_anchors
        from hair_streams import lower_hairline_band
        a=np.linspace(0.,.6,5)
        out=np.stack((np.zeros_like(a),np.cos(a),-np.sin(a)),1)
        p=(out*(80.+height))[None].repeat(len(distance),0)
        with patch.object(hair_anchors,'border_distance',
                          return_value=np.repeat(np.asarray(distance,float),5)):
            lower_hairline_band(Bounded(),p)
        return radial(p)

    def test_height_above_three_mm_is_reduced_in_the_band(self):
        h=self.run_band([0.,15.,26.,40.,-5.],13.)
        np.testing.assert_allclose(h[0],3.+10.*.35,atol=1.e-9)
        np.testing.assert_allclose(h[1],3.+10.*.35,atol=1.e-9)
        # Half weight halfway through the fade, none beyond 32 mm or outside.
        np.testing.assert_allclose(h[2],13.-10.*.65*.5,atol=1.e-9)
        np.testing.assert_allclose(h[3],13.,atol=1.e-9)
        np.testing.assert_allclose(h[4],13.,atol=1.e-9)

    def test_low_hair_is_left_alone(self):
        h=self.run_band([0.,30.],2.)
        np.testing.assert_allclose(h,2.,atol=1.e-9)

    def test_behind_the_ear_is_left_alone(self):
        # Move the back of the ear in front of the whole track (z 0..-52):
        # every point lies 30 mm or more behind it, so nothing comes down.
        far=lambda x:(np.full(np.shape(x),80.),np.full(np.shape(x),40.),
                      np.full(np.shape(x),6.),np.full(np.shape(x),95.))
        with patch.object(Bounded.ears,'at',staticmethod(far)):
            h=self.run_band([0.,15.],13.)
        np.testing.assert_allclose(h,13.,atol=1.e-9)


class HelixDropTest(unittest.TestCase):
    def test_guide_hanging_past_the_ear_is_not_raised(self):
        from hair_streams import over_helix
        p=HelixTest.track(None,0.)[None].copy()
        # The tail drops well below the helix within the span of the ear.
        p[0,40:,1]=-40.
        before=p.copy()
        over_helix(Sphere(),p)
        np.testing.assert_array_equal(p,before)


class PinnaTest(unittest.TestCase):
    def path(self,x,z,y=(-50.,0.),n=20):
        return np.stack((np.full(n,x),np.linspace(*y,n),np.full(n,z)),1)

    def test_lock_across_the_outer_ear(self):
        from hair_tails import over_pinna
        s=Bounded()
        self.assertTrue(over_pinna(s,self.path(90.,-80.)))
        self.assertTrue(over_pinna(s,self.path(-90.,-80.)))

    def test_locks_clear_of_the_ear(self):
        from hair_tails import over_pinna
        s=Bounded()
        # In front of, behind, inside the rim depth, below and above the ear.
        self.assertFalse(over_pinna(s,self.path(90.,-40.)))
        self.assertFalse(over_pinna(s,self.path(90.,-120.)))
        self.assertFalse(over_pinna(s,self.path(78.,-80.)))
        self.assertFalse(over_pinna(s,self.path(90.,-80.,(-90.,-60.))))
        self.assertFalse(over_pinna(s,self.path(90.,-80.,(5.,30.))))
        # Two samples crossing are not enough.
        q=self.path(90.,-40.)
        q[5:7,2]=-80.
        self.assertFalse(over_pinna(s,q))


class AnchorTest(unittest.TestCase):
    def test_hugged_root_section_is_not_an_anchor(self):
        import hair_anchors,hair_tails
        p=np.zeros((2,30,3))
        p[:,:,1]=np.arange(30)*2.
        with patch.object(hair_anchors,'border_distance',return_value=np.array([0.,30.])):
            index=hair_tails.Attachments(Sphere(),p,np.zeros(2,bool),np.zeros(2,bool))
        # Edge guide: only samples at least 35 mm along. Interior: all but the root.
        np.testing.assert_array_equal(index.j[index.i==0],np.arange(18,30))
        np.testing.assert_array_equal(index.j[index.i==1],np.arange(1,30))


class DensityTest(unittest.TestCase):
    """Scalp.density feathers the outer roots further behind the ear only."""
    def density(self,z,y,depth):
        import hair_fit
        s=object.__new__(hair_fit.Scalp)
        s.center=np.zeros(3)
        s.axes=np.full(3,80.)
        s.ears=Sphere.ears
        s.growth=None
        s.chart=lambda d:d
        s.cfg={'volume':False}
        p=np.array([[80.,y,z]])
        with patch.object(hair_fit,'sample',return_value=np.array([depth])):
            return float(s.density(p)[0])

    def test_behind_the_ear(self):
        # Ear at front -60, back -105, top 6 mm.
        from base import ramp
        self.assertAlmostEqual(self.density(-130.,-20.,0.),.08,places=6)
        self.assertAlmostEqual(self.density(-130.,-20.,6.),.08+.92*ramp(.05,12.,6.),places=6)
        self.assertLess(self.density(-130.,-20.,6.),.42+.58*ramp(.05,6.6,6.))
        self.assertAlmostEqual(self.density(-130.,-20.,20.),1.,places=6)

    def test_front_and_crown_keep_the_edge(self):
        self.assertAlmostEqual(self.density(-130.,40.,0.),.42,places=6)
        self.assertAlmostEqual(self.density(-80.,-20.,0.),.42*self.temple(-80.,-20.),places=6)

    def temple(self,z,y):
        from base import ramp
        x=80.
        t=ramp(-10.,5.,z+60.)*ramp(40.,22.,z+60.)*ramp(.44,.8,x/80.)
        return 1.-.77*t*ramp(6.+18.,6.-18.,y)


if __name__=='__main__':
    unittest.main()
