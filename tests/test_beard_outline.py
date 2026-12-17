"""An outline can support free ends. It cannot create growth or move skin."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
import beard_outline as B
from beard_motion import ribbons,rest_frame,stride


class Outline(unittest.TestCase):
    def setUp(self):
        self.x=np.arange(-55.,55.,B.STEP)
        self.span=64.
        self.dense=np.ones_like(self.x)

    def photograph(self,extension=10.,colour=45.,contrast=36.,seed=9281):
        # Sparse lighting gradient over a resolved field of twisted ridges.
        rng=np.random.default_rng(seed)
        y,x=np.indices((720,660))
        x=(x-330.)/5.
        y=(y-46.)/5.
        jaw=100.-.004*x*x
        lines=np.sin(x*5.2+.49*y+.26*np.sin(.27*y))
        grey=np.where(y<jaw+extension,colour+contrast*lines,133.)
        grey+=.1*x+rng.normal(0.,1.4,grey.shape)
        image=np.repeat(grey.clip(0,255).astype('B')[:,:,None],3,2)
        points=np.zeros((478,2))
        u=np.linspace(-59.,59.,len(B.BORDER))
        points[B.BORDER]=np.c_[u,100.-.004*u*u]*5.+[330.,46.]
        return B.edge(image,points,[330.,46.],np.eye(2)*5.,self.x,self.span)

    def test_require_dense_growth_and_agreeing_fine_contrast_in_both_polarities(self):
        for tone in (45.,202.):
            a=self.photograph(colour=tone)
            b=self.photograph(colour=tone,seed=511)
            _,height,w=B.combine(self.x,[a,b],self.dense,self.span)
            self.assertGreater((w>.5).mean(),.9)
            np.testing.assert_allclose(np.median(height[w>.5]),10.,atol=1.5)
            self.assertIsNone(B.combine(self.x,[a,b],0.*self.dense,self.span))
            self.assertIsNone(B.combine(self.x,[a,self.photograph(extension=20.)],self.dense,self.span))

    def test_reject_cast_shadow_even_with_a_dark_edge(self):
        a=self.photograph(contrast=0.)
        b=self.photograph(contrast=0.,seed=913)
        self.assertIsNone(B.combine(self.x,[a,b],self.dense,self.span))

    def test_partial_growth_cannot_bleed_laterally(self):
        a=self.photograph()
        limit=np.abs(self.x-21.)<13.
        _,_,support=B.combine(self.x,[a,a],self.dense*limit,self.span)
        self.assertFalse(support[~limit].any())
        self.assertGreater(support.max(),.9)

    def test_supported_profile_limits_the_drop_without_changing_the_other_side(self):
        z=np.array([0.,0.,14.])
        x=np.array([-35.,35.,21.])
        aim=np.array([12.,12.,12.])
        profile=np.array([[-5.,0.,5.],[99.,99.,99.],[1.,1.,1.]])
        h=np.full_like(z,95.)
        np.testing.assert_allclose(B.depth_limit(z,x,aim,h,{},self.span),aim)
        np.testing.assert_allclose(B.depth_limit(z,x,aim,h,{-1:profile},self.span),[8.,12.,12.])

    def test_no_new_roots_and_no_added_moustache_length(self):
        vertices=np.array([[0.,-50.,2.],[12.,-50.,2.],[0.,-114.,2.]])
        tri=np.array([[0,2,1]])
        rows=np.array([[0,t,.05,1.,0.,2.,.15,.42,.08,44.,55.,66.] for t in (.1,.83)])
        outline=self.x,np.full_like(self.x,105.),np.full_like(self.x,12.),self.dense
        def generate(curve):return B.grow(rows,vertices,tri,curve,self.span,76.)
        self.assertIs(generate(None),rows)
        a=generate(outline)
        np.testing.assert_array_equal(a,generate(outline))
        self.assertEqual(a.shape,(len(rows),stride(3)))
        order=np.argsort(a[:,1])
        np.testing.assert_allclose(a[order,:12],rows,atol=1.e-6)
        np.testing.assert_array_equal(a[order[0],12:],0.)
        self.assertGreater(a[order[1],14],0.)

    def test_deforming_curl_matches_transported_endpoints_and_polar_frame(self):
        p=np.array([[.3,.1,0.],[8.,1.,0.],[5.,7.,0.]])
        tri=np.arange(3)[None]
        rows=np.array([[0,.25,.25,.8,.6,3.,.1,.2,.11,51,61,44,0.,0.,4.,.6]])
        rest=rest_frame(p,tri,rows,3)
        def mid(v,data):return ribbons(v,tri,data,rest).mean(2)[0]
        short=mid(p,rows[:,:12])
        actual=mid(p,rows)
        np.testing.assert_allclose(actual[0],short[0],atol=1.e-8)
        np.testing.assert_allclose(actual[-1]-short[-1],[0.,0.,4.],atol=1.e-8)
        derivative=actual[1]-short[1]
        self.assertGreater(np.linalg.norm(derivative[:2]),.4)
        stretch=np.array([[1.1,.35,0.],[.35,.8,0.],[0.,0.,1.]])
        rotate=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
        posed=mid(p@stretch@rotate+2.,rows)
        np.testing.assert_allclose(posed-posed[0],(actual-actual[0])@rotate,atol=1.e-8)
        with self.assertRaises(ValueError):rest_frame(p,tri,rows,2)
        with self.assertRaises(ValueError):stride(4)


if __name__=='__main__':unittest.main()
