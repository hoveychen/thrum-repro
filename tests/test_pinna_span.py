"""An unseen lobe, a single long shadow and a coherent rim are different evidence."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from pinna_span import rolls,span_change,SIGMA


class PinnaSpan(unittest.TestCase):
    def test_bake_fades_on_far_side_of_self_occlusion_at_physical_scale(self):
        from pinna_portrait import visibility_falloff
        x=np.array([-2.,-.5,0.,.5,1.5,3.5])
        for density in [4,8]:
            depth=np.full((24,12*density),-50.,'f')
            uv=np.c_[(x+6)*density,x*0+12.]
            np.testing.assert_array_equal(visibility_falloff(depth,density,uv),1.)
            depth[:,6*density:]-=19.
            weight=visibility_falloff(depth,density,uv)
            np.testing.assert_allclose(weight[:3],[1.,1.,0.])
            self.assertTrue(0<weight[3]<weight[4]<1)
            self.assertEqual(weight[5],1.)
            if density==4:base=weight
            else:np.testing.assert_allclose(weight,base,atol=.01)

    def test_frontal_and_registered_profile_slopes_need_two_reliable_cameras(self):
        from unittest.mock import patch
        from scipy import sparse
        from pinna_relief import paired
        # A flat subdivision patch with an observed tilt. The same
        # displacement solves both constraints, up to a depth constant.
        y,x=np.indices((14,14))
        p=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        n=np.zeros_like(p)
        n[:,2]=1.
        ids=np.arange(len(p)).reshape(x.shape)
        edges=np.c_[ids[:,:-1].ravel(),ids[:,1:].ravel()]
        support=np.ones(len(p))
        gap=np.zeros(len(p))
        def solve(front,profile,registered=True):
            with patch('profile_ear.alignment',return_value=True if registered else None), \
                    patch('profile_ear.observation',return_value=profile), \
                    patch('pinna_portrait.observe',return_value=front):
                return paired(None,-1,gap,p,None,n,edges,sparse.eye(len(p),format='csr'),n)
        for slope in (.18,-.18):
            seen=np.tile([-slope,0.,1.],(len(p),1))/np.hypot(slope,1.)
            side=(seen,None,None,support,None)
            front=(None,seen,support,None)
            rows=solve(front,side)
            self.assertEqual(len(rows),2)
            for matrix,target,receipt,_,_ in rows:
                np.testing.assert_allclose(matrix@(slope*p[:,0]+.37),target,atol=1.e-10)
                self.assertGreater(np.linalg.norm(target),1.)
                self.assertEqual(receipt['depthWeight'],0.)
            self.assertFalse(solve(front,side,False))
            self.assertFalse(solve(None,side))
            self.assertFalse(solve(front,None))
            for normals,weight in ((-seen,support),(seen,support*(p[:,0]<3))):
                self.assertFalse(solve((None,normals,weight,None),side))
                self.assertFalse(solve(front,(normals,None,None,weight,None)))

    def test_inclination_never_pushes_out_the_temple(self):
        from pinna_frame import displacement
        dx=np.full(5,5.)
        dy=np.full(5,9.)
        w=np.array([1.,.95,.81,.41,0.])
        for width in (5.,11.):
            d=width*np.array([0.,.5,1.,2.,3.])
            for side in (-1,1):
                result=displacement(side,dx,dy,w,d,width)
                self.assertEqual(result[0,0],side*5.)
                self.assertGreater(result[1,0]*side,0.)
                np.testing.assert_array_equal(result[2:,0],0.)
                np.testing.assert_allclose(result[:,1],-9.*w)
                np.testing.assert_array_equal(result[:,2],0.)

    def test_inclination_is_relative_to_each_observed_ear(self):
        from pinna_frame import tilt
        grid=np.arange(-30.,80.,.25)
        edge=dict(grid=grid,old=np.full_like(grid,75.),extent=[-6.,44.],
                  guide=[4.,54.],photo=[6.,66.])
        def line(key,slope):
            top,base=edge[key]
            return 76.+slope*50.*((grid-top)/(base-top)-.5)
        # A horizontal registration bias alone cannot cause a tilt.
        for a,b in [(0.,0.),(.25,-.25),(.5,.02)]:
            edge['widths']=line('guide',a),line('photo',b)
            self.assertIsNone(tilt(edge))
        for slope in [-.27,.13]:
            edge['widths']=line('guide',slope),line('photo',slope)
            edge['widths'][0][(grid>27)&(grid<29)]+=9.
            np.testing.assert_allclose(tilt(edge),[slope,1.],atol=1.e-6)

    def test_transfer_keeps_the_ear_together_and_pinned_skin_fixed(self):
        from pinna_frame import field
        y,x=np.indices((19,19))
        p=np.stack([x,y,.04*(x-9.)**2],2).reshape(-1,3)
        k=np.arange(len(p)).reshape(x.shape)[:-1,:-1].ravel()
        q=k[:,None]+[0,1,20,19]
        r=np.linalg.norm(p[:,:2]-[9,9],axis=1)
        seat=r<3.
        free=r<9.
        left=field(p,q,seat,free)
        right=field(p*[-1.,1.,1.],q[:,::-1],seat,free)
        np.testing.assert_allclose(left,right,atol=1.e-10)
        np.testing.assert_array_equal(left[seat],1.)
        np.testing.assert_array_equal(left[~free],0.)
        self.assertGreater(left[r==5.].min(),0.)
        self.assertLess(left[r==5.].max(),1.)
        self.assertLess(abs(np.diff(left[q],axis=1)).max(),.5)

    def edge(self):
        return dict(guide=np.array([0.,53.]),photo=np.array([.5,53.]),
                    extent=np.array([0.,42.]),both=np.ones(2))

    def test_poles_are_local_and_require_agreement(self):
        edge=self.edge()
        for source in ('photo','guide'):
            contrary=self.edge()
            contrary[source][1]=45.
            np.testing.assert_array_equal(span_change(contrary,[.25,54.],np.ones(2))[0],0.)
        # Zero support in the profile, or agreement only in that view.
        for r,a in [([.25,53.],np.zeros(2)),([.25,43.],np.ones(2))]:
            np.testing.assert_array_equal(span_change(edge,r,a)[0],0.)
        shift,trust=span_change(edge,[.25,53.],np.ones(2))
        np.testing.assert_allclose(shift,[0.,11.-SIGMA])
        np.testing.assert_allclose(trust,1.)
        # Do not let the earlier pole infer an occluded one.
        edge['both'][1]=0.
        np.testing.assert_array_equal(span_change(edge,[.25,53.],np.ones(2))[0],0.)

    def test_flat_patch_and_unbroken_wall_are_ignored(self):
        for normal in ([0.,0.,1.],[0.,-.8,.6]):
            field=np.full((390,320,3),normal,dtype='f')
            for side in (-1,1):
                for position in ([2.,48.],[2.,90.],[2.,130.]):
                    _,score=rolls(field,[153.,117.],3.,side,position)
                    np.testing.assert_array_equal(score,0.)
                # The bottom of a cropped frame is not an ending.
                _,score=rolls(field[:265],[153.,117.],3.,side,[2.,48.])
                np.testing.assert_array_equal(score,0.)

    def test_normal_polarity_sample_density_and_mirror(self):
        for scale in (2.,5.):
            for side in (-1,1):
                y,x=np.mgrid[:600,:500]
                field=np.full((600,500,3),[0.,0.,1.],dtype='f')
                u=(x-250)*side/scale
                h=(y-180)/scale
                for d,z in ((-1,-3.),(1,54.)):
                    stripe=(abs(h-z)<1.)&(u>-28.)&(u<-19.)
                    field[stripe]=[0.,-.8*d,.6]
                ends,score=rolls(field,[250.,180.],scale,side,[-5.,56.])
                np.testing.assert_allclose(ends,[-3.,54.],atol=.5)
                self.assertTrue((score>.8).all())
                field[:,:,1]*=-1.
                np.testing.assert_array_equal(rolls(field,[250.,180.],scale,side,[-5.,56.])[1],0.)


if __name__=='__main__':unittest.main()
