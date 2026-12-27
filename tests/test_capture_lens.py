import sys,types,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from capture_lens import Lens,lens
from mesh import Mesh


class CaptureLens(unittest.TestCase):
    def setUp(self):
        self.lens=Lens([0.,16.,.7],.01,1200.)
        rng=np.random.default_rng(4)
        self.v=rng.uniform([-.8,14.6,-1.3],[.8,17.2,1.1],(400,3))

    def test_camera_at_that_distance_sees_the_orthographic_view(self):
        v=self.v[self.v[:,2]>.01]
        out=self.lens.points(v)
        depth=(self.lens.origin[2]-out[:,2])/self.lens.unit
        seen=(out[:,:2]-self.lens.origin[:2])*(1200./(1200.+depth))[:,None]
        np.testing.assert_allclose(seen,v[:,:2]-self.lens.origin[:2],atol=1e-9)

    def test_profile_depth_and_pupil_plane_stay(self):
        out=self.lens.points(self.v)
        np.testing.assert_array_equal(out[:,2],self.v[:,2])
        plane=self.v.copy();plane[:,2]=.7
        np.testing.assert_allclose(self.lens.points(plane),plane,atol=1e-12)

    def test_normals_match_finite_differences(self):
        rng=np.random.default_rng(7)
        n=rng.normal(size=self.v.shape);n/=np.linalg.norm(n,axis=1,keepdims=True)
        a=np.cross(n,[.3,.2,.9]);b=np.cross(n,a);e=1e-5
        p=self.lens.points
        expected=np.cross(p(self.v+e*a)-p(self.v-e*a),p(self.v+e*b)-p(self.v-e*b))
        expected/=np.linalg.norm(expected,axis=1,keepdims=True)
        expected*=np.sign((np.cross(a,b)*n).sum(1))[:,None]
        np.testing.assert_allclose(self.lens.normals(self.v,n),expected,atol=1e-5)

    def test_undo_restores_the_fitted_frame(self):
        n=np.random.default_rng(9).normal(size=self.v.shape);n/=np.linalg.norm(n,axis=1,keepdims=True)
        v,back=self.lens.undo(self.lens.points(self.v),self.lens.normals(self.v,n))
        np.testing.assert_allclose(v,self.v,atol=1e-12)
        np.testing.assert_allclose(back,n,atol=1e-12)

    def test_poses_follow_the_same_map(self):
        delta=np.full_like(self.v,.03)
        f=np.array([[0,1,2]])
        m=Mesh('Face',self.v,f,np.zeros((3,2)),f,'Skin',np.ones((400,1)),{'jawOpen':delta})
        out=self.lens.mesh(m)
        np.testing.assert_allclose(out.v+out.shapes['jawOpen'],self.lens.points(self.v+delta))
        self.assertIs(m.shapes['jawOpen'],delta)

    def test_off_unless_requested(self):
        fit=types.SimpleNamespace(cfg={},eyes=[([.31,16.,.7],0,0),([-.31,16.,.7],0,0)])
        self.assertIsNone(lens(fit))
        fit.cfg={'captureDistanceMm':1200,'pupilSpanMm':62.}
        self.assertAlmostEqual(lens(fit).unit,.01)
        fit.cfg={'captureDistanceMm':12}
        with self.assertRaises(ValueError):lens(fit)


if __name__=='__main__':unittest.main()
