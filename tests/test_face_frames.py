"""Features keep their own coordinate frames through capture and replay."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'pipeline'),str(ROOT/'scripts')]
from articulation import supported_depth
from conform import posterior_alignment
from check_vault import outline
from check_ear_outline import comparison,HEIGHTS
from check_chin import score
from track_chin import bind as bind_chin,lookup as locate_chin,project as project_chin
from jaw_visibility import JAW,Jaw
from profile_ear import duplicate,register
from pinna_span import rolls,span_change
from throat_detail import continue_gate


class LocalFrames(unittest.TestCase):
    def test_chin_probe_follows_motion_and_rejects_occluded_skin(self):
        size=128
        settings=dict(unit=.001,width=size,mouth=[0.,0.,0.],
                      cameras={'v':([0.,0.,0.],0.,0.,128.)})
        # Surface slopes in depth, so affine screen weights would
        # move the wrong material point during a translation.
        p=np.array([[-.05,-.05,-.14],[.05,-.05,.08],[0.,.05,0.]])
        p=np.vstack([p,p+[.2,0.,0.]])
        t=np.array([[0,1,2],[3,4,5]])
        def camera(v):return project_chin(v,np.zeros(3),settings,'v')
        rest=camera(p)
        anchors=bind_chin(rest,t,size)
        grid,seen=locate_chin(rest,t,anchors,.001)
        self.assertTrue(seen[64,64])
        np.testing.assert_allclose(grid[64,64],[64,64],atol=.0001)
        q=p.copy()
        q[:3]+=[.01,.003,.035]
        grid,seen=locate_chin(camera(q),t,anchors,.001)
        self.assertTrue(seen[64,64])
        inside,tri,bary=anchors
        idx=np.flatnonzero(np.flatnonzero(inside)==64*size+64)[0]
        expected=camera((bary[idx]@q[tri[idx]])[None])
        np.testing.assert_allclose(grid[64,64],expected[0,:2],atol=.0001)
        self.assertGreater(grid[64,64,0],70.)
        q[3:]=q[:3]+[0.,0.,.03]
        _,seen=locate_chin(camera(q),t,anchors,.001)
        self.assertFalse(seen[64,64])

    def test_long_line_detector_rejects_smooth_shade_and_revisits_each_side(self):
        y,x=np.indices((268,268),dtype='f')
        skin=179.-.14*y+.04*x
        for side in (-1,1):
            step=side*(x-134.)*.6+141.
            marked=skin-32.*(y>step)
            edge=score(marked,58.,24.)
            self.assertGreater(edge['peak'],20.)
            clean=score(skin,58.,24.,edge)
            self.assertLess(clean['peak'],.1)
            self.assertLess(clean['atPriorPeak'],.1)
            moved=score(skin-32.*(y>step+15.),58.,24.,edge)
            self.assertGreater(moved['peak'],20.)
            self.assertLess(moved['atPriorPeak'],1.)

    def test_ear_endpoint_error_survives_a_close_mid_rim_match(self):
        y=HEIGHTS
        def contour(end):
            return 65.+8.*(1+np.tanh((y-1.)/1.5))*(1-np.tanh((y-end)/1.5))*.5
        old=contour(49.)
        target=contour(59.)
        result=comparison(target,old)
        np.testing.assert_allclose(result['errorMm'],[0.,-10.],atol=.25)
        self.assertGreater(result['observationToExport']['peakMm'],7.)
        self.assertGreater(result['exportToObservation']['peakMm'],7.)
        clean=comparison(target,target)
        self.assertEqual(clean['errorMm'],[0.,0.])
        self.assertEqual(clean['observationToExport']['peakMm'],0.)
        self.assertIsNone(comparison(target,np.full_like(target,65.))['exportedMm'])

    def test_depth_bound_follows_the_mouth_and_keeps_real_asymmetry(self):
        x=np.array([-28.,-16.,0.,16.,28.])
        z=np.array([-22.,-2.,1.,-5.,-23.])
        origin=np.zeros(3)
        expected=np.maximum(z,-(4.32+.019*x*x))
        for dx,dz in ((0.,0.),(7.,-4.),(-12.,9.)):
            np.testing.assert_allclose(supported_depth(x+dx,z+dz,origin+[dx,0,dz]),expected+dz)
        self.assertNotEqual(expected[1],expected[-2])
        self.assertEqual(expected[0],expected[-1])

    def test_vault_warp_needs_independent_surface_support_on_both_sides(self):
        x,y=np.meshgrid([-4.,-3.,-2.,2.,3.,4.],np.arange(12.))
        x,y=x.ravel(),y.ravel()
        v=np.c_[x,y,np.zeros(len(y))]
        dz=y*0.
        shift=dz+3.
        observed=v+[0.,0.,3.]
        self.assertTrue(posterior_alignment(v,observed,dz,shift))
        for sample in (v,observed[x>0],observed[x<0],v[:1],v+[0.,0.,.25]):
            self.assertFalse(posterior_alignment(v,sample,dz,shift))
        one=v.copy()
        one[x>0]=observed[x>0]
        self.assertFalse(posterior_alignment(v,one,dz,shift))
        # A lower median alone cannot override a worse 90th percentile.
        bad=shift.copy()
        bad[y<3]=9.
        self.assertFalse(posterior_alignment(v,observed,dz,bad))

    def test_outline_detects_a_peak_on_a_round_cap(self):
        x=np.arange(-69.,70.)
        v=np.c_[x,np.sqrt(72.**2-x*x),np.zeros_like(x)]
        e=np.c_[np.arange(len(v)-1),np.arange(1,len(v))]
        ref=outline(v,e,0.,0.)
        v[:,1]+=np.maximum(0.,8.-np.abs(x-12.))
        changed=outline(v,e,0.,0.)
        self.assertGreater(changed['crest']['degrees'],3*ref['crest']['degrees'])
        self.assertLess(changed['dip']['degrees'],0.)
        self.assertAlmostEqual(changed['crest']['pointMm'][0],12.,delta=2.)

    def test_jaw_uses_observed_pixels_and_transformed_motion(self):
        x=np.linspace(-65.,65.,len(JAW))
        lm=np.zeros((478,3))
        lm[list(JAW),:2]=np.c_[x,-90.+.015*x*x]
        transform=np.array([[0.,-.25],[.25,0.],[8.,-6.]])
        mask=Jaw(dict(landmarks=lm,matrix=transform))
        points=np.array([[0.,-110.],[0.,-89.],[0.,-86.],[40.,-51.],[0.,-49.],[56.,14.]])
        pixels=(points-transform[-1])@np.linalg.inv(transform[:2])
        np.testing.assert_allclose(mask.photographed(pixels,1.),mask.support(points))
        small=mask.support(points,1.)
        large=mask.support(points,2.5)
        self.assertEqual(small[0],0.)
        self.assertGreater(small[2],large[2])
        self.assertGreater(small[3],small[1])
        np.testing.assert_array_equal(small[-2:],[1.,1.])
        grazing=mask.transfer(np.c_[points,np.zeros(len(points))],np.zeros((len(points),3)))
        self.assertLess(grazing[2],small[2])
        self.assertEqual(grazing[-2],1.)
        for unavailable in (None,{},dict(landmarks=np.zeros((20,2))),dict(landmarks=lm*0)):
            test=Jaw(unavailable)
            np.testing.assert_array_equal(test.support(points),1.)
            np.testing.assert_array_equal(test.photographed(pixels,2.),1.)

    def test_throat_material_only_continues_at_corresponding_physical_points(self):
        # The two charts have opposite UV orientations. The face is 20 mm
        # and shares the first two points with the neck.
        p=np.array([[0.,0.,0.],[.2,0.,0.],[.2,.2,0.],[0.,.2,0.]])
        tex=np.array([[.1,.1],[.9,.1],[.9,.9],[.1,.9]])
        tri=np.array([[0,1,2],[0,2,3]])
        head=SimpleNamespace(v=p,frame=lambda:(p,tex,None,None,None,tri,None))
        neck=SimpleNamespace(frame=lambda:(p[:2],1.-tex[:2]))
        trusted=np.ones((64,64),'f')
        self.assertIsNone(continue_gate(head,neck,trusted,64))
        trusted[:16,-16:]=0.
        result=continue_gate(head,neck,trusted,64)
        self.assertLess(result[56,8],.1)
        self.assertGreater(result[56,55],.9)
        self.assertGreater(result[8,8],.9)
        self.assertEqual(result[0,0],1.)


class EarRegistration(unittest.TestCase):
    @staticmethod
    def folds():
        y,x=(np.arange(220)-110.)*.5,(np.arange(220)-110.)*.5
        x,y=np.meshgrid(x,y)
        d=np.hypot((x-.17*y)/13.,y/25.)
        rim=np.exp(-((d-.85)/.09)**2)
        relief=rim+.8*np.exp(-((x-2.)/3.)**2-((y+6.)/6.)**2)
        gy,gx=np.gradient(relief)
        return np.float32(np.dstack((gx,gy,1.+gx*0.))),np.float32(d<1.)

    def test_ear_height_requires_two_silhouettes_and_an_ending_in_profile(self):
        image=np.zeros((340,200,3),'f')
        image[...,2]=1.
        center=np.array([100.,90.])
        ends=np.array([-11.,48.])
        # Opposite vertical rolls on both ears. A long wall or a signal
        # cut by the edge of a cropped image should not count as a lobe.
        for y,sign in zip(ends,[1.,-1.]):
            i=int(y*3+center[1])
            image[i-4:i+5,64:136]=[0.,sign,0.]
        for side in (-1,1):
            position,trust=rolls(image,center,3.,side,ends)
            np.testing.assert_allclose(position,ends,atol=1.5)
            self.assertTrue((trust>.8).all())
        edge=dict(guide=ends,photo=ends-.5,both=np.ones(2),extent=ends+[6.,-8.])
        move,_=span_change(edge,position,trust)
        self.assertLess(move[0],-2.)
        self.assertGreater(move[1],4.)
        for modified in (dict(both=np.zeros(2)),dict(photo=ends+9.),dict(extent=ends)):
            self.assertFalse(span_change({**edge,**modified},position,trust)[0].any())
        wall=image.copy()
        wall[180:,64:136]=[0.,-1.,0.]
        for altered in (wall,image[:230]):
            position,trust=rolls(altered,center,3.,1,ends)
            move,_=span_change(edge,position,trust)
            self.assertLess(move[0],-2.)
            self.assertEqual(move[1],0.)

    def test_only_connected_folds_reach_the_join(self):
        x,y=np.mgrid[-44:44:.5,-44:44:.5].reshape(2,-1)
        p=np.stack((x,y,x*0.),1)
        radius=np.maximum(0.,np.hypot(x,y)-9.)
        t,b=np.broadcast_to(np.eye(3)[:2,None],(2,len(p),3))
        rng=np.random.default_rng(1284)
        fine=rng.normal(0.,.03,len(x))+.04*np.sin(x/22.)
        stroke=np.exp(-.5*((x-y*.65)/.88)**2)*(y>3.)*(y<24.)
        separate=np.exp(-.5*((x+26.)/.88)**2)*(abs(y)<10.)
        def find(signal):
            v=np.stack((fine+.42*signal,x*0.,np.ones_like(x)),1)
            return duplicate(p,np.zeros(3),42.,radius,np.eye(3),v,t,b)
        for field in (find(0.),find(separate)):
            self.assertLess(float(field[radius>17.].max()),.01)
        result=find(stroke+separate)
        self.assertGreater(float(result[(stroke>.9)&(y>20.)].min()),.95)
        self.assertLess(float(result[separate>.9].max()),.01)

    def test_displaced_top_and_bottom_must_agree(self):
        model,mask=self.folds()
        for dx,dy in [(18,-6),(-16,10)]:
            observed=np.roll(model,(dy,dx),axis=(0,1))
            result=register(model,observed,mask,2.,50.)
            self.assertIsNotNone(result)
            scale,offset,info=result
            np.testing.assert_allclose(offset,[dx/2.,dy/2.],atol=.8)
            self.assertGreater(info['after'],info['before'])
            self.assertGreater(min(info['sections']),.8)
        flat=np.zeros_like(model)
        flat[:,:,2]=1.
        for weak in (flat,model.copy(),np.roll(model,1,axis=0)):
            self.assertIsNone(register(model,weak,mask,2.,50.))
        self.assertIsNone(register(model,model,np.zeros_like(mask),2.,50.))
