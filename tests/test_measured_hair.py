"""Small, offline checks for the observation-to-strands pipeline."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'pipeline'),str(ROOT/'scripts')]
from base import unit
from hair_anchors import cap_observations
from hair_contact import release_falloff
from hair_field import View
from hair_guides import Locks
from hair_orientation import image_field,maps_field,line
from hair_ridges import matte,extract
from hair_segments import Surface,PosedStrands
from hair_skin import follow
from hair_strands import tuft_opacity,verify_files,decode
from hair_strokes import strongest_path
from hair_tails import Ray,correspondence,relax
from hair_tufts import confirmed
from hair_wisps import enter_lock
from hair_wrap import detect
from capture_set import digest


def view(i,img):
    v=View.__new__(View)
    v.scale=np.array([3.,3.])
    v.offset=np.full(2,(img.shape[0]-1)*.5)
    v.color,v.origin,v.i=img,np.zeros(3),i
    return v


class MeasurementTests(unittest.TestCase):
    def test_pigment_ignores_a_single_rim_and_saturated_highlights(self):
        from hair_palette import multiview
        def lock(fill):
            tile=np.full((248,248,3),255,'uint8')
            tile[36:212,36:212]=(49,44,40)
            tile[36:212,36:212:4]=fill
            return tile
        dark=lock((49,44,40))
        grey=lock((151,148,142))
        warm=lock((218,143,77))
        def sheet(*parts):
            return multiview(np.concatenate([np.hstack(parts[:2]),np.hstack(parts[2:])]))
        self.assertEqual(sheet(grey,dark,dark,dark)['silver'],0)
        self.assertEqual(sheet(warm,warm,warm,warm)['silver'],0)
        mixed=sheet(grey,grey,grey,dark)
        self.assertAlmostEqual(mixed['silver'],.25,delta=.02)
        self.assertEqual(mixed['base'],[49,44,40])
        self.assertIsNone(multiview(np.full((180,180,3),255,'uint8')))

    def test_automatic_palette_keeps_explicit_pigments_and_recipe(self):
        from hair_config import settings
        from hair_palette import resolve
        from unittest.mock import patch
        data=dict(base=[96,83,77],silver=.27)
        cfg=settings(dict(style='reference',volume=True))
        def test(cfg):
            photo=dict(method='concept contrast',medianColor=[29,24,20])
            with patch('raster.read',return_value=None),patch('hair_palette.multiview',return_value=data):
                return resolve(Path('.'),cfg,photo)
        self.assertEqual(test(cfg),([96,83,77],.27))
        self.assertEqual(cfg['silver'],'auto')
        self.assertEqual(test(dict(cfg,silver=0)),([96,83,77],0))
        self.assertEqual(test(dict(cfg,color='#0140fe',silver=.11)),([1,64,254],.11))
        self.assertEqual(test(settings(dict(color='#0140fe',volume=True))),([1,64,254],0))
        self.assertEqual(test(settings({})),([29,24,20],0))
        for bad in (True,-.5,'mostly'):
            with self.assertRaises(ValueError):settings({'silver':bad})

    def test_scoped_portrait_measurement_does_not_count_an_unobserved_bob_as_error(self):
        from hair_similarity import residual
        y,x=np.mgrid[:180,:180]
        rgb=np.repeat((25+((x+y)%11)*12).astype('uint8')[...,None],3,axis=-1)
        scope=y<88
        rendered=(x>24)&(x<152)&(y>15)&(y<171)
        reference=rendered&(y<94)
        a,b=(rgb,reference),(rgb,rendered)
        full=residual(a,b)
        partial=residual(a,b,scope=scope)
        self.assertLess(full['iou'],.6)
        self.assertEqual(partial['iou'],1.)
        self.assertLess(partial['measuredGroomFraction'],.55)
        self.assertEqual(partial['edgeMm'],[0.,0.])
        broken=rendered.copy()
        broken[20:40,45:81]=False
        self.assertLess(residual(a,(rgb,broken),scope=scope)['iou'],1.)

    def test_turnaround_colour_survives_without_map_derivatives(self):
        from hair_field import sheet_view
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            colors=[(100,50,12),(21,195,170),(48,87,148),(255,241,222)]
            tiles=[np.full((64,64,3),rgb,'uint8') for rgb in colors]
            cv2.imwrite(str(path/'views.png'),np.vstack((np.hstack(tiles[:2]),np.hstack(tiles[2:])))[:,:,::-1])
            for i,c in enumerate(colors):
                self.assertEqual(sheet_view(path,i)[500,500].tolist(),list(c))

    def test_ablation_compares_whole_bindings_after_reassignment(self):
        from hair_fields import anchor_digest
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'roots.bin'
            rows=np.array([[7,6,5,4],[1,2,3,4],[4,5,6,7]],'<u2')
            rows.tofile(path)
            before=anchor_digest(path,1)
            rows[[0,2,1]].tofile(path)
            self.assertEqual(before,anchor_digest(path,1))
            rows[1,2]+=1
            rows.tofile(path)
            self.assertNotEqual(before,anchor_digest(path,1))

    def test_support_follows_a_dark_line_and_ignores_blank_sheet(self):
        img=np.full((256,256,3),255,'uint8')
        cv2.ellipse(img,(82,136),(49,94),0,0,360,(42,32,27),-1)
        clean=extract(*matte(img,3.),3.)
        self.assertEqual(len(clean),0)
        cv2.line(img,(102,100),(226,26),(47,35,28),2,cv2.LINE_AA)
        strokes=extract(*matte(img,3.),3.)
        self.assertTrue(any(s.length>24 and np.linalg.norm(s.xy[-1]-[226,26])<9 for s in strokes))

    def test_unsigned_direction_survives_contrast_reversal(self):
        y,x=np.mgrid[:120,:120]
        img=np.repeat(((x+y)%23<7).astype('uint8')[...,None]*180,3,axis=-1)
        mask=np.ones(y.shape,bool)
        a=image_field(img,mask)
        b=image_field(255-img,mask)
        np.testing.assert_allclose(a[12:-12,12:-12],b[12:-12,12:-12],atol=.0002)
        direction=line(a[60,60])
        self.assertGreater(abs(direction@unit(np.array([1.,-1.]))),.99)
        # Uniform or unavailable estimates provide no extra constraint.
        np.testing.assert_allclose(maps_field(img,mask,img*0,img*0),a)

    def test_continuous_valley_wins_over_isolated_bright_distractors(self):
        rng=np.random.default_rng(42)
        response=rng.random((64,45))*.08
        target=np.round(16.+6.*np.sin(np.arange(64)*.08)).astype(int)
        response[np.arange(len(target)),target]=.82
        response[21,36]=1.7
        found=strongest_path(response)
        self.assertLessEqual(np.max(abs(found-target)),1)
        with self.assertRaises(ValueError):strongest_path(response*np.nan)

    def test_pairing_abstains_when_height_or_scan_disagrees(self):
        y=np.linspace(2.,-27.,39)
        def ray(i,x):
            return Ray(i,0,np.c_[np.full(39,x),y],.12,29.,12.,6.)
        reference=ray(0,8.)
        profile=ray(1,-5.)
        source=np.array([[8.,2.,-5.],[0.,0.,0.]])
        match=correspondence([[reference],[profile]],source,63.)
        self.assertEqual(len(match),1)
        np.testing.assert_allclose(match[0][2],np.c_[np.full(39,8.),y,np.full(39,-5.)])
        self.assertFalse(correspondence([[reference],[profile]],source+100.,63.))
        profile.points[:,1]+=50.
        self.assertFalse(correspondence([[reference],[profile]],source,63.))

    def test_dense_extension_needs_an_opposed_observation(self):
        img=np.full((360,360,3),255,'uint8')
        cv2.circle(img,(167,183),85,(30,19,18),-1)
        tuft=img.copy()
        cv2.ellipse(tuft,(264,182),(41,9),-8,0,360,(28,20,20),-1)
        one=[view(0,img),view(1,tuft),view(2,img),view(3,img)]
        self.assertFalse(list(confirmed(one,65.)))
        one[3]=view(3,tuft[:,::-1].copy())
        found=list(confirmed(one,65.))
        self.assertEqual(len(found),1)
        a,b,d=found[0]
        self.assertLess(d,1.5)
        self.assertEqual(a.axis,b.axis)
        self.assertGreater(a.length,12.)

    def test_wrap_needs_a_peak_across_the_neck_in_multiple_cameras(self):
        axis=np.linspace(-.65,.65,81)
        angle=np.linspace(-2.6,2.6,121)
        votes=np.broadcast_to(np.where(abs(axis)<.18,.54,-.48),(3,len(axis))).copy()
        field=np.broadcast_to(votes[0,:,None],(81,121))
        center,extent=detect(axis,angle,votes,field,1.)
        self.assertLess(abs(center).max(),.03)
        self.assertTrue(np.all((extent>.18)&(extent<.47)))
        votes[1:]=0.
        self.assertIsNone(detect(axis,angle,votes,field,1.))
        self.assertIsNone(detect(axis,angle,np.full_like(votes,.8),field,1.))

    def test_temple_uses_physical_height_and_retains_roots(self):
        y=np.arange(-8.,-100.,-1.)
        q=np.c_[83-2*np.sin(y*.08),y,-60.+.15*y]
        roots=np.array([[76.,1.,-57.],[71.,7.,-59.]])
        path=enter_lock(q,roots,np.linspace(0,1,65))
        np.testing.assert_allclose(path[:,0],roots)
        np.testing.assert_allclose(path[:,-1],np.tile(q[-1],(2,1)))
        np.testing.assert_allclose(path[:,21:,0],np.interp(-path[:,21:,1],-y,q[:,0]))
        path[:,27,0]+=3.
        relax(path,[0,1])
        np.testing.assert_allclose(path[:,0],roots)
        np.testing.assert_allclose(path[:,-1],np.tile(q[-1],(2,1)))

    def test_preview_budget_and_wind_do_not_move_a_bound_section_like_a_tip(self):
        amounts=np.array([0,5,0,3,2,0])
        np.testing.assert_array_equal(cap_observations(amounts,30),amounts)
        capped=cap_observations(amounts,9)
        self.assertEqual(np.maximum(1,capped).sum(),9)
        self.assertTrue(np.all((capped>0)==(amounts>0)))
        self.assertTrue(np.all(capped<=amounts))
        fall=release_falloff(np.array([0.,.65,1.]),101)
        np.testing.assert_array_equal(fall[0],np.ones(101))
        self.assertLess(fall[1,:66].max(),.05)
        self.assertAlmostEqual(fall[1,-1],1.)
        self.assertTrue(np.all(np.diff(fall,axis=1)>=-1.e-8))
        self.assertLess(fall[2].max(),.05)

    def test_group_optical_depth_depends_on_actual_followers(self):
        p=np.zeros((2,33,3))
        p[:,:,0]=np.linspace(0,36,33)
        p[1,:,2]=20.
        g=SimpleNamespace(points=p,observed=np.array([1,26]))
        data=SimpleNamespace(ids=np.r_[0,np.ones(26,int)],radius=np.full((27,33),.000038))
        ids,depth=tuft_opacity(g,data)
        np.testing.assert_array_equal(ids,[0,1])
        self.assertGreater(depth[1,14],depth[0,14]+.16)
        self.assertGreater(depth[1,11],depth[1,-1])



class PackedStrandTests(unittest.TestCase):
    def test_native_moving_centres_match_an_independent_segment_test(self):
        vertices=np.array([[-10.,-10.,0.],[10.,-10.,0.],[0.,10.,0.]])
        tri=np.array([[0,1,2]])
        links=np.zeros((4,4,4),'H')
        links[:,0]=[0,16384,16384,32767]
        links[:,1]=[0,8192,8192,16384]
        base=np.zeros((4,4,3))
        base[:,0]=follow(tri,vertices,links[:,0])
        base[:,:,2]=[0.,1.,1.4,.7]
        base[1,2,2]=-.25
        base[2,3,2]=-.25
        wave=np.zeros_like(base)
        wave[:,2:]=[.65,.21,.53]
        wave[3,-1]=[1.,-.74,-.45]
        wind=np.array([.25,.25,1.42])
        offset=np.array([[.15,.12,.02],[.2,-.12,.03],[-.21,.12,.08]])
        obj=PosedStrands(tri,base,links,wave,wind)
        for drive in ([0.,0.,0.],[.44,-.24,.15],[-1.62,0.,0.],[0.,.76,.64]):
            surf=Surface(vertices+offset,tri)
            expected=base+follow(tri,offset,links)+(wave@drive)[...,None]*wind
            contact=surf.trace(expected)
            hits,roots=obj.trace(surf,offset,drive)
            np.testing.assert_array_equal(hits>=0,(contact>=0).any(1))
            np.testing.assert_allclose(roots,follow(tri,vertices+offset,links[:,0]),atol=1.e-5)
        with self.assertRaises(ValueError):obj.trace(surf,offset[:1],[0.,0.,0.])
        links[0,2,0]=1
        with self.assertRaises(ValueError):PosedStrands(tri,base,links,wave,wind)

    def test_binary_provenance_size_weights_flags_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            pins=np.array([[0,65535,0,0],[0,65535,0,0],[1,15200,30000,20335]],'<u2')
            pins.tofile(d/'roots.bin')
            traits=np.array([[.31,.04,.027,2],[.76,.04,.02,0]],'<f4')
            tex=np.zeros((2,3,4),'<u2')
            tex[:,0,3]=32768
            data=d/'strands.bin'
            def write(tone=None):
                pigment=b'' if tone is None else np.asarray(tone,'<f4').tobytes()
                data.write_bytes(traits.tobytes()+pigment+tex.tobytes()+pins[1:].tobytes())
                return dict(anchors=dict(guides=1,strands=2,sha256=digest(d/'roots.bin')),
                            strands=dict(format=1 if tone is None else 2,points=3,links=2,origin=[0.,0.,0.],observed=1,
                                         step=[.00001]*3,wind=[.023,.003,-.004],
                                         bytes=data.stat().st_size,sha256=digest(data)))
            profile=write()
            _,_,_,links=decode(d,profile)
            np.testing.assert_array_equal(links[:,0],pins[1:])
            data.write_bytes(data.read_bytes()[:-3])
            with self.assertRaises(ValueError):verify_files(d,profile)
            _,_,decoded,updated=decode(d,write([-.1,.85]))
            np.testing.assert_array_equal(decoded,tex)
            np.testing.assert_array_equal(updated,links)
            for value in (0.,-1.1,1.1,float('nan')):
                with self.assertRaisesRegex(ValueError,'pigment'):decode(d,write([value,.3]))
            tex[0,0,3]|=1
            with self.assertRaises(ValueError):decode(d,write())
            tex[0,0,3]=32768
            traits[0,3]=0
            with self.assertRaises(ValueError):decode(d,write())
            traits[0,3]=2
            pins[1,1]=0
            with self.assertRaises(ValueError):decode(d,write())
