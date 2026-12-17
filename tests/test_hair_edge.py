"""Separate changes to the opaque body from changes to the stray hairs."""
from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'pipeline'),str(ROOT/'scripts')]
from capture_set import digest
from compare_edges import verify_light
from hair_edge import measure,residual,source,transects
from hair_fringe import edge_lift,settle


class EdgeTest(unittest.TestCase):
    def test_surface_comb_respects_locked_locks_fine_hairs_and_roots(self):
        import hair_comb
        path=np.zeros((3,41,3))
        path[:,:,0]=np.linspace(-30.,30.,41)
        path[:,:,1]=3.*np.sin(np.linspace(0.,3.*np.pi,41))
        start=path.copy()
        field=np.zeros((256,256,2),'f')
        field[:,:,0]=1.
        source=(field,np.zeros(field.shape[:2],'f'),1.,None)
        with patch.object(hair_comb,'photo',return_value=source):
            hair_comb.fit(SimpleNamespace(ipd=64.),path,np.array([True,False,False]),
                          np.array([False,True,False]),{})
        np.testing.assert_array_equal(path[:2],start[:2])
        np.testing.assert_array_equal(path[:,0],start[:,0])
        self.assertLess(np.std(np.diff(path[2,10:,1])),np.std(np.diff(start[2,10:,1])))

    def test_fairing_keeps_endpoints_and_softens_elbows(self):
        from hair_comb import fair
        p=np.zeros((1,21,3))
        p[0,:,1]=np.arange(21)
        p[0,10,0]=3.
        q=fair(p)
        np.testing.assert_array_equal(q[:,[0,-1]],p[:,[0,-1]])
        self.assertLess(np.max(np.abs(np.diff(q,n=2,axis=1))),1.)

    def setUp(self):
        # 2 pixels per canonical millimetre. Clear margin on both sides.
        self.eyes=np.array([[313.,242.],[447.,242.]])
        self.base=np.full((492,760),224,np.uint8)
        self.mask=np.zeros_like(self.base)
        self.base[:,168:592]=46
        self.mask[:,168:592]=1

    def test_loose_hairs_and_solid_width_are_independent(self):
        base=transects(self.base,self.eyes,-1,self.mask)
        self.assertAlmostEqual(base['contrast'],0.)
        image=self.base.copy()
        image[:,151:153]=126
        image[:,158:160]=97
        trial=transects(image,self.eyes,-1,self.mask)
        self.assertGreater(trial['contrast'],.075)
        self.assertGreater(trial['reach'],.05)
        self.assertGreaterEqual(trial['runs'],2.)
        self.assertEqual(transects(image,self.eyes,1,self.mask),base)
        reference=transects(self.base,self.eyes,-1,self.mask,contour=True)
        wisps=transects(image,self.eyes,-1,self.mask,contour=True)
        self.assertLess(residual(reference,wisps)['errors'][0]['maeMm'],.5)
        image[:,158:168]=46
        wider=transects(image,self.eyes,-1,self.mask,contour=True)
        self.assertAlmostEqual(residual(reference,wider)['errors'][0]['biasMm'],5.,delta=.35)

    def test_require_visible_background_and_registered_hair(self):
        for gray in (self.base//2,np.full_like(self.base,164)):
            self.assertIsNone(transects(gray,self.eyes,-1))
        self.assertIsNone(transects(self.base,self.eyes,1,self.mask*0))
        self.assertIsNone(transects(self.base[:,:598],self.eyes,1))
        self.assertIsNotNone(transects(self.base[:,:598],self.eyes,-1))
        for eyes in (self.eyes[::-1],self.eyes*.3,self.eyes*np.nan):
            self.assertIsNone(transects(self.base,eyes,1))

    def test_comparison_requires_shared_support(self):
        row=transects(self.base,self.eyes,-1,contour=True)
        y,x,ok=row
        self.assertIsNone(residual(row,None))
        self.assertIsNone(residual(row,(y,x,ok&(y<0)),(y,x,ok&(y>0))))
        with self.assertRaises(ValueError):residual(row,(y+1,x,ok))

    def test_no_invented_mask_and_no_stale_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            self.assertEqual(source(d),{})
            png=d/'concept.png'
            cv2.imwrite(str(png),self.base)
            mask=np.stack((self.mask*255,self.mask*0,self.mask*255),2)
            cv2.imwrite(str(d/'hairmask.png'),mask)
            self.assertEqual(source(d),{})
            pts=np.zeros((478,3))
            pts[[468,473],:2]=self.eyes
            png.with_suffix('.points.json').write_text(json.dumps(dict(sha256=digest(png),points=pts.tolist())))
            self.assertGreater(source(d)['left']['rows'],200)
            wrong=d/'small.png'
            cv2.imwrite(str(wrong),self.base[:100])
            with self.assertRaisesRegex(ValueError,'bare view'):measure(wrong,png)
            cv2.imwrite(str(png),self.base//2)
            with self.assertRaisesRegex(ValueError,'Changed portrait'):source(d)

    def test_compare_raw_alpha_before_using_a_composite(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            raw=d/'0-all.png'
            light=d/'0-all-light.png'
            Image.new('RGBA',(8,8),(255,100,10,0)).save(raw)
            Image.new('RGB',(8,8),'#edebe6').save(light)
            self.assertEqual(verify_light(raw,digest(raw)),light)
            with self.assertRaisesRegex(ValueError,'Foreground'):verify_light(raw,'old')
            Image.new('RGB',(8,8),'#ffffff').save(light)
            with self.assertRaisesRegex(ValueError,'composite'):verify_light(raw,digest(raw))

    def test_absence_of_observations_and_gathered_hair_leave_curves_alone(self):
        for stats in ({},dict(sideDensity=[1],gatheredRegions=[1])):
            s=SimpleNamespace(volume=SimpleNamespace(stats=stats))
            self.assertEqual(len(edge_lift(s,None,None,None,None)),0)

    def test_settle_preserves_roots_and_measured_locks(self):
        s=SimpleNamespace(ipd=67.,source=None)
        p=np.zeros((48,65,3))
        p[:,:,0]=118.
        p[:,:,1]=np.linspace(-2.,2.,65)
        fixed=np.arange(len(p))<6
        fine=np.arange(len(p))>=42
        y=np.arange(-65.,82.,.42)
        raw={'right':(y,np.full_like(y,110.),np.ones(len(y),bool))}
        before=p.copy()
        with patch('hair_fringe.source',return_value=raw):settle(s,p,fixed,fine,{})
        np.testing.assert_array_equal(p[fixed|fine],before[fixed|fine])
        np.testing.assert_array_equal(p[:,:2],before[:,:2])
        self.assertLess(p[12,-1,0],113.)
        self.assertGreaterEqual(p[:,:,0].min(),106.)
