"""A fallback skin strip is neither a registered beard nor a shirt."""
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from facial_growth import fixture
from neck_plate import Collar,conflict,unsuitable,PITCH,WIDTH,ordinate,vertical_support


class NeckPlateTest(unittest.TestCase):
    def setUp(self):
        self.zone=dict(focus=.68,span=.26,scale=1.,mid=.5,missing=False)
        self.tone=np.array([158.,123.,102.])
        self.plate=np.full((452,452,3),self.tone,'B')

    def test_uniform_plate_keeps_every_sample_and_missing_is_safe(self):
        for missing in (False,True):
            collar=Collar()
            plate=collar.plate(self.plate,{**self.zone,'missing':missing},self.tone,True)
            np.testing.assert_array_equal(plate[:,:,:3],self.plate)
            self.assertFalse(plate[:,:,3].any())
            self.assertEqual(collar.grain is None,missing)

    def test_compression_follows_the_actual_visible_strip_and_mapping(self):
        for key,width in WIDTH.items():
            zone={**self.zone,'span':.85*width}
            d=np.array([-3.,0.,3.])*width
            v=ordinate(zone,key,d)
            np.testing.assert_allclose(vertical_support(zone,key,v),[0.,1.,0.])
            # The centre can also be unusable when only a sliver of
            # bare neck fits into the plate.
            zone['span']=.12*width
            self.assertFalse(vertical_support(zone,key,ordinate(zone,key,d)).any())

    def test_reject_bright_dark_and_matched_brightness_clothing(self):
        for pixel in ((245,246,237),(57,37,32),(94,127,201)):
            with self.subTest(pixel=pixel):
                image=self.plate.copy()
                image[343:]=pixel
                plate=Collar().plate(image,self.zone,self.tone)
                np.testing.assert_array_equal(plate[100:286,:,:3],self.plate[100:286])
                np.testing.assert_allclose(plate[373:,:,:3],self.plate[373:],atol=2.)
                self.assertEqual(int(plate[373:,:,3].min()),255)

    def test_repeated_fibres_in_plate_at_two_pitches(self):
        for kind in ('goatee','silver'):
            for scale in (1.,1.61):
                with self.subTest(kind=kind,scale=scale):
                    rgb,_,truth=fixture(kind,scale=scale)
                    roi=np.s_[340:530,240:470]
                    mask=unsuitable(rgb,[168,141,124],scale*PITCH)
                    if scale!=1.:mask=cv2.resize(mask,truth.shape[::-1])
                    self.assertGreater(float(mask[roi][truth[roi]].mean()),.88)

    def test_falling_strands_rejected_only_where_displaced(self):
        rgb,_,truth=fixture('goatee')
        q=np.indices(truth.shape)[::-1].transpose(1,2,0)[350:538:2,137:560:2].reshape(-1,2)
        y,x=q.T[::-1]
        valid=np.ones(truth.shape,bool)
        prior=np.full((len(q),3),[166.,141.,124.])
        reject=conflict(rgb,valid,PITCH,q,prior)
        inner=truth[y,x]&(abs(x-360)<66)&(abs(y-436)<33)
        self.assertGreater(float(reject[inner].mean()),.85)
        self.assertFalse(reject[abs(x-360)>153].any())
        # The same fibres and colour on the neck itself are valid, even
        # under an exposure change between cameras.
        local=cv2.GaussianBlur(rgb.astype('f'),(0,0),1.3*PITCH)[y,x]
        agree=conflict(rgb,valid,PITCH,q,local*.81)
        self.assertLess(float(agree.max()),1.e-5)

    def test_smooth_shadow_cast_on_the_neck_has_no_repeating_ridges(self):
        photo=self.plate.copy()
        photo[:270]=photo[:270]*.43
        q=np.indices(photo.shape[:2])[::-1].transpose(1,2,0)[100:365:2,55:330:2].reshape(-1,2)
        r=conflict(photo,np.ones(photo.shape[:2],bool),PITCH,q,self.plate[q[:,1],q[:,0]])
        self.assertFalse(r.any())

    def test_microdetail_is_fixed_in_space_across_an_arbitrary_uv_cut(self):
        collar=Collar()
        rng=np.random.default_rng(42)
        patch=self.plate+rng.normal(0.,2.,self.plate.shape[:2])[...,None]
        collar.plate(patch.astype('B'),self.zone,self.tone,True)
        p=rng.normal(size=(120,3))
        n=np.tile([0.,-1.,0.],(len(p),1))
        colour=np.full((len(p),4),[166.,141.,124.,255.],'f')
        a=collar.colour(colour,p,n)
        i=rng.permutation(len(p))
        b=collar.colour(colour[i],p[i],n[i])
        np.testing.assert_array_equal(a[i],b)
        self.assertGreater(float(a[:,0].std()),.2)
        colour[:,3]=0.
        np.testing.assert_array_equal(collar.colour(colour,p,n),colour[:,:3])
