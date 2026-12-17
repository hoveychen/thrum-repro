"""An empty jaw or unrelated crease cannot generate a full beard."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from beard import bind,evidence


class BeardTest(unittest.TestCase):
    def test_attachment_clearance_and_replay(self):
        y,x=np.indices((120,120))
        mask=(x>10)&(x<110)&(y>10)&(y<110)&(abs(x-60)>20)
        data=dict(origin=np.zeros(2),axes=np.eye(2),weight=mask.astype(float),
                  flow=np.zeros((120,120,2)),margin=abs(x-60)/4.5,
                  rgb=np.full((120,120,3),67),moustache=y<60,report={'active':True})
        pos=np.array([[0.,0.,0.],[120.,0.,0.],[0.,120.,0.],[120.,120.,0.]])
        tri=np.array([[0,1,2],[2,1,3]])
        def run():return bind(data,pos,tri,pos[:,:2])
        rows=run()
        self.assertGreater(len(rows),200)
        np.testing.assert_array_equal(rows,run())
        s=pos[tri[rows[:,0].astype(int)]]
        a,b,c=s.transpose(1,0,2)
        point=a+(b-a)*rows[:,1:2]+(c-a)*rows[:,2:3]
        self.assertTrue(np.all(abs(point[:,0]-60)/4.5-rows[:,5]>1.6))
        self.assertTrue(np.allclose(np.linalg.norm(rows[:,3:5],axis=1),1.))
        data['report']['active']=False
        self.assertEqual(len(run()),0)

    def test_incomplete_landmarks_rejected(self):
        with self.assertRaises(ValueError):
            evidence(np.zeros((40,40,3),'B'),np.zeros((20,2)))



class GrowthTest(unittest.TestCase):
    def test_registered_shine_cannot_supply_stubble_missing_in_the_source(self):
        from facial_growth import fixture
        # A non-integral change of pitch makes the variance of a
        # reconstructed highlight depend on the interpolation phase.
        for scale in (.89,1.089,1.37):
            with self.subTest(scale=scale):
                for kind in ('glare','stubble'):
                    rgb,points,truth=fixture(kind,43892872,.602,scale)
                    d=evidence(rgb,points)
                    mask=d['weight']>.14
                    if kind=='glare':
                        self.assertFalse(d['report']['active'])
                        self.assertFalse(mask.any())
                    else:
                        self.assertTrue(d['report']['active'])
                        self.assertGreater((truth&mask).sum()/truth.sum(),.5)
                        self.assertFalse(d['length'].any())

    def test_auxiliary_density_cannot_promote_a_small_patch_to_a_long_beard(self):
        from beard_surface import length_support
        x=np.arange(80)
        d=dict(length=np.where((x>39)|(x==2),1.,0.),
               weight=np.where(x<8,1.,.02))
        self.assertEqual(length_support(d,x<40),0.)
        self.assertEqual(length_support(d,x>=40),1.)
        self.assertEqual(length_support(d,x<0),0.)
        d['length'][:40]=.38
        self.assertAlmostEqual(length_support(d,x<40),.38)

    def test_skin_reflection_uses_independent_data_channels_at_distance(self):
        import tempfile,io
        from PIL import Image
        from glb import Document
        from beard_material import Material
        chart=np.zeros((80,80,5),'f')
        chart[20:60,20:60,3]=1.
        layer=Material(chart,80)
        orm=np.broadcast_to(np.array([182,237,0],'B'),(80,80,3)).copy()
        a=layer.pack(orm)
        np.testing.assert_array_equal(a[:,:,:3],orm)
        self.assertEqual(a[35,35,3],0)
        self.assertEqual(a[4,4,3],255)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'orm.png'
            Image.fromarray(a).save(path)
            for lod in (0,1,2):
                doc=Document(None,0.,1.,'test',lod)
                doc.material('Skin',[1.]*3,1.,dict(orm=path))
                packed=np.asarray(Image.open(io.BytesIO(doc.data)))
                self.assertEqual(packed.shape,(80>>lod,80>>lod,4))
                np.testing.assert_array_equal(packed[:,:,:3],orm[::2**lod,::2**lod])
                self.assertLess(packed[40>>lod,40>>lod,3],2)
        layer.weight[:]=0.
        self.assertIs(layer.pack(orm),orm)

    def test_isolated_growth_and_pale_ridges_keep_their_footprint(self):
        from facial_growth import fixture
        for kind in ('moustache','goatee','patch','sideburn','silver','pale','two-tone','full'):
            with self.subTest(kind=kind):
                rgb,points,truth=fixture(kind)
                data=evidence(rgb,points)
                self.assertTrue(data['report']['active'])
                active=data['weight']>.14
                self.assertGreater((truth&active).sum()/truth.sum(),.53)
                self.assertGreater((truth&active).sum()/active.sum(),.7)
                self.assertFalse((active&(data['margin']<=2.8)).any())

    def test_shadow_pores_grain_and_isolated_creases_are_not_growth(self):
        from facial_growth import fixture
        for kind in ('bare','cast-shadow','crease','freckles','stipple','glare','stray'):
            with self.subTest(kind=kind):
                rgb,points,_=fixture(kind)
                data=evidence(rgb,points)
                self.assertFalse(data['report']['active'])
                self.assertFalse(data['weight'].any())

    def test_short_strokes_add_only_local_stubble(self):
        from facial_growth import fixture
        rgb,points,truth=fixture('stubble')
        data=evidence(rgb,points)
        active=data['weight']>.14
        self.assertTrue(data['report']['active'])
        self.assertGreater((truth&active).sum()/truth.sum(),.53)
        self.assertGreater((truth&active).sum()/active.sum(),.9)
        self.assertFalse((active&(data['margin']<=2.8)).any())
        self.assertEqual(data['length'].max(),0.)
        self.assertLessEqual(data['weight'].max(),.40001)
        v=np.array([[0.,0.,0.],[720.,0.,0.],[0.,580.,0.],[720.,580.,0.]])
        t=np.array([[0,1,2],[2,1,3]])
        rows=bind(data,v,t,v[:,:2])
        self.assertGreater(len(rows),100)
        self.assertLessEqual(rows[:,5].max(),1.02)

    def test_no_short_extrapolation_without_a_reference_cheek(self):
        from facial_growth import fixture
        from beard_signal import texture
        rgb,p,_=fixture('stubble')
        data=evidence(rgb,p)
        safe=data['safe']
        for region in (np.zeros_like(safe),safe):
            other=texture(data['rgb'],safe,region,data['exposure'],floor=data['report']['noise'])
            self.assertFalse(other['weight'].any())
            self.assertFalse(other['components'])

    def test_linear_light_and_dark_strokes_have_distinct_colour(self):
        from facial_growth import fixture
        rgb,points,mask=fixture('two-tone')
        data=evidence(rgb,points)
        pos=np.array([[0.,0.,0.],[720.,0.,0.],[0.,580.,0.],[720.,580.,0.]])
        tri=np.array([[0,1,2],[2,1,3]])
        rows=bind(data,pos,tri,pos[:,:2])
        a,b,c=pos[tri[rows[:,0].astype(int)]].transpose(1,0,2)
        roots=a+(b-a)*rows[:,1:2]+(c-a)*rows[:,2:3]
        mean=rows[:,9:].mean(1)
        self.assertGreater(np.median(mean[roots[:,0]>381])-np.median(mean[roots[:,0]<318]),45.)
