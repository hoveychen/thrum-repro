"""An existing exposure remains tied to its measured head and camera."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
import hair_growth as growth
import scalp_reference as ref
from capture_set import digest
from workflow import write,read
from vault_mesh import SCALP_BUDGET


class EdgeLift(unittest.TestCase):
    def setUp(self):
        self.uv=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.],[.5,0.]])
        self.tri=np.array([[0,4,3],[4,1,2],[4,2,3]])
        self.v=np.c_[4.*self.uv,[0.,0.,0.,0.,.26]]
        self.old=self.v[:4]+[[.18,.05,0.],[.05,0.,.09],[0.,0.,0.],[0.,0.,0.]]

    def test_exact_controls_and_original_midpoint_relief(self):
        target=self.v.copy()
        match=ref.transport(self.old,self.v/1.003,self.tri,self.uv,4,1.003)
        np.testing.assert_allclose(match[:4],self.old)
        np.testing.assert_allclose(match[4],self.old[:2].mean(0)+[0.,0.,.26])
        np.testing.assert_array_equal(self.v,target)

    def test_reject_other_head_missing_edge_and_unrelated_uv(self):
        wrong=self.uv.copy()
        wrong[-1]+=[.065,.08]
        for old,tri,uv in ((self.old+6.,self.tri,self.uv),(self.old,self.tri,wrong),
                           (self.old,np.array([[0,1,2]]),self.uv)):
            with self.assertRaises(ValueError):ref.transport(old,self.v,tri,uv,4,1.)


class Receipt(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d=d=Path(tmp.name)/'sources'/'example'
        self.face=Path(tmp.name)/'exports/example/face.glb'
        self.face.parent.mkdir(parents=True)
        self.face.touch()
        self.study=d/'hair'
        self.study.mkdir(parents=True)
        for f in ['concept.png','front.png','target.glb','front.points.json',
                  'hair/scalp-base.png','hair/scalp-buzz.png','hair/scalp-mask.png']:
            (d/f).write_bytes(f.encode())
        base,_,buzz,_,mask,_=growth.required(d)
        write(base.with_suffix('.json'),dict(sha256=digest(base),order=growth.VIEWS,offsetMm=[0.]*3,
                                               widthMm=240.,geometry='fixed'))
        write(buzz.with_suffix('.json'),dict(sha256=digest(buzz),
              inputs={base.name:digest(base),'concept.png':digest(d/'concept.png')}))
        write(mask.with_suffix('.json'),dict(sha256=digest(mask),inputs={buzz.name:digest(buzz)}))
        self.uv=np.array([[0.,0.],[1.,0.],[0.,1.]])
        self.v=np.c_[self.uv*.002,np.zeros(3)]
        self.original=self.v.copy()
        self.faces=np.array([[0,1,2]])
        self.enterContext(patch('hair_growth.camera',return_value=(np.zeros(3),np.zeros(3),240.)))
        self.enterContext(patch('scalp_reference.canonical',return_value=(self.uv,3)))
        def meshes(face,names,neutral):
            self.assertTrue(neutral)
            return [(k,(self.v,self.faces,None)) for k in names]
        for module in (growth,ref):
            self.enterContext(patch.object(module,'parse',side_effect=meshes))
        self.stamp('fixed')
        self.file=self.study/ref.FILE

    def stamp(self,name):
        write(self.face.with_suffix('.json'),dict(scalpRegistration=dict(
            geometry=growth.geometry(self.face),reference=name,referenceBudget=SCALP_BUDGET,method='vault-v4')))

    def refit(self):
        ref.preserve(self.d,self.face)
        self.v[0,2]=.00015
        self.stamp('new')

    def test_exact_registration_is_a_no_op_and_refit_only_changes_lookup(self):
        files=growth.required(self.d)
        before=list(map(digest,files))
        self.assertEqual(ref.files(self.d,self.face),files)
        self.assertIsNone(ref.lookup(self.d,self.face))
        self.assertFalse(self.file.exists())
        self.refit()
        calibration=digest(self.file)
        ref.preserve(self.d,self.face)
        self.assertEqual(calibration,digest(self.file))
        with self.assertRaises(ValueError):growth.validate(self.d,self.face)
        self.assertEqual(ref.files(self.d,self.face),files+[self.file])
        result,record=ref.lookup(self.d,self.face)
        np.testing.assert_allclose(result,self.original*1000.)
        self.assertEqual(record['reference'],calibration)
        self.assertEqual(record['displacementMm'][-1],.15)
        self.assertEqual(before,list(map(digest,files)))
        self.assertEqual(self.v[0,2],.00015)

    def test_historical_and_current_registrations_both_required(self):
        self.refit()
        self.v[1,2]=.000002
        with self.assertRaises(ValueError):ref.files(self.d,self.face)
        self.stamp('current')
        self.file.unlink()
        with self.assertRaises(ValueError):ref.files(self.d,self.face)
        with self.assertRaises(ValueError):ref.preserve(self.d,self.face)
        self.assertFalse(self.file.exists())

    def test_changed_input_or_receipt_never_transfers(self):
        self.refit()
        for p in [self.d/'target.glb',self.d/'front.png',self.d/'front.points.json',
                  self.d/'concept.png',*growth.required(self.d)]:
            with self.subTest(p=p.name):
                data=p.read_bytes()
                p.write_bytes(data+b' ')
                with self.assertRaises(ValueError):ref.files(self.d,self.face)
                p.write_bytes(data)
        base=self.study/'scalp-base.json'
        for change in (dict(order=growth.VIEWS[::-1]),dict(offsetMm=[0.,0.,1.]),
                       dict(widthMm=245.),dict(geometry='foreign')):
            with self.assertRaises(ValueError):ref.original(self.d,dict(read(base),**change))

    def test_reject_inconsistent_sculpt_before_archiving(self):
        write(self.face.parent/'hair/hair.json',dict(inputs={'sources/example/target.glb':'other'}))
        with self.assertRaises(ValueError):ref.preserve(self.d,self.face)
        self.assertFalse(self.file.exists())

    def test_detect_changes_to_archived_surface_and_calibration(self):
        self.refit()
        with np.load(self.file,allow_pickle=False) as archive:record=dict(archive)
        changed=record['Face'].copy()
        changed[0,0]+=1
        info=json.loads(str(record['info']))
        info['reference']='stale'
        for edit in ({'Face':changed},{'info':json.dumps(info)}):
            np.savez_compressed(self.file,**(record|edit))
            with self.assertRaises(ValueError):ref.files(self.d,self.face)


if __name__=='__main__':unittest.main()
