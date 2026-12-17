"""A stable attachment can still cut through an adjacent fold."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from beard_motion import inspect, ribbons, trim
from swept import contacts
from beard_motion import (verified_motion,verified_runtime,tracks,viewer_sequence,
                          schedule_id,viewer_id,PARTS,ROOT_SKIP_MM)


class MotionTest(unittest.TestCase):
    def test_smile_sweep_uses_the_viewer_performance(self):
        for expressive in (False,True):
            seq=viewer_sequence('smile',expressive)
            resolved=viewer_sequence('smile',expressive,resolved=True)
            self.assertEqual(len(seq),len(resolved))
            self.assertEqual(len(seq),127)
            self.assertTrue(all(f['motion'] is not None for f in seq))
            self.assertEqual(seq[0],seq[-1])
            self.assertGreater(max(p.get('__gentle',0.) for p in resolved),.8)
            self.assertLess(max(p.get('__full',0.) for p in resolved),.6)

    def test_eased_and_coarser_transitions_keep_their_corrections(self):
        from beard_motion import fitting_tracks
        paths=fitting_tracks(True)
        mix=paths['viewer.mix']
        self.assertEqual(len(mix),len(viewer_sequence('mix')))
        self.assertTrue(any('__lining_E' in p for p in mix))
        self.assertFalse(any('viewer.turn' in k for k in paths))
        for key,seq in paths.items():
            if not key.startswith('pose.'):continue
            coarse=paths['coarse.'+key]
            self.assertEqual(coarse[0],seq[0])
            self.assertEqual(coarse[-1],seq[-1])
            self.assertEqual(coarse[1],seq[2])

    def test_symmetric_stretch_has_no_spin_in_any_triangle_frame(self):
        from beard_motion import rest_frame
        p=np.array([[.3,.1,0.],[8.,1.,0.],[5.,7.,0.]])
        stretch=np.array([[1.1,.37,0.],[.37,.78,0.],[0.,0.,1.]])
        rotate=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
        hair=np.array([[0,.25,.25,.8,.6,3.,.1,.2,.11,51,61,44]])
        for i in range(3):
            tri=np.roll(np.arange(3),i)[None]
            def relative(q,version):
                edges=ribbons(q,tri,hair,rest_frame(p,tri,hair,version))[0]
                return edges-edges[0].mean(0)
            before=relative(p,1)
            self.assertIsNone(rest_frame(p,tri,hair,1))
            np.testing.assert_allclose(relative(p,2),before,atol=1.e-10)
            self.assertGreater(np.max(abs(relative(p@stretch,1)-before)),.1)
            for transform in (stretch,rotate,stretch@rotate):
                r=np.eye(3) if transform is stretch else rotate
                np.testing.assert_allclose(relative(p@transform+2.,2),before@r,atol=1.e-10)
        with self.assertRaises(ValueError):rest_frame(p*0.,tri,hair,2)
        with self.assertRaises(ValueError):rest_frame(p,tri,hair,3)

    def test_grouped_parallel_partition_with_tail(self):
        rng=np.random.default_rng(132)
        # 6,005 queries enter the parallel branch and leave a short group.
        n=6012
        start=rng.normal(size=(n,1,3))*2.
        vertices=(start+rng.normal(size=(n,3,3))*.22).reshape(-1,3)
        tri=np.arange(n*3).reshape(-1,3)
        # Cross the first static face with the very last query.
        vertices[:3]=[[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]]
        vertices[-3:]=vertices[:3]*.1+[0.,0.,-.5]
        t=np.linspace(0,1,13)[:,None,None]
        p=vertices+t*rng.normal(size=vertices.shape)*.4
        p[:,:3]=vertices[:3]
        p[:,-3:]=vertices[-3:]+t*[0.,0.,1.]
        intervals=np.column_stack((np.arange(12),np.arange(1,13)))
        args=p,tri,intervals,7,.01
        plain=contacts(*args)
        self.assertTrue(plain[:,-1].any())
        self.assertFalse(plain[0,-1])
        for _ in range(2):np.testing.assert_array_equal(plain,contacts(*args,tree=True))

    def test_approval_is_tied_to_the_exact_rig_and_motion(self):
        info=dict(subject={},beard=dict(format=2,mesh='head',sha256='hair',count=107))
        paths=tracks()
        common=dict(format=2,mesh='head',sha256='hair',parts=list(PARTS),roots=107,
                    rootSkipMm=ROOT_SKIP_MM,contacts=0,flaggedRoots=0)
        sets={k:dict(samples=len(seq),intervals=max(1,len(seq)-1),
                     contacts=0,flagged=0,worst=0) for k,seq in paths.items()}
        n=sum(p['intervals'] for p in sets.values())
        motion=dict(**common,intervals=n,shaftIntervals=107*n,schedule=schedule_id(paths),
                    marginMm=0.,paths=sets)
        verified_motion(motion,info)
        for bad in (dict(mesh='other'),dict(sha256='changed'),dict(schedule='old'),dict(contacts=1),
                    dict(format=1),dict(paths={}),dict(parts=['Face']),dict(shaftIntervals=n)):
            with self.assertRaises(ValueError):verified_motion({**motion,**bad},info)
        sets['neutral']['worst']=1
        with self.assertRaises(ValueError):verified_motion(motion,info)
        seq=viewer_sequence('mix')
        f=len(seq)
        runtime=dict(**common,mode='mix',schedule=schedule_id(seq),viewer=viewer_id(),frames=f,
                     contactsByInterval=[0]*(f-1),rootComparisons=107*f,vertexComparisons=107*f*8,
                     shaftIntervals=107*(f-1),maxRootSlipMm=.00002,maxBufferErrorMm=0.,
                     maxLengthChangeMm=.00005,maxStepDegrees=16.)
        verified_runtime(runtime,info)
        for bad in (dict(format=1),dict(viewer='old'),dict(mesh='stale'),dict(mode='other'),dict(roots=1),
                    dict(contactsByInterval=[]),dict(rootComparisons=1),dict(contacts=1),
                    dict(maxStepDegrees=90.),dict(maxLengthChangeMm=-1.),dict(maxRootSlipMm=.002),
                    dict(maxBufferErrorMm=float('nan'))):
            with self.assertRaises(ValueError):verified_runtime({**runtime,**bad},info)
        for invalid in ({},{'some':[]}):
            with self.assertRaises(ValueError):inspect(None,[10],invalid)

    def test_partition_matches_conservative_sweep(self):
        # Shared vertices, wide transit, coplanar touches, both partitions
        # and a positive gap all take the same narrow phase.
        rng=np.random.default_rng(42)
        points=rng.normal(size=(4,62,3))
        points[:,:9,2]=0
        tri=np.arange(60).reshape(-1,3)
        tri[-1,-1]=1
        intervals=[[0,0],[0,2],[2,3],[3,1],[1,1]]
        for split in (1,5,12,19):
            for gap in (0.,.03):
                args=points,tri,intervals,split,gap
                np.testing.assert_array_equal(contacts(*args),contacts(*args,tree=True))
        with self.assertRaises(ValueError):contacts(points,tri,intervals,tree=True)

    def test_moving_shaft_and_tip_between_clear_keys(self):
        class Fold:
            parts=['Face']
            pos=np.array([[0.,0.,0.],[8.,0.,0.],[0.,8.,0.],
                          [3.,1.,-.1],[5.,1.,-.1],[4.,1.,1.]])
            tri=face=np.array([[0,1,2],[3,4,5]])
            def pose(self,weights):
                result=self.pos.copy()
                result[3:,1]+=weights.get('fold',0.)*2.
                return result
        fold=Fold()
        hair=np.array([[0,.25,.25,1,0,3.,0,.1,.11,51,61,44],
                       [0,.25,.25,-1,0,1.,0,.1,.11,51,61,44]])
        edges=ribbons(fold.pos,fold.face,hair)
        np.testing.assert_allclose(edges[:,0].mean(1),[[2,2,0],[2,2,0]])
        self.assertTrue((trim(edges)[:,0,:,2]>0).all())
        sequence=[{},dict(fold=1.)]
        clear,_=inspect(fold,hair,dict(a=sequence[:1],b=sequence[1:]))
        self.assertFalse(clear.any())
        for size in (2,4,17):
            hit,report=inspect(fold,hair,dict(move=sequence,reverse=sequence[::-1]),block=size)
            np.testing.assert_array_equal(hit,[True,False])
            self.assertEqual(report['contacts'],2)

    def test_ribbon_edge_can_touch_while_axis_is_clear(self):
        class Wedge:
            parts=['Face']
            pos=np.array([[0.,0.,0.],[10.,0.,0.],[0.,10.,0.],
                          [2.,2.016,0.],[4.,2.016,0.],[3.,2.016,1.]])
            tri=face=np.array([[0,1,2],[3,4,5]])
            def pose(self,w):return self.pos
        shaft=np.array([[0,.2,.2,1,0,3.,0,.2,.14,42,37,29]])
        self.assertTrue(inspect(Wedge(),shaft,dict(rest=[{}]))[0][0])
        shaft[:,8]=.014
        self.assertFalse(inspect(Wedge(),shaft,dict(rest=[{}]))[0][0])

    def test_intermediate_contact_only_retracts_the_free_end_that_collides(self):
        from unittest.mock import patch
        from beard_motion import condition
        class Fold:
            parts=['Face']
            pos=np.array([[0.,0.,0.],[8.,0.,0.],[0.,8.,0.],
                          [3.8,1.,-.1],[5.,1.,-.1],[4.,1.,1.]])
            tri=face=np.array([[0,1,2],[3,4,5]])
            def pose(self,weights):
                result=self.pos.copy()
                result[3:,1]+=weights.get('fold',0.)*2.
                return result
        fold=Fold()
        data=np.array([[0,.25,.25,1,0,1.3,0,.2,.11,51,61,44,2.,0.,.04,0.],
                       [0,.25,.25,-1,0,1.,0,.2,.11,51,61,44,1.,0.,.04,0.]])
        before=data.copy()
        sequence=dict(test=[{},dict(fold=1.)])
        with patch('beard_motion.fitting_tracks',return_value=sequence):
            final,safety=condition(fold,data)
        self.assertEqual((safety['tipOnly'],safety['shortened'],safety['removed']),(1,1,0))
        np.testing.assert_array_equal(data,before)
        np.testing.assert_array_equal(final[0,:12],data[0,:12])
        np.testing.assert_array_equal(final[0,12:],0.)
        np.testing.assert_array_equal(final[1],data[1])
        self.assertFalse(inspect(fold,final,sequence,version=3,margin=.001)[0].any())
