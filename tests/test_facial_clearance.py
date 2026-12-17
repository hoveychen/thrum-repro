"""Neutral and moving cut edges have separate failure modes."""
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from base import triangles
from conform import neighbor, fit_margins
from pressure import roll_clearance
from swept import contacts


class LocalClearance(unittest.TestCase):
    def setUp(self):
        quad=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],float)
        self.pos=np.vstack([quad*1.5,quad+[0,0,.2]])
        self.f=np.arange(8).reshape(2,4)
        self.t=triangles(self.f)
        self.W=neighbor(8,self.f)

    def test_mask_requires_both_evidence_and_an_actual_fold(self):
        ids=np.arange(8)
        move=self.pos*0.
        move[4,2]=-.3
        clear=move*.5
        for sign in (-1,1):
            p=self.pos*[sign,1,1]+[3,-1,15]
            for width in (.65,2.1):
                rim=[(ids,np.full(8,width),1.)]
                accepted,record=fit_margins(p,self.f,self.W,clear.copy(),np.ones(8),rim)
                np.testing.assert_array_equal(accepted,clear)
                self.assertFalse(record[0]['reweighted'])
                # The cage intersects, yet Catmull–Clark rounds its
                # single projecting corner clear of the second surface.
                transient=move*.79
                keep,record=fit_margins(p,self.f,self.W,transient.copy(),np.ones(8),rim)
                self.assertGreater(record[0]['proposed'],0)
                self.assertEqual(record[0]['refined'],0)
                np.testing.assert_array_equal(keep,transient)
                safe,report=fit_margins(p,self.f,self.W,move.copy(),np.ones(8),rim)
                self.assertGreater(report[0]['proposed'],0)
                self.assertEqual(report[0]['remaining'],0)
                self.assertFalse(contacts([p,p+safe],self.t,[[0,1]]).any())
                if width<1.:np.testing.assert_array_equal(safe,0.)
                else:self.assertGreater(abs(safe[4,2]),0.)

    def test_roll_relaxes_only_an_intersecting_displacement(self):
        move=self.pos*0.
        move[4,2]=-.3
        good=move*.5
        untouched,result=roll_clearance(self.pos,good,self.t,self.W)
        self.assertIs(untouched,good)
        self.assertEqual(result['steps'],0)
        fixed,result=roll_clearance(self.pos,move,self.t,self.W)
        self.assertGreater(result['before'],0)
        self.assertEqual(result['after'],0)
        self.assertFalse(contacts([self.pos,self.pos+fixed],self.t,[[0,1]]).any())
        np.testing.assert_array_equal(fixed[:4],0.)
        self.assertLess(fixed[4,2],0.)

    def test_intermediate_crossing_is_not_a_valid_stroke(self):
        # Both endpoints clear. A rigid translation cannot be fixed by
        # smoothing the displacement, so leave a visible failure.
        move=self.pos*0.
        move[4:,2]=-.4
        self.assertFalse(contacts([self.pos,self.pos+move],self.t,[[0,0],[1,1]]).any())
        unchanged,result=roll_clearance(self.pos,move,self.t,self.W)
        self.assertIs(unchanged,move)
        self.assertGreater(result['after'],0)

    def test_cornea_inside_a_closed_chord(self):
        from lid_envelope import reserve
        # Both endpoints clear the cornea. Their connecting line does not.
        path=np.array([[-2.,0.,13.18],[2.,0.,13.18]])
        gaze=np.array([0.,0.,1.])
        self.assertTrue((np.linalg.norm(path,axis=1)>13.25).all())
        np.testing.assert_allclose(reserve(path,12.,gaze),.07)
        self.assertLessEqual(max(reserve(path,12.,[1.,0.,0.])),0.)
        self.assertLessEqual(max(reserve(path+[0.,0.,.1],12.,gaze)),0.)

    def test_only_the_two_corners_are_extrema_after_globe_clearance(self):
        from lid_envelope import ordered_lift
        line=np.array([[-12.02,0.,-.1],[-12.,0.,0.],[0.,0.,12.],
                       [12.,0.,0.],[12.003,0.,-.1]])
        amount=np.array([.01,.22,.11,.17,.05])
        for side in (-1,1):
            p=line*[side,1.,1.]
            move=ordered_lift(p,amount,side)
            self.assertTrue((side*np.diff((p+move)[:,0])>0.).all())
            self.assertTrue((np.linalg.norm(p+move,axis=1)>=np.linalg.norm(p,axis=1)+amount-1e-10).all())
            np.testing.assert_array_equal(ordered_lift(p,amount*0.,side),0.)

    def test_normal_volume_cannot_refold_an_earlier_clear_lid(self):
        from lid_envelope import limit_volume
        from types import SimpleNamespace
        mesh=SimpleNamespace(v=self.pos*.01,f=self.f,shapes={})
        ids=np.arange(8).reshape(2,4)
        d=np.zeros((2,4))
        d[1,0]=-.3
        safe=d*.5
        for side in ('Left','Right'):
            def guard(offset):
                return limit_volume(mesh,np.zeros(3),side,ids,'eyeBlink'+side,offset)
            accepted,result=guard(safe)
            self.assertIs(accepted,safe)
            self.assertEqual(result,{})
            change,result=guard(d)
            self.assertGreater(result['newIntervals'],0)
            self.assertLess(abs(change[1,0]),.2)
            self.assertGreater(abs(change[1,0]),0.)
            self.assertEqual(guard(change)[1],{})


if __name__=='__main__':unittest.main()
