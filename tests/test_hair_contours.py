"""Visible, repeatedly unsupported scalp volume vs intentional fine locks."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from hair_comb import outer_locks
from hair_reconstruction import front


class VisibleBody(unittest.TestCase):
    def setUp(self):
        self.y=np.arange(-65.,66.,.42)
        self.width=90.+.11*self.y
        self.valid=np.ones_like(self.y,bool)

    def test_mask_and_local_contrast_must_agree(self):
        for delta,ok in ((15.,True),(0.,False),(-100.,True)):
            p=np.full((7,21,3),[102.,16.,0.])
            initial=p.copy()
            outer_locks(p,np.ones(len(p),bool),65.,1,self.y,self.width,self.width+delta,self.valid&ok)
            np.testing.assert_array_equal(p,initial)

    def test_one_outlier_is_not_a_body(self):
        for n in (33,65,191):
            p=np.full((6,n,3),[89.,19.,0.])
            p[0,:,0]+=10.
            initial=p.copy()
            outer_locks(p,np.ones(len(p),bool),62.,1,self.y,self.width,self.width,self.valid)
            np.testing.assert_array_equal(p,initial)

    def test_supported_mass_moves_in_projection_preserving_roots_and_wisps(self):
        for sign in (-1,1):
            for z in (-55.,0.,12.):
                p=np.full((7,65,3),[100.*sign,0.,0.])
                p[:,:,1]=np.linspace(30.,7.,65)
                p[:,:,2]=z
                p[:,:,:2]*=(1.-z/1550.)
                p[0,:,0]*=.5
                initial=p.copy()
                count=outer_locks(p,np.arange(len(p))!=1,63.,sign,self.y,self.width,self.width,self.valid)
                self.assertEqual(count,5)
                np.testing.assert_array_equal(p[:2],initial[:2])
                np.testing.assert_array_equal(p[:,0],initial[:,0])
                np.testing.assert_array_equal(p[:,:,1:],initial[:,:,1:])
                moved=sign*front(p)[2:,30:,0]
                self.assertTrue(((90.<moved)&(moved<98.)).all())


if __name__=='__main__':unittest.main()
