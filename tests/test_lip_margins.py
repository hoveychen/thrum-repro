import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from observations import profile_curve,without_specks


class LipMargins(unittest.TestCase):
    def lip(self):
        mask=np.zeros((300,400),bool)
        mask[80:120,40:360]=True
        return mask

    def test_a_stray_pixel_below_the_lip_does_not_move_the_margin(self):
        mask=self.lip()
        x=np.arange(60,340)
        clean=profile_curve(mask,x,False)
        mask[190:193,200:203]=True
        self.assertGreater(np.ptp(profile_curve(mask,x,False)),10)
        np.testing.assert_allclose(profile_curve(without_specks(mask),x,False),clean)

    def test_a_split_lip_keeps_both_parts(self):
        mask=self.lip()
        mask[:,195:205]=False
        np.testing.assert_array_equal(without_specks(mask),mask)

    def test_an_empty_or_whole_label_is_unchanged(self):
        for mask in (np.zeros((20,20),bool),self.lip()):
            np.testing.assert_array_equal(without_specks(mask),mask)


if __name__=='__main__':
    unittest.main()
