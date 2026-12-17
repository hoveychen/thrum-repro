"""An unconstrained jaw translation may be superimposed on a registered vowel."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from pressure import drivers,translation_frames,TRANSLATIONS


class TranslationTest(unittest.TestCase):
    def test_combinations_use_the_public_pose_resolver(self):
        plan=translation_frames(4)
        for base in ('hinge','E','A','laugh','stretch','surprise'):
            for axis in TRANSLATIONS:
                frames=[plan[f'{base}.{axis}.{i}'] for i in range(1,5)]
                self.assertEqual([w[axis] for w in frames],[.25,.5,.75,1.])
                for w in frames:
                    self.assertEqual(drivers(w,w,{base},True),[axis])

    def test_correction_never_moves_the_registered_pose(self):
        w={'__E':1.,'mouthSmileLeft':.72,'jawOpen':.3}
        self.assertEqual(drivers(w,w,{'E'}),['__E'])
        self.assertFalse(drivers(w,w,{'E'},True))
        self.assertFalse(drivers(dict(w,jawRight=.8),w,{'E'},True))
        moving=dict(w,jawRight=.05)
        self.assertEqual(drivers(moving,moving,{'E'},True),['jawRight'])
