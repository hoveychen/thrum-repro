import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
import restraint,fit_capture
class Restraint(unittest.TestCase):
    def folder(self,**recipe):
        d=Path(self.tmp.name);(d/'recipe.json').write_text(json.dumps(recipe));return d
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
    def test_default_subjects_keep_original_briefs(self):
        d=self.folder(name='x')
        for k,text in fit_capture.STUDIES.items():self.assertEqual(restraint.study(d,k,text),text)
        self.assertEqual(restraint.action(d,'stretch','original'),'original')
    def test_restrained_briefs_cover_every_study_with_a_limit(self):
        d=self.folder(expressionRange='restrained')
        self.assertEqual(set(restraint.STUDIES),set(fit_capture.STUDIES))
        for k in fit_capture.STUDIES:
            text=restraint.study(d,k,'original')
            self.assertNotIn('original',text)
            self.assertIn(f'at most {restraint.LIMITS[k]} mm' if restraint.LIMITS[k] else 'full contact',text)
        self.assertIn('at most 22 mm',restraint.action(d,'stretch','original'))
if __name__=='__main__':unittest.main()
