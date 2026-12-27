import json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from cameras import framing
class EyeDepth(unittest.TestCase):
    def frame(self,record,**cfg):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);(d/'scan').mkdir()
            (d/'scan/cameras.json').write_text(json.dumps(dict(version=1,originMm=[0,-20,-66],widthMm=292,pupilSpanMm=62.5,**record)))
            return framing(SimpleNamespace(d=d,cfg=cfg))[1]*100
    def test_saved_cameras_stay_put_without_an_offset(self):
        np.testing.assert_allclose(self.frame({}),[0,-20,-66])
    def test_moving_the_corneal_plane_forward_moves_saved_origins_back(self):
        np.testing.assert_allclose(self.frame({},eyeDepthMm=5.),[0,-20,-71])
    def test_cameras_saved_with_the_offset_are_not_shifted_twice(self):
        np.testing.assert_allclose(self.frame(dict(eyeDepthMm=5.),eyeDepthMm=5.),[0,-20,-66])
if __name__=='__main__':unittest.main()
