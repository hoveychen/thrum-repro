"""Motion support and local fold correction are independent of capture tier."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from surface_guard import loading_controls,fair_nose


class NasalControls(unittest.TestCase):
    def test_influence_instead_of_control_name(self):
        static=np.zeros((4,3))
        moved=static.copy()
        moved[0,0]=.01
        far=static.copy()
        far[2,0]=.01
        controls=dict(mouthPressRight=moved,mouthDimpleLeft=moved,mouthDimpleRight=moved,
                      browInnerUp=far,noseSneerLeft=static,__full=moved)
        result=loading_controls(controls,np.array([0,1]))
        self.assertEqual(len(result),4)
        self.assertEqual(result[-1][1],dict(mouthDimpleLeft=1.,mouthDimpleRight=1.))
        self.assertEqual([k for k,_ in result[:-1]],list(controls)[:3])
        self.assertFalse(loading_controls(controls,np.array([1,3])))

    def test_fairing_survives_a_blend_without_pushing_an_unloaded_face(self):
        import json
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        # A moving alar triangle crosses a second patch. The private
        # action is already well clear at the endpoint. The public
        # control also participates in poses between the two extremes.
        p=np.array([[-2.,-2.,0.],[2.,-2.,0.],[0.,2.,0.],
                    [-.4,-.5,1.],[.4,-.5,1.],[0.,.5,1.]])
        t=np.arange(6).reshape(2,3)
        press=np.zeros_like(p)
        press[3,2]=-1.32
        release=np.zeros_like(p)
        release[3:,2]=1.
        actions={'release':{'mouthPressRight':.65,'__release':1.}}
        with tempfile.TemporaryDirectory() as d,patch('articulation.pose_weights',return_value=actions):
            fit=SimpleNamespace(cache=Path(d),eye_y=0.,eye_z=0.,
                studies={'neutral':{'landmarks':np.zeros((478,3))}})
            for factor in (.4,1.):
                shapes=dict(mouthPressRight=press*factor*.01,__release=release*.01)
                mesh=SimpleNamespace(v=p*.01,f=t,shapes=shapes)
                fair_nose(fit,mesh)
                diff=json.loads((fit.cache/'nasal-contacts.json').read_text())
                np.testing.assert_array_equal(mesh.v,p*.01)
                np.testing.assert_array_equal(shapes['__release'],release*.01)
                if factor<1:
                    self.assertFalse(diff)
                    np.testing.assert_array_equal(shapes['mouthPressRight'],press*factor*.01)
                else:
                    self.assertEqual(diff['mouthPressRight']['remainingVertices'],0)
                    for a in np.linspace(0,1,25):
                        z=p[:,2]+100*((1.-.35*a)*shapes['mouthPressRight'][:,2]+
                                      a*a*shapes['__release'][:,2])
                        self.assertGreater(z[3:].min(),z[:3].max())
