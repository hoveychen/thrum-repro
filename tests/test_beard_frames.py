"""An asynchronously buffered small groom must preserve exact frame order."""
from pathlib import Path
import sys
import json
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'pipeline'),str(ROOT/'scripts')]
from glb import Document
from mesh import Mesh
from check_beard_runtime import buffers
from capture_set import digest


class FrameStream(unittest.TestCase):
    def test_partial_groom_keeps_every_transmitted_pose(self):
        # A face with one moving triangle. Each set of positions fits
        # under the pipe watermark and several frames can be queued.
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            z=np.zeros(3)
            joints={'Neck':(z,z,None),'Head':(z,z,'Neck'),
                    'EyeLeft':(np.array([.03,0.,0.]),z,'Head'),
                    'EyeRight':(np.array([-.03,0.,0.]),z,'Head')}
            doc=Document(joints,0.,1.,'Test')
            doc.material('Skin',[1.,1.,1.])
            p=np.array([[0.,0.,0.],[.01,0.,0.],[0.,.01,0.]])
            tri=np.array([[0,1,2]])
            w=np.tile([0.,1.,0.,0.],(3,1))
            delta=np.tile([0.,0.,.004],(3,1))
            doc.mesh(Mesh('Face',p,tri,100.*p[:,:2],tri,'Skin',w,{'browInnerUp':delta}))
            doc.write(out/'lod0.glb')
            n=240
            row=np.array([0,.25,.5,1,0,1,.1,.4,.06,65.,52.,39.],'<f4')
            np.tile(row,(n,1)).tofile(out/'beard.bin')
            assets={k:digest(out/k) for k in ('lod0.glb','beard.bin')}
            meta=dict(ipd=.0625,pupilSpanMm=62.5,eye=z.tolist(),resources=assets,
                      beard=dict(file='beard.bin',mesh=assets['lod0.glb'],sha256=assets['beard.bin'],
                                 format=2,count=n))
            (out/'asset.json').write_text(json.dumps(meta))
            weights=np.linspace(0.,1.,96)
            frames=[dict(controls={'browInnerUp':t},motion=None) for t in weights]
            read=[]
            for header,edges in buffers(out,frames):
                self.assertEqual(header['count'],n)
                read.append(edges[:,0,:,2].mean(1))
            np.testing.assert_allclose(read,np.tile(4.*weights[:,None],(1,n)),atol=.00001)
