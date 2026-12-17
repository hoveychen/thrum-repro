"""Save a private, head-local scan for direct visual registration checks."""
from pathlib import Path
import argparse, sys
import cv2
import numpy as np
from tempfile import TemporaryDirectory
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from base import unit
from glb import Document
from hair import config
from hair_fit import Scalp
from hair_volume import load, registration
from capture_set import roster


def study(s,v,f,u,rgb,path):
    doc=Document(None,0,1,'Study')
    with TemporaryDirectory() as tmp:
        tex=Path(tmp)/'hair.jpg'
        cv2.imwrite(str(tex),rgb,[cv2.IMWRITE_JPEG_QUALITY,97])
        doc.material('Study',[1.,1.,1.],.74,{'base':tex},double=True)
    pos=(v*.001+s.eye-s.head).astype('f')
    a,b,c=v[f].transpose(1,0,2)
    raw=np.cross(b-a,c-a)
    vertex=np.zeros_like(v)
    for i in range(3):
        np.add.at(vertex,f[:,i],raw)
    attr=dict(POSITION=doc.acc(pos,True), NORMAL=doc.acc(unit(vertex)), TEXCOORD_0=doc.acc(u))
    prim=dict(attributes=attr,indices=doc.acc(f.ravel().astype('I')),material=0)
    doc.g['nodes'][0]['mesh']=doc.add('meshes',dict(name='Study',primitives=[prim]))
    doc.write(path)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--out',type=Path,default=ROOT/'.cache/scan')
    a.add_argument('--raw',action='store_true')
    o=a.parse_args()
    for name in roster(o.names):
        d=ROOT/'sources'/name
        s=Scalp(d,ROOT/'exports'/name/'face.glb',{**config(d),'volume':False})
        v,f,u,rgb=load(d/'hair/volume.glb')
        v,f,stats=registration(s,d,v,f,u,rgb)
        print(name,stats,flush=True)
        if not o.raw:
            from hair_reconstruction import register
            v,f,measure=register(s,d,v,f,u,rgb)
            print(name,measure,flush=True)
        study(s,v,f,u,rgb,o.out/(name+'.glb'))
