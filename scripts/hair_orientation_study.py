"""Make a diagnostic of the input directions before projecting onto the fitted volume."""
import sys,argparse
from pathlib import Path
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from hair_orientation import measure,stroke_map
from hair_volume import VIEWS
from capture_set import roster


def run(name,out):
    d=ROOT/'sources'/name/'hair'
    panels=[]
    for key in VIEWS:
        panel=stroke_map(*reorder(measure(d,key)))
        panels.append(cv2.resize(panel,(650,650),interpolation=cv2.INTER_AREA))
    image=np.vstack((np.hstack(panels[:2]),np.hstack(panels[2:])))
    out.mkdir(exist_ok=True,parents=True)
    cv2.imwrite(str(out/(name+'-directions.jpg')),image[:,:,::-1],[1,95])


def reorder(args):
    rgb,mask,field=args
    return rgb,field,mask


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--out',type=Path,default=ROOT/'proof/58-hair/scan')
    o=a.parse_args()
    for name in roster(o.names):
        run(name,o.out)
