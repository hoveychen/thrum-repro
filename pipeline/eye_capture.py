"""Calibrated periocular close-ups for ocular material and lash fitting."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
import json,sys
from banana import generate,ROOT
from oral_capture import reference

from capture_set import local_plate_ready,save_plate
from capture_set import EYE_POSES as POSES
SIDES=('Right','Left')
PROMPT="""Reconstruct this exact photographic contact sheet of one fictional adult in exceptionally fine natural high resolution. 4K macro study for a character artist. The image is a precise two column, three row grid. Preserve all six single-eye crops edge to edge, each in its exact location and original framing. Left and right eyes have different details. Top row eyes open and relaxed, middle row smiling eyes with raised lower lids and compressed creases, bottom row completely shut. Preserve the subject's exact eyelid contours, gaze, iris colour and pupil size, eyebrow silhouette, age, scars and freckles. Resolve the real subtle pores, individual fine eyebrow hairs, tapered eyelashes rising in irregular little clusters, faint vessels on the sclera, the narrow lower waterline and fine folded eyelid skin. Keep a single eyelash line on the closed eyes. Soft even cross-polarised studio illumination, honest pigmentation without white glare on the skin. No change of light direction or colour. No retouching, makeup, labels, borders or text."""

def prepare(d):
    folder=d/'performance'
    folder.mkdir(exist_ok=True,parents=True)
    sheet=Image.new('RGB',(2048,2048))
    data={}
    span=json.loads((d/'recipe.json').read_text()).get('pupilSpanMm',62.5)
    for row,key in enumerate(POSES):
        file=reference(d,key)
        xy=np.array(json.loads(file.with_suffix('.points.json').read_text())['points'])[:,:2]
        pitch=np.linalg.norm(xy[473]-xy[468])/span
        with Image.open(file) as im:
            for column,side in enumerate(SIDES):
                p=xy[468+column*5] if key!='blink' else xy[[33,133] if not column else [263,362]].mean(0)
                c=p+np.array([2.35*(2*column-1),-2.95])*pitch
                w=58.*pitch
                box=np.rint([*(c-[w*.5,w/3]),*(c+[w*.5,w/3])]).astype(int)
                cell=[column*1024,row*2048//3,(column+1)*1024,(row+1)*2048//3]
                crop=im.crop(box).convert('RGB').resize((1024,cell[3]-cell[1]),Image.Resampling.LANCZOS)
                sheet.paste(crop,tuple(cell[:2]))
                data[key+side]=dict(box=box.tolist(),cell=cell,pose=key,side=side)
    plate=folder/'eyes.png'
    save_plate(plate,sheet,data)
    return plate

def capture(name,prepare_only=False):
    d=ROOT/'sources'/name
    path=d/'performance'/'eye-detail.png'
    plate=d/'performance'/'eyes.png'
    if not local_plate_ready(plate):prepare(d)
    if path.exists():return path
    if prepare_only:return plate
    return generate(path,PROMPT,[plate],size='4K')

if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda name:capture(name,'--prepare' in sys.argv),
                      [name for name in sys.argv[1:] if not name.startswith('--')]))
