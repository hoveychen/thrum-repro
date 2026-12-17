"""Calibrated ear macro studies independent of the textured sculpt.

The upper row shows the two ears from the front quarter, the lower row
in profile. A single sheet keeps skin, exposure and scale consistent.
A blank material on the guide prevents detail from the provisional
texture being copied into a second observation of the same fold.
"""
from pathlib import Path
import argparse, json, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from banana import generate,perception,ROOT
from extract import NORMAL,DEPTH
from base import unit,normals
from raster import raster,interp
from conform import conform,EAR_EDGE,EAR_ROOT,mirror
from auricle import cage,fit_ears

PITCH=1024
ANGLES=(20.,84.)
SIDES=(-1,1)
BRIEF="""Produce one square 2 by 2 sheet of FOUR precise close-up photographic ear scans for the fictional adult in the second image. Replace the untextured grey surface of the first image with photoreal skin. Register to the first image exactly. Copy all FOUR crops and the blank white areas at their current sizes and locations, including the angle of each ear. TOP LEFT and TOP RIGHT show opposite ears seen nearly from the front, BOTTOM LEFT and BOTTOM RIGHT are the matched profiles. Keep every ear's rim, attachment, size and lobe in the exact place in its cell. Reveal natural inner relief on the smooth grey surface. Give each ear ONE uninterrupted rolled outer helix, a branching inner fold, a small real tragus and a soft lobe. The adjoining temple and hairless scalp must smoothly join the ear, clean skin across its attachment without any doubled outline. Reproduce the person's pigmentation, individual skin pores, age and short stubble where visible. The same neutral exposure in all four, sharp cross polarised macro photography, broad diffuse illumination, restrained contact shading, unretouched lifelike skin. No jewellery, no long hairs, no edges between cells, no lines, frames, graphics or text."""


def origin(fit,side):
    ids=np.r_[EAR_EDGE,EAR_ROOT]
    if side<0:ids=mirror()[ids]
    p=(fit.v[ids]-[0.,fit.eye_y,fit.eye_z])*100.
    center=np.median(p,axis=0)
    center[1]=.5*(p[:,1].min()+p[:,1].max())
    return center,np.ptp(p[:,1])


def matrix(side,angle):
    a=side*np.deg2rad(angle)
    return np.array([[np.cos(a),0.,-np.sin(a)],[0.,-1.,0.],
                     [np.sin(a),0.,np.cos(a)]])


def patch(xyz,center,r,span,size):
    return (xyz-center)@r.T*[size/span,size/span,1.]+[.5*size-.5,.5*size-.5,0.]


def guide(name,folder=None):
    if not re.fullmatch('[a-z][a-z0-9_-]*',name):raise ValueError(name)
    dst=folder or ROOT/'sources'/name/'scan'
    dst.mkdir(parents=True,exist_ok=True)
    file=dst/'clay-ears.jpg'
    if file.exists() and (dst/'clay-ears.json').exists():return file
    fit=conform(name,prior=True)
    fit_ears(fit)
    v,tri=cage(fit)
    p=(v-[0.,fit.eye_y,fit.eye_z])*100.
    ns=normals(v,tri)
    span=max(75.,1.32*max(origin(fit,side)[1] for side in SIDES))
    log=dict(widthMm=span,sides=list(SIDES),angles=list(ANGLES),tiles=[])
    rows=[]
    for angle in ANGLES:
        row=[]
        for side in SIDES:
            r=matrix(side,angle)
            centre,_=origin(fit,side)
            xyz=patch(p,centre,r,span,PITCH)
            hit,bar,_=raster(xyz,tri,PITCH)
            canvas=np.full((PITCH,PITCH,3),255,'B')
            ok=hit>=0
            n=unit(interp(ns@r.T,tri,hit[ok],bar[ok]))
            shade=112.+59.*(n@unit(np.array([.32*side,-.66,.88])))+31.*n[:,2]
            canvas[ok]=shade[:,None].clip(25,221)
            row.append(canvas)
            log['tiles'].append(dict(side=side,angle=angle,centerMm=centre.tolist()))
        rows.append(np.hstack(row))
    Image.fromarray(np.vstack(rows)).save(file,quality=98,subsampling=0)
    (dst/'clay-ears.json').write_text(json.dumps(log,indent=2)+'\n')
    return file


def capture(name,folder=None,guide_only=False):
    plate=guide(name,folder)
    if guide_only:return
    photo=generate(plate.parent/'ears.png',BRIEF,[plate,ROOT/'sources'/name/'front.png'],size='4K')
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(perception,plate.parent/'ears-normal.png',NORMAL,photo)
        b=pool.submit(perception,plate.parent/'ears-depth.png',DEPTH,photo)
        a.result();b.result()


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('names',nargs='+')
    args.add_argument('--out',type=Path,help='Stage studies outside the published inputs in OUT/<subject>/scan')
    args.add_argument('--guide-only',action='store_true',help='Render clay locally without contacting the provider')
    opt=args.parse_args()
    for name in opt.names:
        capture(name,opt.out/name/'scan' if opt.out else None,opt.guide_only)
