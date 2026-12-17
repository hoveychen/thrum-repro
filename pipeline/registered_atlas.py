"""Make an optional UV proposal from the six existing calibrated cameras.

Run after angles has collected the camera photos and side normals. No cloud
request, extrapolated detail, synthesized marks or texture edits. Keep the
original chart wherever the cameras cannot see enough of the surface.
"""
import argparse
import os
import numpy as np
from PIL import Image
from banana import ROOT, publish, sha
from base import unit, ramp
from capture_set import BASE_ANGLES, BASE_NORMALS, roster
from conform import conform
from raster import read, raster, interp
from skincam import prep, Camera
from transfer_skin import tone


def inputs(d):
    src=d/'scan'
    return [d/k for k in ('front.png','normal.png','mask.png','target.glb',
                             'front.points.json','sculpt.points.json')]+[
        src/'template.png',*(src/(k+'.png') for k in (*BASE_ANGLES,*BASE_NORMALS)),
        *(src/(k+'-mask.png') for k in BASE_ANGLES if (src/(k+'-mask.png')).is_file())]


def build(name, install=False):
    d=ROOT/'sources'/name
    dst=d/'scan/directUV.png' if install else ROOT/'.cache'/name/'registered-atlas-v2.png'
    if install and (dst.exists() or dst.with_suffix('.json').exists()):
        raise FileExistsError('Keep the original proposal. Use a separate capture for a replacement.')
    if not install and dst.exists():
        raise FileExistsError(f'Preview already exists at {dst}')
    hashes={p.name:sha(p) for p in inputs(d)}
    fit=conform(name,prior=True)
    meshes=prep(fit)
    colour=tone(fit)
    cameras=[Camera(fit,k,meshes,'scan',colour) for k in BASE_ANGLES]
    guide=read(d/'scan/template.png')
    if guide.shape!=(3072,3072,3):raise ValueError('Expected the original 3072 head chart')
    n=len(guide)
    p,uv,ns,_,_,tri,_=meshes[0].frame()
    h,b,_=raster(np.c_[uv*[n,-n]+[-.5,n-.5],np.ones(len(uv))],tri,n)
    out=guide.copy()
    supported=0
    blended=0.
    for start in range(0,n,72):
        r=slice(start,start+72)
        ok=h[r]>=0
        if not ok.any():continue
        hit=h[r][ok]
        bar=b[r][ok]
        pos=interp(p,tri,hit,bar).astype('f')
        normals=unit(interp(ns,tri,hit,bar)).astype('f')
        total=np.zeros((len(hit),1),'f')
        acc=np.zeros_like(pos)
        for cam in cameras:
            w,c,_,_=cam.evaluate(pos,normals)
            w=w[:,None]
            # Guard against the white background and bright collar pixels.
            w*=ramp(253.,218.,c.min(axis=1))[:,None]
            acc+=w*c
            total+=w
        rgb=acc/np.maximum(total,.000001)
        strength=ramp(.004,.23,total)
        supported+=int((strength>.5).sum())
        # A registered side camera can see across the lid or into the mouth.
        # Keep the original in the entire expression region and on the ear
        # chart. The final bake has dedicated support for those features.
        x,y,z=pos.T
        y=y-fit.eye_y
        central=ramp(.65,.39,abs(x))*ramp(.82,.46,y)*ramp(-1.22,-.95,y)
        central*=ramp(fit.eye_z-.57,fit.eye_z-.28,z)
        ear=ramp(.50,.615,abs(x))*ramp(.925,.568,z)*ramp(-.72,-.486,y)*ramp(.33,.145,y)
        strength*=(1.-np.maximum(central,ear))[:,None]
        blended+=float(strength.sum())
        prior=guide[r][ok].astype('f')
        out[r][ok]=np.rint(prior+strength*(rgb-prior)).clip(0,255).astype('uint8')
    coverage=supported/max(1,int((h>=0).sum()))
    if coverage<.5:
        raise ValueError(f'Low camera coverage ({coverage:.1%}). Inspect registration.')
    if hashes!={p.name:sha(p) for p in inputs(d)}:
        raise ValueError('Input changed during atlas projection')
    print(name,'UV camera coverage',round(coverage,4),flush=True)
    publish(dst,Image.fromarray(out),dict(source='local',method='registered-project-v2',
                                         inputs=hashes,cameraCoverage=coverage,
                                         transferFraction=blended/max(1,int((h>=0).sum()))))
    return dst


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--install',action='store_true',help='Supply a missing proposal in scan/directUV.png')
    args=parser.parse_args()
    os.environ['THRUM_OFFLINE']='1'
    for name in roster(args.names):
        build(name,args.install)
