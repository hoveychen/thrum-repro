"""Visualise which skin texels are reached as projection cameras are added.

This diagnostic runs the colour pass on a smaller grid and deliberately
leaves unseen texels blue. The production bake handles the remaining gaps
with other registered UV sources, seam repair and border padding.
"""
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from base import unit,ROOT
from raster import read,raster,interp,sample
from cameras import camera_matrix,project

PASSES={'front':('face',),'angle':('obliqueLeft','obliqueRight'),
        'side':('west','east'),'rear':('back','above','crown')}
MISSING=np.array([65,88,106],dtype='f')


def capture(fit,mesh,cameras,n=1280):
    path=fit.d/'scan'/'coverage'
    path.mkdir(exist_ok=True,parents=True)
    by_name={c.key:c for c in cameras}
    pos,uv,norm,_,_,tri,_=mesh.frame()
    pos,norm=pos.astype('f'),norm.astype('f')
    hit,b,_=raster(np.c_[uv*[n,-n]+[-.5,n-.5],np.ones(len(uv))],tri,n)
    valid=hit>=0
    accumulated={k:np.full((n,n,3),[28,36,43],dtype='B') for k in PASSES}
    for i in range(0,n,80):
        r=slice(i,i+80)
        ok=valid[r]
        if not ok.any():continue
        h=hit[r][ok]
        bar=b[r][ok]
        point=interp(pos,tri,h,bar)
        normal=unit(interp(norm,tri,h,bar))
        total=np.zeros(len(h),'f')
        color=np.zeros_like(point)
        for key,names in PASSES.items():
            for cam in names:
                if cam not in by_name:continue
                w,rgb,_normal,_bands=by_name[cam].evaluate(point,normal)
                total+=w
                color+=w[:,None]*rgb
            seen=total>.00025
            chart=np.full_like(color,MISSING)
            chart[seen]=color[seen]/total[seen,None]
            accumulated[key][r][ok]=np.clip(chart,0,255).astype('B')
    for key,chart in accumulated.items():
        Image.fromarray(chart).save(path/(key+'.jpg'),quality=96,subsampling=0)
    return path


def render(fit,mesh,path,n=640):
    """Fixed oblique-to-profile orientation to make the missing area visible."""
    pos,uv,norm,_,_,tri,_=mesh.frame()
    cam=camera_matrix(fit,95,n)
    xy=project(pos,cam,n)
    xy[:,1]+=n*.043
    hit,b,_=raster(xy,tri,n)
    ok=hit>=0
    p=interp(uv,tri,hit[ok],b[ok])
    N=unit(interp(norm,tri,hit[ok],b[ok]))@cam[0].T
    # Use one faint shape cue on all stages for readability. No paint,
    # extras, hair, lighting direction or geometry change between steps.
    factor=(.735+.265*np.clip(N@np.float32([-.28,.416,.91]),0.,1.))[:,None]
    for key in [*PASSES,'final']:
        file=fit.d/'maps/skin.jpg' if key=='final' else path/(key+'.jpg')
        chart=read(file)
        pixel=(p*[1.,-1.]+[0.,1.])*len(chart)-.5
        image=np.full((n,n,3),[31,39,45],dtype='B')
        image[ok]=np.clip(sample(chart,pixel)*factor,0,255).astype('B')
        Image.fromarray(image).save(path/('view-'+key+'.jpg'),quality=96,subsampling=0)


def study(name):
    from transfer_skin import tone,sources
    from skincam import Camera,prep,conform,ANGLES
    fit=conform(name)
    meshes=prep(fit)
    color=tone(fit)
    cameras=[Camera(fit,k,meshes,'scan',color) for k in sources(fit)]
    path=capture(fit,meshes[0],cameras)
    render(fit,meshes[0],path)
    print(path,flush=True)

if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:study(name)
