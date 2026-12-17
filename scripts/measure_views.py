"""Compare unlit albedos on matching skin patches in both 47 degree views.

Measures local image contrast and median colour. The two obliques were not
sent to either Tripo job. They are generated from the first mesh as a guide
and were used in the combined bake. They are not photographic ground truth.
"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np
from plate import ROOT,Image,plate
sys.path.insert(0,str(ROOT/'pipeline'))
from skincam import ANGLES, Camera, N, conform, prep, project
from transfer_skin import tone
from raster import read, raster, sample, interp

SOURCES={'first':'scan/tripo-first.jpg','tripo':'scan/retexture.jpg',
         'combined':'maps/skin.jpg'}
def summarize(img,mask):
    # A band-pass suppresses broad pigment gradients, large shadows and pixel-scale JPEG noise.
    gray=cv2.cvtColor(img.astype('f'),cv2.COLOR_RGB2GRAY)
    lo=cv2.GaussianBlur(gray,(0,0),2.8)
    hi=cv2.GaussianBlur(gray,(0,0),.9)
    contrast=(hi[mask]-lo[mask])/np.maximum(24,lo[mask])
    lab=cv2.cvtColor(img[mask,None].astype('f')/255,cv2.COLOR_RGB2LAB)[:,0]
    return dict(bandRmsPct=round(100*float(np.sqrt(np.mean(contrast**2))),4),
                medianLab=np.median(lab,axis=0).astype(float).round(2).tolist())

def compare(fit,meshes,key,folder):
    cam=Camera(fit,key,meshes,'scan',tone(fit))
    pos,uv,normals,_,_,f,_=meshes[0].frame()
    q,b,z=raster(project(pos,cam.cam),f,N)
    ok=(q>=0)&(z>=cam.depth-.002)
    tri,bar=q[ok],b[ok]
    x,y,d=interp(pos,f,tri,bar).T
    x=x*np.sign(ANGLES[key])
    y=y-fit.eye_y
    front=(interp(normals,f,tri,bar)@cam.dir)>.68
    # Fixed local coordinates in the fitted head. Keep clear of the lips,
    # brow, nose, eyelids, pinna, neck transition and silhouette.
    face=front&(d>fit.eye_z-.43)
    patches={'cheek':face&(x>.26)&(x<.55)&(y<-.22)&(y>-.5),
             'jaw':face&(x>.337)&(x<.526)&(y<-.53)&(y>-.79),
             'temple':front&(x>.33)&(x<.64)&(y>.29)&(y<.56)&(d>fit.eye_z-.55)}
    coords=interp(uv,f,tri,bar)*[1,-1]+[0,1]
    row,col=np.nonzero(ok)
    xy=np.column_stack([col,row])+cam.flow[ok]
    safe=sample(cam.margin,xy)>22
    imgs={}
    for title,src in SOURCES.items():
        albedo=read(fit.d/src)
        img=np.zeros((N,N,3),'B')
        img[ok]=sample(albedo,coords*albedo.shape[0]-.5)
        imgs[title]=img
    ref=np.zeros_like(img)
    ref[ok]=sample(read(fit.d/'scan'/(key+'.png')),xy)
    imgs['reference']=ref
    results={}
    for region,idx in patches.items():
        mask=np.zeros((N,N),'uint8')
        mask[ok]=idx&safe
        inner=cv2.erode(mask,np.ones((23,23),'uint8')).astype(bool)
        if inner.sum()<768:
            raise RuntimeError(f'{key} {region} too small to compare')
        rr,cc=np.nonzero(inner)
        r=slice(rr.min()-12,rr.max()+13)
        c=slice(cc.min()-12,cc.max()+13)
        stats={k:summarize(a[r,c],inner[r,c]) for k,a in imgs.items()}
        for k in SOURCES:
            e=np.subtract(stats[k]['medianLab'],stats['reference']['medianLab'])
            stats[k]['medianColorDistance']=round(float(np.linalg.norm(e)),2)
        results[region]={'pixels':int(inner.sum()),'maps':stats}
        if region=='cheek' and folder:
            cx,cy=int(np.median(cc)),int(np.median(rr))
            for k,im in imgs.items():
                patch=im[cy-146:cy+146,cx-146:cx+146]
                Image.fromarray(patch).save(folder/f'{fit.d.name}-{key}-{k}.png')
    return results

def main():
    from capture_set import bundled_roster
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='*',default=bundled_roster(ROOT))
    a.add_argument('--out',type=Path,default=ROOT/'exports/checks/views.json')
    a.add_argument('--plate',type=Path)
    opt=a.parse_args()
    folder=ROOT/'.cache/oblique-check' if opt.plate else None
    if folder:folder.mkdir(parents=True,exist_ok=True)
    data={}
    rows=[]
    for name in opt.names:
        fit=conform(name)
        meshes=prep(fit)
        views={k:compare(fit,meshes,k,folder) for k in ('obliqueLeft','obliqueRight')}
        stats=[reg['maps'] for v in views.values() for reg in v.values()]
        summary={k:{m:round(float(np.median([s[k][m] for s in stats])),4)
                    for m in ['bandRmsPct','medianColorDistance']} for k in SOURCES}
        summary['reference']={'bandRmsPct':round(float(np.median([s['reference']['bandRmsPct'] for s in stats])),4)}
        data[name]={'medianOfSix':summary,'views':views}
        print(name,summary,flush=True)
        if folder:
            for k in views:
                rows.append([folder/f'{name}-{k}-{src}.png' for src in ('first','tripo','combined','reference')])
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    opt.out.write_text(json.dumps(data,indent=2)+'\n')
    if opt.plate:
        opt.plate.parent.mkdir(parents=True,exist_ok=True)
        plate(opt.plate,rows,['TRIPO   /   FIRST','TRIPO   /   NEW VIEWS','COMBINED','NANO   /   OBLIQUE'],width=292)

if __name__=='__main__':
    main()
