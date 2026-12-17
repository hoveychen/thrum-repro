"""Export camera-aligned float depth and normals and compare them to the published rig.

This read-only inspection step uses the fitted depth scale, axis and camera.
It never calls the image provider. More positive Z is nearer the camera.
"""
import argparse,json,os,sys,tempfile
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from plate import plate,ROOT
sys.path.insert(0,str(ROOT/'pipeline'))
from base import unit
from capture_set import digest,roster,CAMERAS
from conform import conform
from exported import parse
from field_basis import calibrated
from multifit import N,Observation,depth_axis
from raster import read,raster,interp
from review import fingerprint
from workflow import write


def encoding(rgb,frame,valid):
    """Apply the same sign and low-frequency yaw checks as the surface bake."""
    n=rgb.astype('f')/127.5-1.
    n[:,:,0]*=-1.
    length=np.linalg.norm(n,axis=2)
    keep=valid&(length>.35)&(length<1.6)
    result=np.full_like(n,np.nan)
    result[keep]=unit(frame(n[keep]))
    return result


def view_fields(fit,public,meta,key):
    d=fit.d
    src=d if key=='front' else d/'scan'
    path=lambda layer:src/((layer if key=='front' else key+'-'+layer)+'.png')
    photo=src/(key+'.png')
    report=fit.identity['registration']['final'][key]
    if 'depthAffine' not in report or 'normalSign' not in report:
        raise ValueError(f'No paired surface estimates for {d.name}/{key}')
    camera=Observation(fit,key)
    raw=read(path('depth'))
    h,w=raw.shape[:2]
    normals=read(path('normal'))
    with Image.open(photo) as original:
        if w!=h or normals.shape!=raw.shape or original.size!=(w,h):
            raise ValueError('Different camera resolutions')
    support=cv2.resize(camera.mask,(w,h),interpolation=cv2.INTER_NEAREST)>0
    if path('mask').is_file():support&=read(path('mask')).max(2)>144
    a,b,confidence=report['depthAffine']
    # Keep the requested palette distance separate from the fitted head.
    # Black is zero and white is infinity in the provider prompt.
    distance=-depth_axis(raw)
    distance[~support|(raw.max(2)<8)|(raw.min(2)>247)]=np.nan
    z=np.float32(b)-distance*np.float32(a)
    if confidence<=0:z[:]=np.nan
    normal=encoding(normals,lambda n:calibrated(fit,key,n),support)
    data=json.loads((public/'fitting/index.json').read_text())
    model=public/'lod0.glb'
    if data['glb']!=digest(model):raise ValueError('Fitting metadata belongs to a different head')
    v,t,n=dict(parse(model,('Face',),neutral=True))['Face']
    p=((v-meta['eye'])*(data['ipd']/meta['ipd'])+data['eyePosition'])*.01+[0,fit.eye_y,fit.eye_z]
    proj=camera.project(p)
    proj[:,:2]=(proj[:,:2]+.5)*(w/N)-.5
    hit,bary,depth=raster(proj,t,w)
    depth=(depth*100).astype('f')
    mask=hit>=0
    depth[~mask]=np.nan
    geometry=np.full_like(normal,np.nan)
    geometry[mask]=unit(interp(n,t,hit[mask],bary[mask])@camera.r.T)
    common=mask&np.isfinite(z)&np.isfinite(normal[:,:,0])
    dz=z-depth
    agreement=confidence/(1.+(dz/4.4)**2)
    agreement[~common]=0.
    # Measure only a solid intersection and avoid grazing rays at the outline.
    selected=cv2.erode(common.astype('B'),np.ones((7,7),'B')).astype(bool)&(geometry[:,:,2]>.38)
    if not selected.any():raise ValueError('No reliable pixels in the projected overlap')
    alignment=(normal[selected]*geometry[selected]).sum(1)
    deg=np.rad2deg(np.arccos(np.clip(alignment,-1,1)))
    layers=dict(depthMeters=distance,depthMm=z,normal=normal,meshDepthMm=depth,meshNormal=geometry,
                overlap=common,depthAgreement=agreement.astype('f'))
    sources=[photo,path('normal'),path('depth'),path('mask')]
    record=dict(subject=d.name,camera=key,units='model millimetres',
                axes='camera X right, Y up, Z toward viewer, raster rows top to bottom',
                zero='registered camera origin',source='single-image estimates calibrated to the sculpt',
                depthMeters='Estimated distance in the requested colour scale, positive away from camera. Uncalibrated.',
                depthMm='Fitted depth toward camera. For depthAffine [a,b,confidence], depthMm = b - a * depthMeters.',
                normal='Unit camera normals after axis and bias calibration against the head',
                missing='NaN outside support',depthAffine=report['depthAffine'],
                depthAgreement='global confidence times 1 / (1 + (depth residual in mm / 4.4)^2), zero outside overlap',
                inputs={p.name:digest(p) for p in sources if p.exists()},lod0=data['glb'],
                pixelsPerMm=float(w/N*camera.px),width=w,height=h,
                comparisonPixels=int(selected.sum()),overlapPixels=int(common.sum()),
                medianDepthDifferenceMm=float(np.median(abs(dz[selected]))),
                medianNormalDifferenceDeg=float(np.median(deg)))
    return layers,record,photo


def save(out,layers,report,photo):
    out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage=Path(tmp)
        path=stage/'fields.npz'
        np.savez_compressed(path,**layers)
        with np.load(path,allow_pickle=False) as readback:
            for name,array in layers.items():
                if not np.array_equal(array,readback[name],equal_nan=True):
                    raise ValueError('Inexact field readback '+name)
        report['file']=path.name
        report['sha256']=digest(path)
        lo,hi=np.nanpercentile(layers['meshDepthMm'],[1,99])
        charts=[photo]
        for key in ('depthMm','meshDepthMm','normal','meshNormal'):
            a=layers[key]
            rgb=np.repeat(((a-lo)*255/(hi-lo))[:,:,None],3,axis=2) if a.ndim==2 else (a+1)*127.5
            rgb=np.where(np.isfinite(rgb),rgb,np.float32([26,30,34]))
            charts.append(stage/(key+'.png'))
            Image.fromarray(rgb.clip(0,255).astype('B')).save(charts[-1])
        plate(stage/'comparison.jpg',[charts],['NEUTRAL','DEPTH ESTIMATE','MESH DEPTH','NORMAL ESTIMATE','MESH NORMALS'],width=440)
        write(stage/'fields.json',report)
        for name in ('fields.npz','comparison.jpg','fields.json'):
            (stage/name).replace(out/name)


def run(subject,keys,out):
    public=ROOT/'web/public/characters'/subject
    meta=json.loads((public/'asset.json').read_text())
    fit=conform(subject)
    if not fit.identity or meta.get('captureDigest')!=fingerprint(fit.d)[0]:
        raise ValueError('Rebuild with the current observations before exporting fields')
    for key in keys:
        layers,report,photo=view_fields(fit,public,meta,key)
        save(out/subject/key,layers,report,photo)
        print(subject,key,report['overlapPixels'],'common pixels',round(report['medianDepthDifferenceMm'],3),'mm')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--views',choices=['front',*CAMERAS],nargs='+',default=['front'])
    parser.add_argument('--out',type=Path,default=ROOT/'exports/fields')
    args=parser.parse_args()
    os.environ['THRUM_OFFLINE']='1'
    for who in roster(args.names):run(who,args.views,args.out.resolve())
