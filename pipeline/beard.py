"""Short beard evidence in frontal pupil coordinates, independent of subject metadata."""
import json
import cv2
import numpy as np
from base import ramp
from hair_orientation import line
from beard_signal import texture,PITCH
from raster import read
from beard_surface import bind

LIPS=[61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]
OVAL=[127,234,93,132,58,172,136,150,149,176,148,152,377,400,378,379,365,397,288,361,323,454,356]
NOSE=[98,97,2,326,327,294,278,195,48,64]


def evidence(rgb,points):
    """Require both local fibre contrast and a change relative to adjacent skin."""
    p=np.asarray(points,dtype='f')
    if p.ndim!=2:raise ValueError('Missing landmarks')
    p=p[:,:2]
    if p.shape!=(478,2) or not np.isfinite(p).all():raise ValueError('Invalid landmarks')
    across=(p[473]-p[468])/(62.5*PITCH)
    if across[0]<.35 or abs(across[1])>.25*across[0]:
        raise ValueError('Expected a level frontal capture with resolved pupils')
    axes=np.array([across,[-across[1],across[0]]])
    origin=(p[468]+p[473])*.5-[360,26]@axes
    q=(p-origin)@np.linalg.inv(axes)
    source=(rgb,axes,origin)
    rgb=cv2.warpAffine(rgb,np.c_[axes.T,origin],(720,580),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
    def region(ids):
        mask=np.zeros(rgb.shape[:2],'B')
        cv2.fillPoly(mask,[np.rint(q[ids]).astype('i')],1)
        return mask
    def distance(mask):
        return cv2.distanceTransform(mask,cv2.DIST_L2,5)/PITCH
    margin=distance(1-region(LIPS))
    nose=distance(1-region(NOSE))
    side=distance(region(OVAL))
    y,x=np.indices(margin.shape,dtype='f')
    down=(y-26.)/PITCH
    half=abs(x-360.)/PITCH
    lower=down>np.interp(half,[0,16,24,44,55],[26,28,33,23,11])
    safe=lower&(margin>2.8)&(side>1.3)&(nose>1.65)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    # Estimate local exposure independently on the two cheeks. Broad shadow
    # or dark skin alone must never seed a filament.
    bare=(down>11)&(down<21)&(half>22)&(half<38)&(side>3.)
    def skin(group):
        if not group.any():raise ValueError('No cheek samples')
        return float(np.median(gray[group]))
    ref=np.interp(x,[235,485],[skin(bare&(x<360)),skin(bare&(x>360))]).astype('f')
    field=texture(rgb,safe,bare,ref,source=source)
    weight=field['weight']*ramp(2.8,5.,margin)*ramp(1.3,3.,side)
    moustache=(y<q[13,1])&(abs(x-q[13,0])<28*PITCH)
    chin=(y>q[17,1])&(half<26)
    left=(x<360)&(half>=28)
    right=(x>=360)&(half>=28)
    zones=dict(moustache=moustache,chin=chin,left=left,right=right)
    areas={k:round(float(weight[zone].sum()/PITCH**2),2) for k,zone in zones.items()}
    count=field['components']
    return dict(rgb=rgb,axes=axes,origin=origin,weight=weight,flow=field['flow'],margin=margin,
                zones=zones,exposure=float(np.median(gray[bare])),
                length=field['length'],silver=field['silver'],safe=safe,q=q,moustache=moustache,
                report=dict(active=count>0,components=count,supportMm2=areas,noise=field['noise']))


def study(folder):
    points=json.loads((folder/'front.points.json').read_text())['points']
    return evidence(read(folder/'front.png'),points)


def publish(fit,mesh,out,ipd=None):
    from capture_set import digest
    from pathlib import Path
    from os import getpid
    path=Path(out)/'beard.bin'
    if not (fit.d/'front.points.json').exists():
        path.unlink(missing_ok=True)
        return
    data=study(fit.d)
    if not data['report']['active']:
        path.unlink(missing_ok=True)
        return
    vi,_,tri=mesh.split()
    pos=mesh.v[vi]
    roots=bind(data,pos,tri,fit.pixels(pos),fit=fit,mesh_path=out/'lod0.glb')
    from beard_outline import measure
    roots=measure(fit,data,roots,(pos-[0.,fit.eye_y,fit.eye_z])*100.,tri)
    if hasattr(fit,'growth_material'):data['report']['material']=fit.growth_material
    from beard_motion import Anatomy,condition
    unit=fit.cfg.get('pupilSpanMm',62.5)/ipd if ipd is not None else 1000.
    anatomy=Anatomy(out/'lod0.glb',unit)
    if not np.array_equal(anatomy.face,tri):raise ValueError('Beard triangulation changed')
    roots,safety=condition(anatomy,roots,fit.cfg.get('performance')!='quiet')
    if len(roots)<100:raise ValueError('Insufficient beard attachment coverage')
    tmp=path.with_name(f'.beard-{getpid()}.bin')
    tmp.write_bytes(roots.tobytes())
    tmp.replace(path)
    print('Beard attachment',len(roots),data['report'],flush=True)
    return dict(format=3 if roots.shape[1]==16 else 2,count=len(roots),
                mesh=digest(out/'lod0.glb'),source=digest(fit.d/'front.png'),
                file=path.name,sha256=digest(path),safety=safety,**data['report'])


def verify(folder,info,source):
    """Check neutral exposure, face and attachment stream before publication."""
    from capture_set import digest
    from exported import parse
    from beard_motion import stride
    meta=info['beard']
    path=folder/'beard.bin'
    if (meta.get('format') not in (1,2,3) or meta.get('file')!=path.name or
            meta.get('sha256')!=digest(path) or meta.get('mesh')!=digest(folder/'lod0.glb')
            or meta.get('source')!=digest(source/'front.png')):
        raise ValueError('Stale beard inputs')
    observations={'front.points.json','concept.points.json','concept.png'}
    profiles={'target.glb','retexture.glb','scan/west.png','scan/east.png','scan/west-normal.png','scan/east-normal.png'}
    if meta['format']==3 and not observations<=meta.get('inputs',{}).keys():
        raise ValueError('Missing beard outline inputs')
    for key,sha in meta.get('inputs',{}).items():
        if key not in observations|profiles or digest(source/key)!=sha:
            raise ValueError('Stale beard profile')
    n=meta.get('count')
    width=stride(meta['format'])
    if type(n)!=int or n<100 or path.stat().st_size!=4*width*n:
        raise ValueError('Incomplete beard attachment stream')
    rows=np.fromfile(path,dtype='<f4').reshape(n,width)
    _,tri,_=dict(parse(folder/'lod0.glb',('Face',),neutral=True))['Face']
    ids=rows[:,0]
    if (not np.isfinite(rows).all() or np.any(ids!=np.floor(ids)) or ids.min()<0 or ids.max()>=len(tri)
            or rows[:,1:3].min()<-1e-5 or rows[:,1:3].sum(1).max()>1.00001
            or not np.allclose(np.linalg.norm(rows[:,3:5],axis=1),1.,atol=.0001)
            or np.any(rows[:,5:12]<np.array([.01,-.3,0.,.01,0.,0.,0.]))
            or np.any(rows[:,5:12]>np.array([5.,.3,.6,.15,255.,255.,255.]))):
        raise ValueError('Invalid beard attachment')
    if width==16:
        extra=np.linalg.norm(rows[:,12:15],axis=1)
        if ((extra>.25*info['pupilSpanMm']+.0001).any() or (rows[:,14]<0).any() or
                (abs(rows[:,15])>.19*extra+.0001).any()):
            raise ValueError('Invalid free beard end')
    return dict(count=n,sha256=meta['sha256'],mesh=meta['mesh'],source=meta['source'])
