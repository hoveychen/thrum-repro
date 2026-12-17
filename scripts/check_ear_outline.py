"""Report fitted ear ends and the full two-way silhouette error.

The frontal observation is part of fitting. This measures the exported
geometry against it at each resolution. Missing or cropped landmarks
are unavailable. A cheek edge in line with a pinna is a poor proxy for
where the pinna stops, so report endpoint agreement separately.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from chin_pad import sagittal
from exported import parse
from capture_set import digest
from skincam import silhouette
from raster import read

STEP=.25
HEIGHTS=np.arange(-30.,80.,STEP)


def endpoints(width):
    slope=gaussian_filter1d(width,1.25/STEP,order=1)/STEP
    out=[]
    for a,b,signal in [(-21.,17.,slope),(24.,74.,-slope)]:
        use=(a<HEIGHTS)&(HEIGHTS<b)
        i=np.argmax(np.where(use,signal,-np.inf))
        if signal[i]<=.45 or min(HEIGHTS[i]-a,b-HEIGHTS[i])<.75:return
        out.append(HEIGHTS[i])
    return np.array(out)


def comparison(target,projected):
    a=endpoints(target)
    b=endpoints(projected)
    row={'observedMm':a.tolist() if a is not None else None,
         'exportedMm':b.tolist() if b is not None else None}
    if a is None or b is None:return row
    row['errorMm']=(b-a).tolist()
    region=(HEIGHTS>min(a[0],b[0])-5)&(HEIGHTS<max(a[1],b[1])+5)
    def points(x):return np.c_[x[region],HEIGHTS[region]]
    p,q=points(target),points(projected)
    def metrics(x,y):
        d=cKDTree(y).query(x)[0]
        return dict(meanMm=float(d.mean()),p95Mm=float(np.percentile(d,95)),peakMm=float(d.max()))
    return dict(**row,observationToExport=metrics(p,q),exportToObservation=metrics(q,p))


def photograph(folder,span):
    img=read(folder/'front.png')
    mask=silhouette(img,read(folder/'mask.png'))
    eyes=np.array(json.loads((folder/'front.points.json').read_text())['points'])[[468,473],:2]
    centre=eyes.mean(0)
    px=(eyes[1,0]-eyes[0,0])/span
    if not np.isfinite(eyes).all() or px<=0:raise ValueError('Missing pupil frame')
    rows=np.rint(centre[1]+HEIGHTS*px).astype(int)
    if rows.min()<0 or rows.max()>=len(mask):return {}
    pts=mask[rows]>0
    if not pts.any(1).all():return {}
    output={}
    for s in (-1,1):
        gap=np.argmax(pts[:,::-s],axis=1)
        if gap.min()==0:continue
        origin=centre[0] if s<0 else pts.shape[1]-1-centre[0]
        output[s]=gaussian_filter1d((origin-gap)/px,.45/STEP)
    return output


def measure(folder,level,seen):
    info=json.loads((folder/'asset.json').read_text())
    path=folder/f'lod{level}.glb'
    v,tri,_=dict(parse(path,['Face'],neutral=True))['Face']
    p=(v-info['eye'])*(info.get('pupilSpanMm',62.5)/info['ipd'])
    if not np.isfinite(p).all():raise ValueError('Non-finite face')
    edges=np.unique(np.sort(np.c_[tri.ravel(),np.roll(tri,1,1).ravel()],axis=1),axis=0)
    out={}
    for s,key in ((-1,'right'),(1,'left')):
        if s not in seen:
            out[key]=None
            continue
        select=(s*p[edges,0]).max(1)>0
        projected=sagittal(np.c_[p[:,2],-p[:,1],p[:,0]*s],edges[select],HEIGHTS)[0]
        out[key]=comparison(seen[s],gaussian_filter1d(projected,.45/STEP))
    return dict(lod=level,mesh=digest(path),ears=out)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--folder',type=Path,default=ROOT/'web/public/characters')
    a.add_argument('--source',type=Path,default=ROOT/'sources')
    a.add_argument('--out',type=Path,required=True)
    opt=a.parse_args()
    reports={}
    for name in opt.names:
        folder=opt.folder/name
        info=json.loads((folder/'asset.json').read_text())
        ref=opt.source/name
        seen=photograph(ref,info.get('pupilSpanMm',62.5))
        reports[name]=dict(observations={f:digest(ref/f) for f in ('front.png','mask.png','front.points.json')},
                           levels=[measure(folder,n,seen) for n in range(3)])
        for r in reports[name]['levels']:
            print(name,r['lod'],{k:np.round(d['errorMm'],2).tolist() if d and 'errorMm' in d else None
                                 for k,d in r['ears'].items()})
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    opt.out.write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')
