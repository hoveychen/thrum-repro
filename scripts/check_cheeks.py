"""Check visible dental clearance to the skin silhouette at the fitted yaw.

This is a projection test. A tooth can be fully behind the lips in a front
view yet reach the background at the oblique. At steeper angles a tooth in
profile may legitimately form the contour. Do not extrapolate this gate.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import BASE_ANGLES
from raster import raster

RATE=6
YAW=abs(BASE_ANGLES['obliqueLeft'])


def clearance(skin,enamel,gum):
    """Minimum sustained skin band in model mm. None means no visible tooth."""
    visible=(enamel>np.maximum(skin,gum))&(enamel>-60.)
    enough=visible.sum(1)>=4
    wall=skin>-90.
    first=visible.argmax(1)
    margin=np.where(wall.any(1),first-wall.argmax(1),-1)
    # Reject isolated grazing fragments. Require three adjacent samples in
    # a five-row window. A gap at the edge of the image is not a success.
    sustained=median_filter(np.where(enough,margin,10000),size=5,mode='constant',cval=10000)
    value=int(sustained.min())
    return round(value/RATE,3) if value<10000 else None


def measure(meshes,anchor,scale,cases):
    ca=np.cos(np.radians(YAW))
    sa=np.sin(np.radians(YAW))
    readings={}
    failures=[]
    for key,w in cases.items():
        if key not in ('fit.gentle','fit.full','fit.laugh','fit.stretch','fit.jaw') and not key.startswith(('smile.','laugh.','smileVowel.')):continue
        samples={-1:[],1:[]}
        for part in ('Face','Teeth','Gingiva'):
            v,tr,deltas=meshes[part]
            p=(v+sum(deltas[k]*u for k,u in w.items() if k in deltas)-anchor)*1000/scale
            use=tr[(p[tr,1].max(1)>-24.)&(p[tr,1].min(1)<16.)]
            for side,layers in samples.items():
                x=side*p[:,0]
                xyz=np.stack([x*ca-p[:,2]*sa,-p[:,1],x*sa+p[:,2]*ca],axis=1)
                layers.append(raster(xyz*[RATE,RATE,1]+[360,96,0],use,650,240)[2])
        row=[clearance(*layers) for layers in samples.values()]
        readings[key]=row
        for sign,m in zip((-1,1),row):
            if m is not None and m<=0:failures.append(dict(pose=key,yaw=sign*YAW,marginMm=m))
    valid=[m for row in readings.values() for m in row if m is not None]
    return dict(angleDeg=YAW,samples=2*len(readings),visible=len(valid),minimumMm=min(valid,default=None),
                failures=failures,byPoseMm=readings)


if __name__=='__main__':
    from occlusion import positions
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--all',action='store_true')
    a.add_argument('--lod',type=int,choices=[0,1,2],default=0)
    a.add_argument('--out',type=Path,default=ROOT/'.cache/cheek-check.json')
    o=a.parse_args()
    o.out.parent.mkdir(parents=True,exist_ok=True)
    records={}
    for name in o.names:
        glb=ROOT/'web/public/characters'/name/f'lod{o.lod}.glb'
        with glb.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        result=measure(*positions(name,o.all,o.lod))
        records[name]=dict(glb=digest,lod=o.lod,**result)
        print(name,o.lod,result['visible'],'visible samples, minimum',result['minimumMm'],'mm',result['failures'][:2])
    o.out.write_text(json.dumps(records,indent=2)+'\n')
    if any(v['failures'] for v in records.values()):raise SystemExit(1)
