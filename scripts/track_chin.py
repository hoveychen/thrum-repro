"""Follow the same surface samples through the lower-face comparison.

Use inspect_lower.py with Rest and the same additional poses in both runs.
The old neutral rendered surface supplies the reference. Reproject the
actual photographs of the moving mesh onto that common neutral view for
measurement only. The comparison plates use the untouched render frames.
"""
from pathlib import Path
import argparse
import json
import cv2
import numpy as np
from check_chin import score,paired
from capture_set import digest
from exported import parse
from raster import raster

VIEWS=('chinEast','chinWest')


def project(vertices,eye,record,view):
    p,yaw,pitch,span=record['cameras'][view]
    a,b=np.radians([yaw,pitch])
    normal=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)])
    right=np.array([np.cos(a),0.,-np.sin(a)])
    basis=np.array([right,-np.cross(normal,right),normal])
    size=record['width']
    k=record['unit']
    q=(vertices-eye-record['mouth']-k*np.array(p))@basis.T
    z=.47-q[:,2]
    if not np.all(z>0.):raise ValueError('Surface behind camera')
    xy=q[:,:2]*(size/(k*span))*(.47/z[:,None])+(size-1)*.5
    return np.c_[xy,1./z]


def bind(projected,faces,width):
    """Perspective-correct barycentric anchors in the neutral camera."""
    hit,uv,_=raster(projected,faces,width)
    valid=hit>=0
    tri=faces[hit[valid]]
    b=uv[valid].astype(float)
    bary=np.c_[1.-b.sum(1),b]*projected[tri,2]
    bary/=bary.sum(1)[:,None]
    return valid,tri,bary


def lookup(projected,faces,anchors,unit):
    """Return locations that remain inside the image and visible on the face."""
    valid,tri,bary=anchors
    size=len(valid)
    wt=bary/projected[tri,2]
    z=wt.sum(1)
    xy=np.einsum('ijk,ij->ik',projected[tri,:2],wt)/z[:,None]
    grid=np.full((size,size,2),-1.,'f')
    grid[valid]=xy
    _,_,depth=raster(projected,faces,size)
    # Discard disocclusions. Depth interpolates linearly in reciprocal
    # camera distance. Tolerate a quarter mm of subpixel raster error.
    inv=cv2.remap(depth,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    y=inv[valid]
    seen=valid.copy()
    seen[valid]=(y>0)&(abs(1./np.maximum(1.e-6,y)-z)<.25*unit)
    return grid,seen


def read_case(frames,characters,name):
    folder=frames/name
    r=json.loads((folder/'measurements.json').read_text())
    path=characters/name/f"lod{r['lod']}.glb"
    if r['previewMaps'] or digest(path)!=r['mesh']:raise ValueError('Invalid head or preview maps')
    info=json.loads((path.parent/'asset.json').read_text())
    if not np.isclose(info['ipd']/info['pupilSpanMm'],r['unit'],rtol=1.e-8,atol=0.):
        raise ValueError('Camera uses another pupil frame')
    v,t,shapes=dict(parse(path,('Face',)))['Face']
    def points(pose):
        p=v.astype(float)
        for key,a in r['poses'][pose].items():
            if a and key in shapes:p+=np.clip(float(a),0.,1.)*shapes[key]
        return p
    if 'Rest' not in r['poses'] or not np.array_equal(points('Rest'),v):
        raise ValueError('A neutral frame is required')
    def camera(pose,view):return project(points(pose),info['eye'],r,view)
    def frame(pose,view):
        f=folder/f'{view}-{pose}-Beauty.png'
        image=cv2.imread(str(f))
        if image is None or image.shape[:2]!=(r['width'],)*2:raise ValueError('Invalid '+str(f))
        return cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),digest(f)
    context={k:r[k] for k in ('width','light','rotation','lod')}
    context['cameras']={view:r['cameras'][view] for view in VIEWS}
    return dict(mesh=r['mesh'],context=context,mouth=r['mouth'],unit=r['unit'],
                weights=r['poses']),t,camera,frame


def track(name,frames,characters):
    inputs=[read_case(d,p,name) for d,p in zip(frames,characters)]
    (a,t,old,_),(b,u,_,_)=inputs
    if not np.array_equal(t,u):raise ValueError('Different face topology')
    if a['weights'].keys()!=b['weights'].keys():raise ValueError('Different poses')
    poses=['Rest']+[p for p in a['weights'] if p!='Rest']
    for pose in poses:
        paired({**a,'weights':a['weights'][pose]},{**b,'weights':b['weights'][pose]},pose)
    views={}
    for view in VIEWS:
        p,_,_,span=a['context']['cameras'][view]
        valid=bind(old('Rest',view),t,a['context']['width'])
        common=valid[0].copy()
        aligned={}
        for pose in poses:
            aligned[pose]={}
            for label,(record,_,camera,frame) in zip(('before','after'),inputs):
                im,sha=frame(pose,view)
                grid,seen=lookup(camera(pose,view),t,valid,record['unit'])
                common&=seen
                aligned[pose][label]=(cv2.remap(im,grid,None,cv2.INTER_LINEAR),sha)
        peak=score(aligned['Rest']['before'][0],span,-p[1],visible=common)
        rows={}
        for pose in poses:
            rows[pose]={}
            for label,(im,sha) in aligned[pose].items():
                s=score(im,span,-p[1],peak,common)
                rows[pose][label]=dict(sha256=sha,**s)
            r=rows[pose]
            print(name,view,pose,r['before']['atPriorPeak'],r['after']['atPriorPeak'],
                  'peaks',r['before']['peak'],r['after']['peak'],flush=True)
        views[view]=dict(reference=peak,samples=int(common.sum()),poses=rows)
    return dict(before=a,after=b,views=views)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--frames',type=Path,nargs=2,required=True)
    parser.add_argument('--characters',type=Path,nargs=2,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    reports={name:track(name,args.frames,args.characters) for name in args.names}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')
