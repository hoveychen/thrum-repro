"""Audit actual exported jaw motion, including near-collapse without collision."""
import argparse,hashlib,json,sys,subprocess
from pathlib import Path
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from raster import read,raster
from exported import parse
from multifit import mask_rgb
from base import unit


def probes():
    return json.loads(subprocess.check_output(['node','--input-type=module','-e',"""
      import {studyPoses,mixPose} from './web/poses.js'
      import {resolveMouth} from './web/performance.js'
      let states=Object.fromEntries(Object.entries(studyPoses).map(([k,v])=>[k,resolveMouth(v)]))
      for(let i=1;i<=24;i++) {
        const f=i/24
        states['open'+i]=resolveMouth({jawOpen:f})
        for(const [a,b] of [['neutral','jaw'],['full','laugh'],['A','O'],['pucker','jaw']])
           states[a+'-'+b+i]=resolveMouth(mixPose(studyPoses[a],studyPoses[b],f))
      }
      console.log(JSON.stringify(states))
    """],cwd=ROOT))


def motion(mesh,w):
    v,_,shapes=mesh
    return v+sum(a*shapes[k] for k,a in w.items() if k in shapes and a)


def rigid(rest,posed,points):
    """Least-squares rigid transform of the actual lower teeth."""
    u,_,vt=np.linalg.svd((rest-rest.mean(0)).T@(posed-posed.mean(0)))
    rotation=u@np.diag([1.,1.,np.sign(np.linalg.det(u@vt))])@vt
    def move(p):return (p-rest.mean(0))@rotation+posed.mean(0)
    return move(points),np.linalg.norm(move(rest)-posed,axis=1).max()


def geometry(v,t):
    """Projected area is relative to each triangle's neutral direction."""
    def area(p):
        a,b,c=p[t].transpose((1,0,2))
        return np.cross(b-a,c-a)
    cross=area(v)
    ref=np.linalg.norm(cross,axis=1)
    use=ref>.02
    i,j=np.unique(np.sort(np.stack([t.ravel(),np.roll(t,1,1).ravel()],1),axis=1),axis=0).T
    def lengths(p):return np.linalg.norm(p[i]-p[j],axis=1)
    edge=lengths(v)
    def test(p):
        a=area(p)[use]
        orientation=(a*unit(cross[use])).sum(1)/ref[use]
        ratio=lengths(p)[edge>.1]/edge[edge>.1]
        return dict(turned=int((orientation<=0).sum()),area=float(np.min(np.linalg.norm(a,axis=1)/ref[use])),
                    signed=float(np.min(orientation)),edge=float(ratio.min()))
    return test


def profile_support(mask,origin,scale,lip):
    """Lower chin envelope at several angles, with lips and neck excluded."""
    h,w=mask.shape
    col=np.arange(w)
    z=origin[2]-(col-w/2)/scale
    y=origin[1]-(h/2-1-np.argmax(mask[::-1],axis=0))/scale
    ok=(z>=lip[2]-45.)&(z<=lip[2]+9.)&(mask.any(0))&(y<lip[1]-11.)
    if np.count_nonzero(ok)<6:return
    ok&=y<np.min(y[ok])+14.
    axes=np.deg2rad(np.arange(35,81,5))
    return np.max(np.cos(axes)[:,None]*z[ok]-np.sin(axes)[:,None]*y[ok],1)


def underside(ref,model,origin,scale,lip):
    """Compare the rendered head and neck at a fixed distance behind the lip.

    Measure height relative to the low point at the chin, not camera Y.
    Use the same positions and intervals in both silhouettes, independent
    of the samples and the basis used in the fit.
    """
    from scipy.ndimage import gaussian_filter1d
    h,w=ref.shape
    d=(np.arange(w)-.5*w)/scale+lip[2]-origin[2]
    def outline(mask):
        y=origin[1]-(.5*h-1-np.argmax(mask[::-1],axis=0))/scale
        return gaussian_filter1d(y,.54*scale)
    a,b=outline(ref),outline(model)
    region=(d>10.)&(d<34.)&ref.any(0)&model.any(0)
    if region.sum()<5:return
    low=d[np.where(region)[0][np.argmin(a[region])]]
    first=max(23.,low+4.)
    a-=a[region].min()
    b-=b[region].min()
    area=(d>first)&(d<57.)&ref.any(0)&model.any(0)
    slope=np.gradient(a)*scale
    turns=np.flatnonzero(area&(d>first+9.)&(slope<-.86))
    if len(turns):area[turns[0]:]=False
    if area.sum()<scale*8:return
    return dict(meanMm=float(np.mean(abs(a[area]-b[area]))),
                atMm=[round(float(d[area][i]),2) for i in [0,-1]],
                refRiseMm=float(np.mean(a[area][-int(scale*3):])),
                modelRiseMm=float(np.mean(b[area][-int(scale*3):])))


def profile(folder,meta,key,points,t,neck=None):
    camera=meta.get('captures',{}).get(key,{}).get('profile',{}).get('face')
    if not camera:return
    file,w,h,center,span,theta=camera
    px=w/span
    origin=np.asarray(center)
    R=np.array([[np.cos(theta),0.,-np.sin(theta)],[0.,1.,0.],[np.sin(theta),0.,np.cos(theta)]])
    projected=(points-origin)@R.T*[px,-px,1.]+[w/2,h/2,0.]
    hit,_,_=raster(projected,t,w,h)
    ref=mask_rgb(read(folder/'fitting'/file))
    a,b=[profile_support(mask,origin,px,meta['anchor']) for mask in (ref,hit>=0)]
    if a is None or b is None:return
    under=None
    if neck is not None:
        v,f=neck
        pp=(v-origin)@R.T*[px,-px,1.]+[w/2,h/2,0.]
        full=(hit>=0)|(raster(pp,f,w,h)[0]>=0)
        under=underside(ref,full,origin,px,meta['anchor'])
    return np.stack([a,b]),under


def boundary_checker(face,t,neck,u,link,keep,lip):
    """Weld UV splits, then test across the actual material boundary."""
    from check_bite import contact_tree
    n=neck.copy()
    n[keep]=face[link[keep]]
    points=np.vstack([face,n])
    _,ids,index=np.unique(points,axis=0,return_index=True,return_inverse=True)
    ref=np.vstack([t,u+len(face)])
    local=(points[ref]-lip)
    relevant=(local[:,:,1].min(1)<-9.)&(local[:,:,2].max(1)>-117.)
    triangles=index.ravel()[ref[relevant]]
    from_neck=(np.arange(len(ref))>=len(t))[relevant]
    def overlap(a,b):
        tree=contact_tree(np.vstack([a,b])[ids],triangles)
        return sum(1 for i,j in tree.overlap(tree)
                   if i<j and (from_neck[i] or from_neck[j])
                   and not set(triangles[i])&set(triangles[j]))
    return overlap


def audit(root,name,lod,cases):
    folder=root/'web/public/characters'/name
    asset=json.loads((folder/'asset.json').read_text())
    path=folder/f'lod{lod}.glb'
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    fit=folder/'fitting/index.json'
    meta=json.loads(fit.read_text()) if fit.is_file() else {}
    if lod==0 and meta and meta['glb']!=digest:raise ValueError('Refresh fitting views before measuring '+name)
    scale=meta.get('ipd',asset.get('pupilSpanMm',62.5))/asset['ipd']
    lip=np.array(meta.get('anchor',[0,-68,20]))
    meshes={part:((v-asset['eye'])*scale,t,{k:w*scale for k,w in morph.items() if w.any()})
            for part,(v,t,morph) in parse(path,('Face','Teeth','Neck'))}
    v,t,_=meshes['Face']
    teeth=meshes['Teeth']
    neck=meshes['Neck']
    from scipy.spatial import cKDTree
    gap,indices=cKDTree(v).query(neck[0])
    joint=np.where(gap<.001)[0]
    if len(joint)<24:raise ValueError('Discontinuous neck in '+name)
    check_neck=geometry(*neck[:2])
    overlap=boundary_checker(v,t,*neck[:2],indices,joint,lip)
    lower=np.linalg.norm(teeth[2]['jawOpen'],axis=1)>.0001
    x,y,z=(v-lip).T
    zone=(y[t].min(1)<-13)&(z[t].max(1)>-100)
    skin=(y<-22)&(z>-26)&(abs(x)<15)
    check=geometry(v,t[zone])
    result={}
    flags={}
    neutral=profile(folder,meta,'neutral',v,t)
    for k,w in cases.items():
        p=motion(meshes['Face'],w)
        b=motion(teeth,w)[lower]
        chin,err=rigid(teeth[0][lower],b,v[skin])
        metrics=check(p)
        n=motion(neck,w)
        metrics['neck']=check_neck(n)
        metrics['neck']['overlaps']=overlap(p,n)
        metrics['seamMm']=float(np.max(np.linalg.norm(n[joint]-p[indices[joint]],axis=1)))
        metrics['toothRigidErrorMm']=float(err)
        metrics['softTissueMm']=np.median(p[skin]-chin,axis=0).round(5).tolist()
        seen=profile(folder,meta,k,p,t,(n,neck[1])) if neutral is not None else None
        if seen is not None:
            if seen[1] is not None:metrics['underside']=seen[1]
            err=np.subtract(*(seen[0]-neutral[0]))
            metrics['profileMotionMAEMm']=float(np.mean(abs(err)))
        result[k]=metrics
        if (metrics['turned'] or metrics['edge']<.18 or metrics['area']<.09 or
            metrics['seamMm']>.005 or metrics['neck']['turned'] or metrics['neck']['overlaps']):
            flags[k]=metrics
    summary=dict(minEdge=min(r['edge'] for r in result.values()),minArea=min(r['area'] for r in result.values()),
                 maxTurns=max(r['turned'] for r in result.values()),
                 neckTurns=max(r['neck']['turned'] for r in result.values()),
                 neckOverlaps=max(r['neck']['overlaps'] for r in result.values()),
                 seamMm=max(r['seamMm'] for r in result.values()),
                 undersideMAEMm={k:round(r['underside']['meanMm'],3) for k,r in result.items() if 'underside' in r},
                 profileMotionMAEMm={k:round(r['profileMotionMAEMm'],3) for k,r in result.items() if 'profileMotionMAEMm' in r})
    print(name,lod,len(cases),'motions,',len(flags),'flagged',json.dumps(summary),flush=True)
    return dict(level=lod,glb=digest,flags=flags,samples=len(result),summary=summary,poses=result)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--root',type=Path,default=ROOT)
    a.add_argument('--lod',type=int,choices=[0,1,2],default=0)
    a.add_argument('--out',type=Path,required=True)
    opt=a.parse_args()
    states=probes()
    result={name:audit(opt.root,name,opt.lod,states) for name in opt.names}
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    opt.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if any(v['flags'] for v in result.values()):sys.exit(1)
