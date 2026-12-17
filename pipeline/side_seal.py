"""Fit the closed sides of the lips after subdivision, in model millimetres.

The two edges don't have the same sampling. A frontal seal can still have
a hole through its turn when seen in profile. Measure the actual side
aperture independently on each half and distribute the missing pressure
over both rolls. The shared inner seam, tip of the corner, centre of the
mouth and outer skin are fixed. No change to neutral or to open smiles.
"""
from functools import lru_cache
import json
import subprocess

import numpy as np
from scipy.ndimage import gaussian_filter1d

from base import ROOT,ramp,triangles
from corner_check import CLOSED_SIDES
from lid_return import positions
from lip_seal import margins
from raster import raster
from swept import contacts


@lru_cache(maxsize=8)
def trajectories(key,steps=47):
    """Cover incoming expressions and both baked rates of continuous speech."""
    command="""import {studyPoses,studyFrame,mixPose} from './web/poses.js'
    import {resolveMouth,frame,duration} from './web/performance.js'
    const steps=Number(process.argv[2]),key=process.argv[1]
    const tracks=Object.entries(studyPoses).filter(([k])=>k!==key).map(([k,pose])=>
        Array.from({length:steps+1},(_,i)=>resolveMouth(mixPose(pose,studyPoses[key],i/steps))))
    tracks.push(Array.from({length:steps+1},(_,i)=>resolveMouth(studyFrame(key,i/steps))))
    for(const k of ['Speech','Reel'])for(const rate of [15,30]) {
      const n=Math.round(rate*duration[k])
      tracks.push(Array.from({length:n+1},(_,i)=>frame(k,duration[k]*i/n,1,true).weights))
    }
    console.log(JSON.stringify(tracks))"""
    rows=json.loads(subprocess.check_output(
        ['node','--input-type=module','-e',command,key,str(steps)],cwd=ROOT))
    frames=[]
    links=[]
    for row in rows:
        last=None
        for i in range(len(row)-1):
            if not (row[i].get('__'+key,0.) or row[i+1].get('__'+key,0.)):continue
            if last!=i:frames.append(row[i])
            frames.append(row[i+1])
            links.append([len(frames)-2,len(frames)-1])
            last=i+1
    return frames,np.asarray(links,int).reshape(-1,2)


def profile(p,t,side,center,rate=24):
    """Height of the near-side opening along the arch, including small holes."""
    x,y,z=(p-center).T
    q=np.c_[-z,-y,side*x]
    use=(side*p[:,0]>=0)&(abs(y)<9.)&(z>-13.)&(z<21.)
    tri=t[use[t].any(1)]
    hit,_,_=raster((q+[14.,6.,0.])*[rate,rate,1.],tri,18*rate,12*rate)
    skin=hit>=0
    empty=(~skin)&np.maximum.accumulate(skin,0)&np.maximum.accumulate(skin[::-1],0)[::-1]
    height=empty.sum(0)[::-1]/rate
    depth=(np.arange(len(height))+.5)/rate-4.
    return depth,height


def opposed(paths,side):
    """Both arcs begin at the corner. Keep the centre column pinned."""
    # All export levels retain seven rows with identical subdivision.
    # Keep the transition edge to the coarse cheek out of the deformation.
    return [strip[:7,::-side][:,:strip.shape[1]//2] for strip in paths]


def pressure(p,columns,depth,gap,split,gain,rows=(5,4)):
    """Local shift on the wet side, feathered before reaching either border."""
    c=p[columns[0][3,0],2]
    band=gaussian_filter1d(np.minimum(.9,gap),8.)*ramp(.4,2.,depth)*ramp(8.9,5.75,depth)
    band[band<.044]=0.
    out=np.zeros_like(p)
    for indices,peak,ratio in zip(columns,rows,(-split,1.-split)):
        z=p[indices,2]-c
        amplitude=np.interp(z,depth,band,left=0,right=0)*gain
        r,j=np.indices(indices.shape)
        falloff=ramp(0,peak,r)*ramp(len(indices)-1,peak,r)
        width=indices.shape[1]
        roll=ramp(0.,2.,j)*ramp(width-1,width-4,j)
        out[indices,1]=np.clip(amplitude*ratio,-.58,.58)*falloff*roll
    return out


class Guard:
    """Check all moving triangles against both lip rolls through each blend."""
    def __init__(self,v,t,d,key,columns,steps):
        moving=np.concatenate([i[1:-1,1:-1].ravel() for i in columns])
        near=np.unique(t[np.isin(t,moving).any(1)])
        faces=t[np.isin(t,near).any(1)]
        self.idx,inv=np.unique(faces,return_inverse=True)
        self.faces=inv.reshape(-1,3)
        frames,self.links=trajectories(key,steps)
        self.factor=np.array([w.get('__'+key,0.) for w in frames])[:,None,None]
        self.p=positions(v[self.idx],{k:a[self.idx] for k,a in d.items()},frames)
        self.prior=None

    def accepts(self,move):
        placed=self.p+self.factor*move[self.idx]
        touched=contacts(placed,self.faces,self.links)
        if not touched.any():return True
        if self.prior is None:self.prior=contacts(self.p,self.faces,self.links)
        return not (touched&~self.prior).any()


def loss(depth,height):
    zone=(depth>.75)&(depth<7.75)
    h=height[zone]
    return np.mean(h**2)+.18*h.max()**2


def fit(v,t,d,paths,bank,steps=47):
    """Try separate pressure distributions and keep the least residual opening."""
    result={}
    for key in CLOSED_SIDES:
        w=bank.get(key,{})
        name='__'+key
        if name not in d or w.get(name,0.)<.85:continue
        p=v+sum(d[k]*a for k,a in w.items() if k in d)
        for side in (-1,1):
            columns=opposed(paths,side)
            center=p[columns[0][3,0]]
            depth,gap=profile(p,t,side,center)
            h=gap[(depth>.75)&(depth<7.75)]
            # Keep deliberate round openings intact and leave subpixel seams
            # alone. Only an observed narrow lateral slit can trigger a fit.
            if h.max()>1.1 or (h>.19).sum()<18:continue
            best=loss(depth,gap)
            change=None
            guard=None
            candidates=[]
            for rows in ((5,4),(4,3)):
                for split in (.5,.7,.87,.31,1.):
                    for gain in (1.21,.95,.72,.5):
                        move=pressure(p,columns,depth,gap,split,gain,rows)
                        score=loss(*profile(p+move,t,side,center))+.019*np.max(abs(move))**2
                        if score<best:candidates.append((score,move/w[name]))
            for score,move in sorted(candidates,key=lambda pair:pair[0]):
                if guard is None:guard=Guard(v,t,d,key,columns,steps)
                if guard.accepts(move):
                    change=move
                    break
            if change is not None:
                d[name]+=change
                result[name,side]=round(float(np.max(abs(change))),4)
    return result


def refine(mesh,ids,q):
    from articulation import pose_weights
    paths=margins(ids,q,False,band=True)
    data={k:v*100. for k,v in mesh.shapes.items()}
    result=fit(mesh.v*100.,triangles(mesh.f),data,paths,pose_weights())
    for name in sorted(set(k for k,_ in result)):mesh.shapes[name]=data[name]*.01
    if result:print('  Lip turn pressure (model mm)',result,flush=True)
