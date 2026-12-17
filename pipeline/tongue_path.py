"""Piecewise-linear contact test between a moving tongue and its surroundings."""
from functools import lru_cache
import json
import subprocess
import numpy as np
from base import ROOT
from swept import contacts


@lru_cache(maxsize=3)
def trajectory(steps):
    """Sample both jaw extremes. Include the exact bend in the tongue driver."""
    command="""import {resolveMouth} from './web/performance.js'
    const steps=Number(process.argv[1]), result=[]
    const knots=Array.from(new Set([.36,...Array.from({length:steps+1},(_,i)=>i/steps)])).sort((a,b)=>a-b)
    for(const jawOpen of [0,1])result.push(knots.map(tongueOut=>resolveMouth({jawOpen,tongueOut})))
    console.log(JSON.stringify({knots,result}))"""
    data=json.loads(subprocess.check_output(
        ['node','--input-type=module','-e',command,str(steps)],cwd=ROOT))
    frames=[w for track in data['result'] for w in track]
    indices=np.arange(len(frames)).reshape(2,-1)
    intervals=np.stack((indices[:,:-1].ravel(),indices[:,1:].ravel()),1)
    return frames,intervals,data['knots']


def sweep(parts,intervals,margin=0.):
    """Partition posed triangles into the blade and the surrounding surfaces.

    Parts are (frames x vertices x xyz in model mm, triangle indices). Reject
    cells outside the swept volume once, before the elevation search.
    """
    blade,tri=parts[0]
    lo=blade.min((0,1))-margin-.01
    hi=blade.max((0,1))+margin+.01
    clouds=[blade]
    faces=[tri]
    count=blade.shape[1]
    for v,t in parts[1:]:
        keep=np.all(v.min(0)[t].min(1)<=hi,axis=1)&np.all(v.max(0)[t].max(1)>=lo,axis=1)
        if not keep.any():continue
        ids,cells=np.unique(t[keep],return_inverse=True)
        clouds.append(v[:,ids])
        faces.append(cells.reshape(-1,3)+count)
        count+=len(ids)
    if len(clouds)==1:return lambda delta=None: np.zeros(len(intervals),bool)
    motion=np.concatenate(clouds,axis=1)
    cells=np.vstack(faces)
    def check(delta=None):
        motion[:,:blade.shape[1],1]=blade[:,:,1] if delta is None else blade[:,:,1]+delta
        return contacts(motion,cells,intervals,split=len(tri)).any(1)
    return check

