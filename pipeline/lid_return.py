"""Prevent the thin lining of a moving eyelid from folding through itself.

An open rim can buckle between neighbouring pose controls. A different
failure occurs when opposite walls meet just behind a closed seam. Keep
the measured closure pinned in both cases. Evaluate on the dense inner
rings shared by every level, including the moving pressure and wink shapes.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import triangles,ramp
from swept import contacts
from functools import lru_cache
from base import ROOT
import subprocess,json


def support(columns,rows):
    """Expand only along the affected arc. The lash roots stay fixed."""
    col=columns.astype(float)
    for _ in range(3):col=np.maximum(col,.72*(np.roll(col,-1)+np.roll(col,1)))
    return np.minimum(col,1.)[None,:]*ramp(6.,1.5,np.arange(rows)[:,None])


def cushion(mask):
    """Separate the walls under compression without moving the seal."""
    row,u=np.indices(mask.shape)
    sign=np.sign(26-u)
    phase=np.minimum(abs(u-26),np.minimum(u,56-u))
    delta=np.zeros((*mask.shape,3))
    delta[:,:,1]=mask*ramp(0,1.5,row)*sign*np.minimum(1.,phase/3.)
    return delta


@lru_cache(maxsize=6)
def paths(side,steps=24):
    """Separate trajectories. Never interpolate unrelated clip endpoints."""
    command="""import {studyPoses,studyFrame} from './web/poses.js'
    import {resolveMouth} from './web/performance.js'
    const side=process.argv[1],steps=Number(process.argv[2]),out={}
    const line=f=>Array.from({length:steps+1},(_,i)=>resolveMouth(f(i/steps)))
    for(const key of ['stretch','compress','laugh','full','anger','surprise','gentle','closedSmile','neutral']){
        out[key+'.blink']=line(t=>({...studyPoses[key],['eyeBlink'+side]:t}))
        if(key!=='neutral')out[key+'.lift']=line(t=>studyFrame(key,t))
    }
    for(const key of ['eyeSquint','eyeWide','eyeLookOut','eyeLookIn','eyeLookUp','eyeLookDown','cheekSquint'])
        out[key+'.blink']=line(t=>({[key+side]:1,['eyeBlink'+side]:t}))
    console.log(JSON.stringify(out))"""
    rows=json.loads(subprocess.check_output(
        ['node','--input-type=module','-e',command,side,str(steps)],cwd=ROOT))
    frames=[]
    names=[]
    intervals=[]
    for key,track in rows.items():
        first=len(frames)
        frames.extend(track)
        for j in range(len(track)-1):
            names.append((key,j))
            intervals.append((first+j,first+j+1))
    return frames,np.array(intervals),names


def positions(v,shapes,weights):
    active=[k for k in shapes if any(w.get(k) for w in weights)]
    if not active:return np.broadcast_to(v,(len(weights),*v.shape)).copy()
    coeff=np.array([[w.get(k,0.) for k in active]for w in weights])
    offset=np.array([shapes[k] for k in active]).reshape(len(active),-1)
    return v+(coeff@offset).reshape(len(coeff),*v.shape)


def release(mesh,center,side,rings):
    if rings.shape[1]!=56 or len(rings)<9:return
    idx=rings[:9]
    ix=idx.ravel()
    blink,pressure='eyeBlink'+side,'__squeeze'+side
    rest=(mesh.v[ix]-center)*100.
    delta={k:d[ix]*100 for k,d in mesh.shapes.items() if d[ix].any()}
    order=np.full(len(mesh.v),-1)
    order[ix]=np.arange(len(ix))
    t=order[triangles(mesh.f)]
    t=t[(t>=0).all(1)]
    weights,segments,names=paths(side)
    samples=positions(rest,delta,weights)
    state=np.array([w.get(blink,0.) for w in weights])
    response={'intervals':len(segments)}
    hits=contacts(samples,t,segments)
    for closed in [True,False]:
        if closed and pressure not in delta:continue
        affected=hits.any(axis=1)&((state[segments].min(1)>.91)==closed)
        if not affected.any():continue
        columns=np.zeros(56,bool)
        columns[t[hits[affected].any(0)]%56]=True
        mask=support(columns,len(idx))
        if closed:
            # At the nasal corner an elevated cheek lifts the lower wall
            # against the upper one. The closed edge is a hard constraint.
            move=cushion(mask)
            factors=np.array([w.get(pressure,0.) for w in weights])
            scales=(.012,.025,.048,.075,.105,.15,.21,.29,.4)
        else:
            # Ease only the buried edge. Subtract the same motion from
            # the blink to give exactly zero net movement at full closure.
            v=rest.reshape(*idx.shape,3)
            move=(gaussian_filter1d(v,.87,axis=1,mode='wrap')-v)*mask[:,:,None]
            factors=1.-state
            scales=(.015,.035,.065,.11,.165,.235,.31,.42)
        peak=float(np.linalg.norm(move,axis=-1).max())
        label='compression' if closed else 'open'
        response[label]=dict(intervals=[names[i] for i in np.flatnonzero(affected)],maximumMm=0.)
        # Early rejection on affected intervals. Reject a change if it
        # introduces contact on any previously clear interval or face.
        for scale in scales:
            if peak*scale>.42:break
            trial=move.reshape(-1,3)*scale
            proposed=samples+factors[:,None,None]*trial
            if contacts(proposed,t,segments[affected]).any():continue
            updated=contacts(proposed,t,segments)
            if np.any(updated&~hits):continue
            if closed:mesh.shapes[pressure][ix]+=.01*trial
            else:
                mesh.v[ix]+=.01*trial
                mesh.shapes[blink][ix]-=.01*trial
            samples,hits=proposed,updated
            response[label]['maximumMm']=round(peak*scale,5)
            break
    response['remaining']=int(hits.any(1).sum())
    return response
