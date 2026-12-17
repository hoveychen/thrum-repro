"""Recover the unseen axis of one-camera strokes from nearby rooted hair."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from hair_guides import sample as arc


ANCHOR_DECAY_MM=13.


def extrapolate(distance,slope,decay=ANCHOR_DECAY_MM):
    """Bound the unknown depth contribution of the attachment tangent."""
    return slope*decay*(1.-np.exp(-distance/decay))


def length(p):
    return np.cumsum(np.linalg.norm(np.diff(p,axis=-2,prepend=p[...,:1,:]),axis=-1),axis=-1)


class Support:
    def __init__(self,paths,span):
        self.p=paths
        self.span=span
        self.tree=cKDTree(paths.reshape(-1,3))
        self.distance=length(paths)

    def candidates(self,path,axis):
        # Work backwards from a physical tip. Look for an existing lock
        # following the same arc in the projection that actually saw it.
        if axis not in (0,2):raise ValueError('Expected the depth axis of a cardinal view')
        if len(path)<3 or len(self.p)<3:return
        uv=[2-axis,1]
        station=length(path[:,uv])
        if station[-1]<.28*self.span:return
        _,which=self.tree.query(path[::max(1,len(path)//9)],k=min(len(self.p),64))
        ids=np.unique(which//self.p.shape[1])
        if len(ids)<3:return
        dist=self.distance[ids]
        d=np.linalg.norm(self.p[ids]-path[-1],axis=2)
        d[dist<.62*station[-1]]=np.inf
        end=np.argmin(d,axis=1)
        keep=np.isfinite(d.min(axis=1))
        if keep.sum()<3:return
        ids=ids[keep]
        dist=dist[keep]
        end=end[keep]
        rows=np.arange(len(ids))
        # Along a curl the projected arc is shorter than its 3-D path.
        # Estimate foreshortening from the neighbour's actual projection.
        known=length(self.p[ids][:,:,uv])
        s0=known[rows,end]
        shift=station[None]-station[-1]+s0[:,None]
        raw=np.array([np.interp(a,b,c) for a,b,c in zip(shift,known,dist)])
        curves=arc(self.p[ids],raw/np.maximum(dist[:,-1:],1.e-6))
        diff=np.linalg.norm(curves-path,axis=-1)
        aim=unit(np.diff(path[:,uv],axis=0))
        heading=unit(np.diff(curves[:,:,uv],axis=1))
        bend=np.mean(1.-(aim*heading).sum(-1),axis=1)
        deficit=np.maximum(0,(station[-1]-s0))
        error=.65*diff.mean(1)+.35*diff[:,-1]+.21*self.span*bend+.36*deficit
        order=np.argsort(np.round(error,6),kind='stable')[:14]
        return curves[order,:,axis],error[order],station

    def turn(self,path,axis,slope=0.):
        base=self.candidates(path,axis)
        if base is None:return
        depths,errors,s=base
        if errors[0]>.62*self.span:return
        scale=self.span
        v=path[:,axis]
        influence=ramp(.71,.34,errors[0]/scale)*ramp(.24,.43,s[-1]/scale)
        if influence<.03:return
        # Suppress the offset of a parallel guide but keep its curvature.
        # Smooth in physical distance rather than number of sampled stations.
        radius=scale*.045*len(s)/s[-1]
        ref=gaussian_filter1d(depths,radius,axis=1,mode='nearest')
        move=ref-v
        lift=np.mean(move,axis=1,keepdims=True)
        wave=move-lift
        weight=np.exp(-(errors-errors[0])/(.068*scale))
        weight/=weight.sum()
        # A trace with no second camera should still inherit the approach
        # tangent of its own carrier. Extend that tangent on the scale of
        # the cut, while neighbouring paths supply any change in curvature.
        hold=max(.56*scale,ANCHOR_DECAY_MM)
        extension=slope*(extrapolate(s,1.,hold)-extrapolate(s,1.))
        delta=extension+.62*wave[0]+.26*weight@wave
        delta=np.tanh(delta/(.27*scale))*(.27*scale)
        delta*=influence*ramp(0.,min(s[-1]*.67,scale*.36),s)
        result=path.copy()
        result[:,axis]+=delta
        return result


def complete(s,p,free,fine,stats,trim):
    """Only update depth past the join. Keep both coordinates of the traced view."""
    strokes=stats.get('separateStrokes',{}).get('guides',[])
    if not strokes:return
    inner=p[~(free|fine)]
    if len(inner)<24:return
    guides=Support(inner,s.ipd)
    shifts=[]
    for i,views,frac,_ in strokes:
        if len(views)!=1 or trim[i]<=0:continue
        axis=0 if views[0][0]%2 else 2
        k=max(2,int(round(np.clip(frac/trim[i],0,1)*(p.shape[1]-1))))
        if k>=p.shape[1]-4:continue
        raw=p[i,k:]
        slope=unit(raw[0]-p[i,k-2])[axis]
        corrected=guides.turn(raw,axis,slope)
        if corrected is None:continue
        extent=np.max(abs(corrected[:,axis]-raw[:,axis]))
        if extent<.25:continue
        checked=s.clear(corrected,.4)
        if np.max(np.linalg.norm(checked-corrected,axis=1))>.35:continue
        raw[:,axis]=corrected[:,axis]
        shifts.append(float(extent))
    stats['singleViewDepth']=dict(guides=len(shifts),peakMm=round(max(shifts,default=0),3))
