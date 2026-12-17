"""Seat a short free nape against the fitted scalp.

An isolated hair volume includes a hollow shell where the neck goes.
Keeping its full depth as the skull turns under can leave a horizontal
shelf. Estimate the taper from the actual roots, the two photographed ear
openings and the stand-off of the reconstructed locks. Lengths are mm.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from raster import sample


def open_ears(bounds,views):
    """Require a visible, unoccluded channel below *both* ear notches."""
    if views is None or len(views)!=4:return
    visible=[]
    for (lo,hi),view in zip(bounds,(views[3],views[1])):
        y=np.linspace(.32,1.18,49)*(lo[1]-hi[1])+hi[1]
        z=np.linspace(.04,.78,27)*(hi[2]-lo[2])+lo[2]
        wall=np.stack(np.broadcast_arrays(0.,y[:,None],z[None,:]),2)
        uv=view.xy(wall)[0]
        if (not np.isfinite(uv).all() or np.min(uv)<1. or
                np.any(uv>=np.array(view.mask.shape[::-1])-1.)):return
        clear=1.-sample(view.mask.astype('f'),uv)
        # A blank, unregistered or cropped view is not evidence for a cut.
        rear=wall.copy()
        rear[...,2]=lo[2]-(hi[2]-lo[2])*np.linspace(.15,2.,len(z))
        behind=view.xy(rear)[0]
        ok=((behind>=1)&(behind<np.array(view.mask.shape[::-1])-1.)).all(2)
        covered=sample(view.mask.astype('f'),behind)*ok
        if np.mean(np.max(covered,axis=1)>.5)<.5:return
        visible.append(float(np.mean(clear)))
    if min(visible)<.75:return
    return visible


def survey(p,bounds,inside):
    """Return no adjustment for a long hem, side curtains or an existing taper."""
    lo,hi=np.mean(bounds,axis=0)
    size=hi[1]-lo[1]
    if size<=0:return
    root=p[:,0,2]<lo[2]
    if np.sum(root)<8:return
    base=np.percentile(p[root,0,1],2)
    y,z=p[...,1],p[...,2]
    end=np.min(np.where(z<lo[2],y,np.inf),axis=1)
    body=end<lo[1]+.2*size
    if np.sum(body)<8:return
    tip=np.percentile(end[body],3)
    # A trailing section longer than the lower half of an ear can
    # hang freely. A section wider than the ears can frame the face.
    drop=(base-tip)/size
    lower=(y<base)&(z<lo[2])
    if not 0.<drop<.75 or np.sum(lower.any(1))<8:return
    radius=np.abs(bounds[:,:,0]).max(axis=1).mean()
    width=np.percentile(abs(p[:,:,0][lower]),90)
    if width>radius:return
    # One vote per guide, independent of how often the guide is sampled.
    rear=inside[:,:,2]-z
    def outer(select):
        depth=np.max(np.where(select,rear,-np.inf),axis=1)
        valid=depth[np.isfinite(depth)]
        if len(valid)>=8:return np.percentile(valid,93)
    bulk=outer((abs(y-hi[1])<.24*size)&(z<lo[2]))
    hem=outer(lower)
    if bulk is None or hem is None or bulk<=0:return
    # Retain a layer where the hair leaves its last roots. A close crop
    # and a naturally tapered profile need no extra compression.
    layer=min(.12*size,.34*bulk)
    if hem<=layer:return
    blend=ramp(.75,.50,drop)*ramp(1.,.75,width/radius)
    amount=blend*ramp(layer,2.*layer,hem)*(1.-layer/hem)
    if amount<=.0:return
    return dict(earMm=size,earTopMm=hi[1],rootsMm=base,endsMm=tip,
                depthMm=bulk,hemMm=hem,amount=amount)


def fit(s,p,views,stats):
    if stats.get('gatheredRegions'):return
    bounds=s.ears.bounds
    support=open_ears(bounds,views)
    if support is None:return
    inside=s.surface(unit((p-s.center)/s.axes),True)
    note=survey(p,bounds,inside)
    if note is None:return
    ear,at,last=note['earMm'],note['earTopMm'],note['endsMm']
    x,y,z=p.transpose(2,0,1)
    cos=(s.center[2]-z)/np.maximum(.05*ear,np.hypot(s.center[2]-z,x))
    post=ramp(.18,.84,cos)
    # Bring the rear section around the skull as it turns towards the
    # neck. Shorten free ends less vertically to keep their downward fall.
    seat=ramp(at+.92*ear,at,y)
    taper=ramp(at+.32*ear,.5*(last+note['rootsMm']),y)
    strength=post*note['amount']*(seat*.36+taper*.64)
    free=p-inside
    slack=np.linalg.norm(free,axis=2)
    strength*=ramp(.0,.13*ear,slack)*ramp(.0,.07*ear,-free[:,:,2])
    displacement=free*strength[...,None]*[.73,.27,1.]
    displacement=gaussian_filter1d(displacement,p.shape[1]/48.,axis=1,mode='nearest')
    distance=np.cumsum(np.linalg.norm(np.diff(p,axis=1,prepend=p[:,:1]),axis=2),axis=1)
    displacement*=ramp(0,ear*.23,distance)[...,None]
    p-=displacement
    magnitude=np.linalg.norm(displacement,axis=2).max(1)
    report={k:round(float(v),4) for k,v in note.items()}
    report.update(clear=[round(v,4) for v in support],
                  guides=int((magnitude>.5).sum()),peakMm=round(float(magnitude.max()),4))
    stats['nape']=report
