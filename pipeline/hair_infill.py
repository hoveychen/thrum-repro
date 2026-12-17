"""Interpolate a share of the existing children between nearby compatible locks.

A clump can measure correctly on its centreline and still leave a clear
window beside it. Use shorter steps than the distance between independent
locks. Do not recruit traced flyaways, gathered ends or tiny sideburns.
"""
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp


def volume(s,p,free,fine,stats,views=None,fields=None):
    """Fit the dense interior of a hanging cut to the visible side bands.

    The outermost hair can be a single trace over empty space. Compare
    percentiles of ordinary guides with the supported silhouette instead.
    Pin the growth area, loose traces and the centre of the back.
    """
    from hair_reconstruction import portrait,front
    _,mask,origin,scale,kind=portrait(s,s.source)
    if kind not in ('mask','cropped mask'):return False
    hanging=False
    points=np.array(json.loads((s.source/'concept.points.json').read_text())['points'])[[468,473],:2]
    right=points[1]-points[0]
    right/=np.linalg.norm(right)
    # Read portrait transects along the eye axis, accounting for head roll.
    direction=np.array([right,[right[1],-right[0]]])
    span=s.ipd
    xx=np.linspace(.82,2.38,240)
    yy=np.linspace(-1.86,1.56,86)
    projected=front(p)/span
    phase=ramp(.015,.38,np.linspace(0,1,p.shape[1]))
    for sign in (-1,1):
        sample=np.stack(np.meshgrid(sign*xx,yy),axis=2)
        pixel=np.rint(origin+(sample@direction)*(span*scale)).astype(int)
        valid=((pixel>=1)&(pixel<[mask.shape[1]-1,mask.shape[0]-1])).all(2)
        hair=np.zeros(valid.shape,bool)
        hair[valid]=mask[pixel[:,:,1][valid],pixel[:,:,0][valid]]
        # Require a broad lock below the ear. Short cuts, loose single
        # strokes and sparse pixels cannot drive this displacement.
        if np.sum((yy<-.38)&(hair.sum(1)>42))<5:continue
        hanging=True
        dx=np.zeros(len(yy))
        confidence=dx.copy()
        limit=np.full(len(yy),np.nan)
        x=sign*projected[:,:,0]
        y=projected[:,:,1]
        depth=p[:,:,2]/span
        use=(x>.84)&(depth>-2.82)&~(free|fine)[:,None]
        for i,row in enumerate(hair):
            if row.sum()<31 or not valid[i,row.nonzero()[0][-1]+1:].any():continue
            outer=np.percentile(xx[row],96)
            limit[i]=outer
            actual=x[use&(abs(y-yy[i])<.075)]
            if len(actual)<36:continue
            difference=outer-np.percentile(actual,95)
            # An unrelated crop, angle or isolated strand is not a request
            # to grow new hair. Stay inside the measured outer envelope.
            confidence[i]=ramp(.68,.41,difference)*ramp(34,150,len(actual))*ramp(29,63,row.sum())
            dx[i]=np.clip(difference-.055,0,.33)
        w=gaussian_filter1d(confidence,2.)
        edge=gaussian_filter1d(dx*confidence,2.)/np.maximum(w,.65)
        pressure=np.interp(y,yy,edge,left=0,right=0)
        # A rare overlong streamline already beyond the silhouette must
        # not get pushed farther out with the bulk of the lock. Retain
        # loose hair past the edge, constrain only unsupported outliers.
        measured=np.isfinite(limit)
        width=gaussian_filter1d(measured.astype(float),1.25)
        envelope=gaussian_filter1d(np.nan_to_num(limit),1.25)/np.maximum(.05,width)
        valid_row=np.interp(y,yy,width,left=0,right=0)
        gap=np.interp(y,yy,envelope)-x
        valid_edge=ramp(.43,.88,valid_row)
        pressure=pressure*(1.-valid_edge*ramp(.28,.025,gap))
        excess=np.clip(-gap-.08,0.,.39)*valid_edge
        pressure-=excess
        pressure*=ramp(.84,1.25,x)*ramp(-2.87,-1.92,depth)
        pressure*=ramp(1.48,.65,y)*phase*(~(free|fine))[:,None]
        offset=gaussian_filter1d(pressure,2.35,axis=1)*span*phase
        if np.max(abs(offset))<.25:continue
        p[:,:,0]+=sign*offset
        stats.setdefault('sideDensity',[]).append(dict(side=sign,rows=int((w>.5).sum()),
            peakMm=round(float(offset.max()),3),guides=int((offset.max(1)>1.).sum()),
            inwardMm=round(float(-offset.min()),3),outliers=int((offset.min(1)<-1.).sum())))
    upright(s,p,free|fine,stats,direction,origin,scale,mask,views,fields)
    return hanging


def upright(s,p,locked,stats,direction,origin,scale,mask,views,fields):
    """Support the upper mass and hanging curls from vertical portrait runs."""
    from hair_reconstruction import front
    span=s.ipd
    xx=np.linspace(-2.31,2.31,134)
    yy=np.linspace(.21,2.61,220)
    x,y=(front(p)/span).transpose(2,0,1)
    z=p[:,:,2]/span
    t=np.linspace(0,1,p.shape[1])
    normal=~locked[:,None]&(z>-2.82)
    for sign in (-1,1):
        sample=np.stack(np.meshgrid(xx,sign*yy,indexing='ij'),axis=2)
        pixel=np.rint(origin+(sample@direction)*(span*scale)).astype(int)
        valid=((pixel>=1)&(pixel<[mask.shape[1]-1,mask.shape[0]-1])).all(2)
        hair=np.zeros(valid.shape,bool)
        hair[valid]=mask[pixel[:,:,1][valid],pixel[:,:,0][valid]]
        h=sign*y
        top=np.zeros(len(xx))
        confidence=top.copy()
        amount=top.copy()
        for i,row in enumerate(hair):
            if sign<0 and abs(xx[i])<.77:continue
            if row.sum()<25:continue
            # A clipped crown supplies a lower bound. Never extrapolate it.
            if sign<0 and not valid[i,row.nonzero()[0][-1]+1:].any():continue
            edge=np.percentile(yy[row],98)
            if edge<.64:continue
            actual=h[normal&(abs(x-xx[i])<.068)&(h>.3)]
            if len(actual)<38:continue
            crest=np.percentile(actual,98.8)
            gap=edge-crest
            confidence[i]=ramp(.68,.41,gap)*ramp(30,182,len(actual))*ramp(23,52,row.sum())
            top[i]=crest
            amount[i]=np.clip(gap-.074,0,.255)
        smooth=gaussian_filter1d(confidence,3.)
        edge=gaussian_filter1d(top*confidence,3.)/np.maximum(smooth,1.e-6)
        reach=gaussian_filter1d(amount*confidence,3.)/np.maximum(smooth,.62)
        delta=np.interp(x,xx,reach,left=0,right=0)*ramp(.49,.02,np.interp(x,xx,edge)-h)
        delta*=ramp(.34,.85,h)*ramp(-2.82,-2.16,z)
        if sign<0:delta*=ramp(.69,.98,abs(x))
        apply=gaussian_filter1d(delta*normal,2.12,axis=1)*ramp(.026,.26,t)*span
        if views and fields is not None and len(views)==len(fields)==4:
            from raster import sample
            proposed=p.copy()
            proposed[:,:,1]+=sign*apply
            votes=[]
            for view,field in zip(views,fields):
                dist=sample(field,view.xy(proposed)[0])/span
                votes.append(ramp(.19,.035,dist))
            confidence=(np.maximum(votes[0],votes[2])+np.maximum(votes[1],votes[3]))*.5
            # Ease across all four image boundaries along each lock.
            apply*=.35+.65*gaussian_filter1d(confidence,3.,axis=1)
        apply*=ramp(-2.66,-1.34,z)*.92
        if apply.max()<.25:continue
        p[:,:,1]+=sign*apply
        stats.setdefault('verticalDensity',[]).append(dict(side=sign,rows=int((smooth>.5).sum()),
            peakMm=round(float(apply.max()),3),guides=int((apply.max(1)>1.).sum())))


def pressure(p,scale,protected,fine):
    """Estimate a small drift toward internal pockets in a hanging cut.
    Use rotated projections so the pressure depends on nearby hair on
    both sides of a pocket. Keep measured wisps and hairline anchored.
    """
    import cv2
    from scipy.ndimage import map_coordinates
    span=np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)
    ok=~fine&~protected
    use=ok&(span>1.04*scale)
    if use.sum()<64:return
    # Each grid cell spans 1/34 of the interpupillary distance.
    # Work in model space so the same guide change reaches the cards
    # at all three levels and the generated Blender curves.
    q=p/(scale/34)
    mass=np.where(fine,.105,np.where(protected,.3,1.))[:,None]
    t=np.linspace(0,1,q.shape[1])
    weight=mass*(1.-.91*ramp(.68,1.,t))
    ref=np.zeros_like(q)
    support=np.zeros(q.shape[:2])
    for angle in np.linspace(0,np.pi,21,endpoint=False):
        axis=np.array([[np.cos(angle),0,np.sin(angle)],[0.,1.,0.]])
        xy=q@axis.T
        xy-=xy.min((0,1))-23.
        limit=xy.max((0,1)).astype(int)+25
        if limit.max()>2048:return
        density=np.zeros(limit)
        coords=xy.transpose(2,0,1)
        area=np.linalg.norm(np.gradient(xy,axis=1),axis=2)
        np.add.at(density,tuple(np.rint(coords).astype(int)),area*weight)
        # Compare optical thickness with its local support. A free outer
        # edge, or the area around a lone strand, supplies no pressure.
        field=cv2.GaussianBlur(density,(0,0),1.18)
        alpha=1.-np.exp(-1.52*field)
        hull=cv2.morphologyEx(alpha,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19)))
        votes=ramp(.38,.85,cv2.GaussianBlur(alpha,(0,0),6.1))
        gap=np.maximum(hull-alpha,0)*votes
        dx,dy=np.gradient(cv2.GaussianBlur(gap,(0,0),2.26))
        vec=np.stack([map_coordinates(c,coords,order=1) for c in (dx,dy)],-1)
        energy=np.linalg.norm(vec,axis=2)
        ref+=(vec@axis)*(energy[...,None]+.004)
        support+=energy
    bias=ref/(support+.006)[...,None]
    along=unit(np.gradient(q,axis=1))
    bias-=along*(bias*along).sum(2,keepdims=True)
    bias=gaussian_filter1d(bias,2.7,axis=1)
    # Ease the displacement along each lock and taper at the root.
    size=np.linalg.norm(bias,axis=2)
    gain=(use[:,None]*ramp(.065,.34,t)*ramp(.19,.71,np.hypot(p[:,:,0],p[:,:,1])/scale))
    gain*=ramp(.0,.56,support*33)
    shift=bias*(gain*scale*(.246+.067*ramp(.61,.93,t))/np.maximum(size,.0082))[...,None]
    return shift


def shelter(p,scale,protected,fine,inner,seed,stats):
    """Make several bounded corrections, primarily in the underlayer."""
    rng=np.random.default_rng(seed+9563)
    start=p.copy()
    for amount in (.63,.60,.59):
        v=pressure(p,scale,protected,fine)
        if v is None:return
        mix=rng.random(len(p))
        keep=rng.random(len(p))<np.where(inner,.61,.36)
        move=v*(keep*amount*(.29+.69*mix))[:,None,None]
        offset=p+move-start
        distance=np.linalg.norm(offset,axis=2)
        p[:]=start+offset*np.minimum(1.,.268*scale/np.maximum(.01,distance))[...,None]
    stats['densityPressure']=dict(affected=int((np.linalg.norm(p-start,axis=2).max(1)>.25).sum()))


def neighbours(g,scale):
    from hair_guides import sample
    points=g.points
    span=np.linalg.norm(np.diff(points,axis=1),axis=2).sum(1)
    ids=np.flatnonzero(~g.fine&(g.observed==0)&(g.release==0)&(span>.82*scale))
    if len(ids)<3:return None
    t=np.linspace(.13,.96,8)
    anchors=sample(points[ids],t[None,:])/scale
    # Compare full trajectories and gross tangents. Use several neighbours
    # to avoid a band of visibly parallel strands on one side of the lock.
    tree=cKDTree(anchors.reshape(len(ids),-1)/np.sqrt(len(t)))
    d,k=tree.query(tree.data,k=min(34,len(ids)),workers=4)
    flow=unit(np.diff(anchors,axis=1))
    alignment=(flow[:,None]*flow[k]).sum(3).mean(2)
    extent=abs(span[ids,None]-span[ids[k]])/np.maximum(span[ids,None],span[ids[k]])
    weight=ramp(.055,.175,d)*ramp(.44,.235,d)*ramp(.22,.74,alignment)*ramp(.36,.14,extent)
    weight*=ramp(.6,.25,np.linalg.norm(anchors[:,0,None]-anchors[k,0],axis=2))
    candidates=np.zeros((len(points),k.shape[1]),int)
    prob=np.zeros_like(candidates,float)
    candidates[ids]=ids[k]
    prob[ids]=weight.cumsum(1)
    return candidates,prob


def select(g,scale,ids,seed):
    pairs=neighbours(g,scale)
    if pairs is None:return
    near,cdf=pairs
    rng=np.random.default_rng(seed+9845)
    pick=rng.random(len(ids))*cdf[ids,-1]
    j=np.minimum((cdf[ids]<=pick[:,None]).sum(1),cdf.shape[1]-1)
    other=near[ids,j]
    weight=rng.uniform(.14,.66,len(ids))
    weight*=rng.random(len(ids))<.48
    weight*=ramp(.0,.32,cdf[ids,-1])
    return np.c_[other,weight]


def spread(p,g,neighbours,phase,scale):
    # Move normal to the local tangent so a curve does not shrink into its
    # neighbour. Ease away from the root and keep the original wave.
    from hair_guides import sample
    chosen=neighbours[:,1]>0.
    if not chosen.any():return
    primary=p[chosen]
    other=sample(g.points[neighbours[chosen,0].astype(int)],phase[chosen])
    axis=unit(np.gradient(primary,axis=1))
    delta=other-primary
    delta-=axis*(axis*delta).sum(2,keepdims=True)
    delta=gaussian_filter1d(delta,2.4,axis=1,mode='nearest')
    factor=ramp(0.,.26,phase[chosen])*neighbours[chosen,1,None]
    dist=np.linalg.norm(delta,axis=2)
    factor*=ramp(.61*scale,.39*scale,dist)
    limit=.158*scale
    factor*=limit/np.maximum(limit,dist*factor)
    p[chosen]+=delta*factor[...,None]
