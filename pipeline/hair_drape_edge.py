"""Register the inside of a hanging lock to the visible portrait, where supported."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import ramp
from hair_reconstruction import portrait,front
from portrait_capture import photographic


def follow(s,p,reserved,stats):
    if not photographic(s.source):return
    _,mask,origin,scale,source=portrait(s,s.source)
    if source not in ('mask','cropped mask'):return
    # Compare horizontal transects along the temple and cheek. The true lower
    # edge of the lock may sit outside a tight portrait. Discard clipped rows.
    ipd=s.ipd
    u=front(p)/ipd
    z=p[:,:,2]/ipd
    axis=np.linspace(-1.5,1.05,52)
    phase=ramp(.045,.31,np.linspace(0,1,p.shape[1]))
    # Smoothing support can leak across the root or past the last measured
    # transect. Pin the root and fade out before the measurement boundary.
    taper=phase*ramp(-1.50,-1.23,u[:,:,1])
    for side in (-1,1):
        gap=np.zeros(len(axis))
        edge=gap.copy()
        confidence=gap.copy()
        x=side*u[:,:,0]
        active=(z>-.35)&(x>.35)&(~reserved[:,None])
        xx,yy=x[active],u[:,:,1][active]
        flank=np.zeros_like(axis)
        coverage=np.zeros_like(axis)
        for j,y in enumerate(axis):
            row=int(round(origin[1]-y*ipd*scale))
            if row<2 or row>=len(mask)-2:continue
            rise=(np.flatnonzero(mask[row])*side-side*origin[0])/(ipd*scale)
            rise=rise[rise>.30]
            if len(rise)<ipd*scale*.39:continue
            low=np.percentile(rise,2.)
            high=np.percentile(rise,98.)
            live=x[(np.abs(u[:,:,1]-y)<.08)&(x>.72)&(~reserved[:,None])]
            if len(live)>44 and 1.21<high<2.2:
                change=high-np.percentile(live,96.)
                coverage[j]=ramp(.68,.4,abs(change))*ramp(44.,170.,len(live))
                flank[j]=np.clip(change,0.,.14)*coverage[j]
            if low<.44 or low>1.17:continue
            locks=xx[abs(yy-y)<.075]
            if len(locks)<32:continue
            start=np.percentile(locks,8)
            diff=start-low
            if diff<=0. or diff>.38:continue
            edge[j]=start
            gap[j]=min(.23,diff)
            confidence[j]=ramp(32.,92.,len(locks))*ramp(.38,.275,diff)
        if np.count_nonzero(coverage>.32)>6:
            profile=gaussian_filter1d(flank,3.2)/np.maximum(.62,gaussian_filter1d(coverage,3.2))
            thick=np.interp(u[:,:,1],axis,profile,left=0,right=0)
            thick*=ramp(.89,1.35,x)*ramp(-2.14,-1.18,z)*phase*ramp(1.05,.74,u[:,:,1])*(~reserved[:,None])
            offset=gaussian_filter1d(thick,2.25,axis=1)*ipd*taper
            p[:,:,0]+=side*offset
            stats.setdefault('flanks',[]).append(dict(side=side,
                rows=int((coverage>.32).sum()),peakMm=round(float(offset.max()),3)))
        if np.count_nonzero(confidence>.32)<6:continue
        support=gaussian_filter1d(confidence,2.1)
        shift=gaussian_filter1d(gap*confidence,2.1)/np.maximum(.55,support)
        start=gaussian_filter1d(edge*confidence,2.1)/np.maximum(.01,support)
        height=u[:,:,1]
        flow=np.interp(height,axis,shift,left=0,right=0)
        near=np.interp(height,axis,start)
        move=flow*ramp(.36,.09,x-near)*ramp(-.26,-.055,x-near)
        move*=ramp(-.63,-.17,z)*phase*ramp(.99,.53,height)*(~reserved[:,None])
        correction=gaussian_filter1d(move,1.8,axis=1)*ipd*taper
        p[:,:,0]-=side*correction
        # A frontal lock rolls across the temple. Keep its extra depth
        # local, and leave the attachment and fine tips to their own solves.
        p[:,:,2]+=correction*1.05
        stats.setdefault('portraitEdges',[]).append(dict(side=side,
            rows=int((confidence>.32).sum()),peakMm=round(float(correction.max()),3)))
