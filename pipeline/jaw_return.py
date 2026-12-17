"""Fit the turn of the lower lip in a wide opening using the visible enamel.

A frontal aperture does not determine the depth of the wet edge. In profile
a forward edge can hide the entire lower row. Solve the same continuous strip
on both sides against the profile, three-quarter opening and front wet line
together. The lip ends, centre, dental geometry and jaw transform stay fixed.
"""
import numpy as np
from base import triangles,ramp
from raster import raster


def area(labels,mm):
    """Visible lower enamel in an open profile. Reject cut or isolated labels."""
    import cv2
    if not 0.<mm<.5:return
    region=(labels==3).astype('B')
    n,ids,stats,_=cv2.connectedComponentsWithStats(region)
    if n<2:return
    good=stats[1:,-1]*mm**2>.65
    if not good.any():return
    box=stats[1:][good]
    x,y,w,h,count=box.T
    if min(x.min(),y.min())<=1 or (x+w).max()>=region.shape[1]-1 or (y+h).max()>=region.shape[0]-1:return
    size=count.sum()*mm**2
    if 3.5<size<88. and h.max()*mm>1.3 and count.max()>.34*count.sum():return round(float(size),4)


def observation(fit):
    from returns import get
    if 'jaw' not in fit.studies:return
    shot=get(fit,'jaw','profile')
    if not shot:return
    labels,M,*_=shot
    return area(labels,abs(M[0,0]))


def aggregate(samples):
    actual=np.array([v for v in samples if v is not None])
    if len(actual)<max(2,.60*len(samples)):return {}
    value=np.median(actual)
    spread=np.median(abs(actual-value))
    if spread>.45*value:return {}
    return dict(areaMm2=float(value),spreadMm2=round(float(spread),4),count=len(actual))


def support(p):
    from lip_rings import BOOTH,patch
    _,ids,_,locks,A=patch()
    strength=np.zeros(len(p))
    radial=np.array([.78,.93,1.,1.,.98,.93,.84,.69,.49,.25,.07])
    for ring in BOOTH:
        idx=ring[:,12:]
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[ring[2,12:]],axis=0),axis=1))]
        alpha=ramp(1.7,10.,arc)*ramp(32.,19.,arc)*ramp(0.,1.45,np.arange(len(arc))[::-1])
        strength[idx]=radial[:,None]*alpha
    strength[ids]=A.solve(locks*strength[ids])
    return strength


def dental(fit,w):
    from dentition import dentition
    from articulation import normalised
    output=[]
    for mesh in dentition(fit,{'Head':None},None,0):
        v=mesh.v+sum(d*w[key] for key,d in mesh.shapes.items() if w.get(key))
        f=triangles(mesh.f) if mesh.f.shape[1]==4 else mesh.f
        low=np.linalg.norm(mesh.shapes['jawOpen'][f[:,0]],axis=1)>1.e-6
        output.append((normalised(fit,v),f,low))
    return output


def projector(surface,arches,origin,side,rate=8):
    """Evaluate near and far dental surfaces with the whole lip at full depth."""
    ids,P,tri=surface
    def depth(p,f):
        x,y,z=(p-origin).T
        grid=np.c_[(37-z)*rate,(13-y)*rate,side*x]
        return raster(grid,f,73*rate,49*rate)
    teeth,gum=arches
    hit,_,tooth=depth(*teeth[:2])
    visible=(hit>=0)&teeth[2][hit]&(tooth>depth(*gum[:2])[2])
    def measure(p):
        return float(np.sum(visible&(tooth>depth(P@p[ids],tri)[2])))/rate**2
    return measure


def clearance(surface,arches):
    import bpy
    from mathutils.bvhtree import BVHTree
    ids,P,tri=surface
    def tree(v,f):return BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
    teeth,gum=arches
    fixed=tree(np.vstack([teeth[0],gum[0]]),np.vstack([teeth[1],gum[1]+len(teeth[0])]))
    near,where=np.unique(tri,return_inverse=True)
    patch=P[near]
    faces=where.reshape(-1,3)
    def hits(p):
        return {i for i,j in tree(patch@p[ids],faces).overlap(fixed)}
    return hits


def search(p,surface,arches,origin,mouth,area_mm2,target,prior):
    from articulation import aperture
    from corner_profile import projected,CAMERAS
    from lip_rings import BOOTH
    sides=(-1,1)
    profile=[projector(surface,arches,origin,s) for s in sides]
    front=np.asarray(mouth['lips'])[2]
    region=abs(np.arange(len(front))-len(front)//2)<len(front)*.46
    def score(p):
        residual=[]
        for side,ring in zip(sides,BOOTH):
            shot=projected(surface,p,side,p[ring[2,12]],CAMERAS['oblique'])
            if shot is None:return
            residual.append(np.mean(abs(shot[0]['gap']-target)))
        bottom=aperture(surface,p,mouth)[1]
        error=float(np.mean(abs(bottom-front)[region]))
        return np.array([np.mean([f(p) for f in profile]),np.mean(residual),error])
    baseline=score(p)
    if baseline is None or baseline[0]>area_mm2*.85 or baseline[1]<.28:return
    w=support(p)
    def cost(a):
        return abs(a[0]-area_mm2)/max(10.,area_mm2)+.55*a[1]+.89*a[2]
    trials=[]
    for back in (0.,.78,1.52,2.2,2.82,3.34):
        for drop in (0.,.23,.46,.69):
            if (not back and not drop) or (prior and (back>2.9 or drop>.5)):continue
            move=[0.,drop,back]
            current=p-w[:,None]*move
            observed=score(current)
            if observed is None:continue
            if observed[1]>=baseline[1]-.12 or observed[2]>baseline[2]+.235:continue
            if observed[0]<baseline[0]+.48 and not prior:continue
            value=cost(observed)+.019*back**2+.15*drop**2
            if value<cost(baseline)-.055:trials.append((value,back,drop,observed))
    if not trials:return
    touches=clearance(surface,arches)
    before=touches(p)
    for _,back,drop,observed in sorted(trials,key=lambda t:t[0]):
        diff=-w[:,None]*[0.,drop,back]
        if any(touches(p+t*diff)-before for t in (1.,.66,.33)):continue
        info=dict(backMm=back,dropMm=drop,targetAreaMm2=area_mm2,source='template' if prior else 'profile',
                  metrics=['visibleLowerMm2','obliqueGapMAEMm','bottomMAEMm'],
                  before=baseline.round(4).tolist(),after=observed.round(4).tolist())
        return diff,info


def refine(parent,shapes):
    from articulation import pose_weights,normalised,sample_mesh
    from corner_profile import targets
    from compact_fit import read_prior
    fit=parent.fit
    if 'jaw' not in fit.studies or '__jaw' not in shapes:return
    prior=fit.identity.get('captureMode')=='compact'
    m=fit.studies['jaw']['mouth']
    if m['aperture']<15. or (not prior and m['confidence']<.62):return
    if prior:
        estimate=read_prior().get('lowerProfile',{})
        if estimate.get('count',0)<2:return
        target=estimate['areaMm2']
    else:target=observation(fit)
    views=targets(fit,'jaw')
    if target is None or 'oblique' not in views:return
    w=pose_weights()['jaw']
    if w.get('__jaw',0.)<.6:return
    p=normalised(fit,sample_mesh(fit,w,shapes))
    origin=normalised(fit,fit.dental_origin)
    result=search(p,parent.surface,dental(fit,w),origin,m,target,views['oblique'][0][0],prior)
    if result is None:return
    diff,info=result
    shapes['__jaw']+=diff*(.01/w['__jaw'])
    return info
