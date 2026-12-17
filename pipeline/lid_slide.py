"""Preserve the measured corneal offset as the lids move over the globe."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import ramp
from articulation import pose_weights

def slide(rest,posed):
    x,y,z=rest.transpose(2,0,1)
    layer=np.arange(len(rest))[:,None]
    # The lid rolls over the convex cap. The fat pad underneath the
    # cheek travels forward with the smile, while the lid margin slides.
    u,v,w=posed.transpose(2,0,1)
    sagittal=(y*y-v*v+x*x-u*u)/(2.*np.maximum(8.,z))
    travel=np.clip(w-z-sagittal,0.,1.61)
    region=ramp(-10.,-1.,x)*ramp(14.86,9.55,x)*ramp(3.2,9.,z)
    change=travel*region
    shift=gaussian_filter1d(change,.68,axis=1,mode='wrap')
    weight=ramp(21.,10.,layer)
    return -.92*weight*shift

def correct(fit,m,c,side,ids):
    # Apply after splitting the lids. A wink must leave the opposite side free.
    if 'eyeBlink'+side not in m.shapes or ids.shape[0]<16 or ids.shape[1]!=56:return
    sc=np.r_[np.sign(c[0])*100.,100.,100.]
    rest=(m.v[ids]-c)*sc
    r=next(r[0] for center,r,ring in fit.eyes if center[0]*c[0]>0.)*100.
    report={}
    for k,w in pose_weights().items():
        name='__lid_'+k+side
        if name not in m.shapes or w.get(name,0.)<.85:continue
        pos=rest+sum(sc*m.shapes[j][ids]*a for j,a in w.items()if j in m.shapes and a)
        move=slide(rest,pos)
        if abs(move).max()<.035:continue
        m.shapes[name][ids,2]+=.01*move/w[name]
        report[k]=round(float(np.max(abs(move))),3)
    from lateral_arc import refine
    report["angles"]=refine(fit,m,c,side,ids,r)
    report["pad"]=solve(fit,m,c,side,ids,sc,r)
    return report

def envelope(v,ids,r):
    x,y,z=v.T
    pad=ramp(r-5.3,r-.3,x)*ramp(r+16.,r+6.,x)*ramp(12.8,5.,z)*ramp(-12.,-2.,z)*ramp(10.36,2.1,abs(y+.28))
    pad[ids]*=ramp(10.2,16.9,np.arange(len(ids)))[:,None]
    return pad

def solve(fit,m,c,side,ids,sc,r):
    from lid_edge import lateral_width,section
    from base import triangles
    from anatomy import eye_geometry
    from orbital_profile import exposure
    eye=next(g for g in eye_geometry(fit,{'EyeLeft':None,'EyeRight':None},0) if g.name=='Eye'+side)
    baseline=(m.v-c)*sc
    t=triangles(m.f)
    near=np.all(abs(baseline)<[34,31,38],axis=1)
    ids2,q=np.unique(t[near[t].all(1)],return_inverse=True)
    q=q.reshape(-1,3)
    v=baseline[ids2]
    guide=exposure(v,q,r)
    width=envelope(baseline,ids,r)[ids2]
    views=(44.,47.,50.)
    caps={a:section((eye.v-c)*sc,eye.f,a,11) for a in views}
    bank=pose_weights()
    posed=[v]
    for k in ('full','laugh','stretch','surprise'):
        w=bank[k]
        posed.append(v+sum(sc*m.shapes[j][ids2]*a for j,a in w.items()if j in m.shapes and a))
    def score(pad):
        data=np.array([lateral_width(section(p+pad,q,a,11),caps[a],11)[:3] for p in posed for a in views])
        gaps,slope,offset=data.T
        cost=.94*gaps+.46*slope+.21*np.maximum(0.,offset-1.6)
        return float(cost.mean()+np.percentile(cost,90)*.37), np.round([gaps.max(),slope.max()],3)
    before,raw=score(0.)
    best=before
    change=np.zeros_like(v)
    summary={}
    for axis in (np.array([.936,0.,.352]),np.array([.64,0.,.768]),np.array([.28,0.,.96])):
        for span in (.85,1.35,1.75,2.16):
            off=width[:,None]*axis*span
            visible=exposure(v+off,q,r)
            if abs(visible-guide)>.94:continue
            val,peak=score(off)
            val+=.115*abs(visible-guide)+.051*span**2
            if val<best-.04 and np.all(peak<raw+.12):
                best=val
                change=off
                summary=dict(gain=round(float(before-best),3),start=raw.tolist(),after=peak.tolist(),slide=(axis*span).round(2).tolist(),visible=round(float(visible-guide),3))
    if summary:
        m.v[ids2]+=change/sc
        m.shapes['eyeBlink'+side][ids2]-=change/sc
    return summary
