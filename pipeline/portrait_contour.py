"""Final low-frequency check of the neutral outline in portrait coordinates.

The external silhouette is useful across the forehead and side of the jaw.
At the menton it follows the *neck*. There use the transition across the
depth and normal fields. Never extend the measured width of the ear across
the temporal region. Distances below are millimetres in the fitted model.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import ramp
from auricle import cage
from conform import islands
from raster import read,raster,sample
from multifit import depth_axis
from skincam import silhouette

JAW=[150,149,176,148,152,377,400,378,379]

def outline(mask,matrix,rows):
    """Intersect both sides of the largest foreground with horizontal rays."""
    height,width=mask.shape
    valid=mask.any(axis=1)
    if np.sum(valid)<20:return np.full((len(rows),2),np.nan)
    u=mask.argmax(axis=1)
    v=width-1-mask[:,::-1].argmax(axis=1)
    # A portrait cropped through the temple is not an outline constraint.
    curves=[]
    for sign,x in ((-1,u),(1,v)):
        ok=valid&(x>2)&(x<width-3)
        xy=np.c_[x[ok],np.arange(height)[ok]]@matrix[:2]+matrix[2]
        order=np.argsort(xy[:,1])
        if len(order)<10:return np.full((len(rows),2),np.nan)
        curve=np.interp(rows,xy[order,1],sign*xy[order,0],left=np.nan,right=np.nan)
        curves.append(gaussian_filter1d(curve,.84/abs(rows[1]-rows[0])))
    return np.stack(curves,axis=1)


def edge_bounds(trace,rows):
    """Infer upper and lower ear attachments from sustained lateral flare."""
    s=abs(rows[1]-rows[0])
    diff=gaussian_filter1d(trace,1.3/s,order=1,axis=0)/s
    def limit(power,top,bottom,prior):
        a=np.where((rows>=bottom)&(rows<=top),power,-100.)
        index=np.argmax(a)
        return rows[index] if a[index]>1.22 else prior
    return (limit(-diff,20.,-4.,14.),limit(diff,-24.,-66.,-55.))


def render(fit,rows,shape):
    v,t=cage(fit)
    xy=fit.pixels(v)
    px=fit.scale/100
    hits,_,z=raster(np.c_[xy,v[:,2]],t,shape[1],shape[0])
    matrix=np.asarray(fit.studies['neutral']['matrix'])
    span=outline(hits>=0,matrix,rows)
    return span,np.where(hits>=0,(z-fit.eye_z)*100.,-275.).astype('f')


def chin_target(fit):
    """Find a downward-facing ridge followed by a front-to-back transition."""
    sites=np.asarray(fit.studies['neutral']['landmarks'])[JAW]
    if np.any(np.diff(sites[:,0])<=0):return
    x=np.arange(np.ceil(sites[0,0]+1),np.floor(sites[-1,0]),1.)
    if len(x)<32:return
    approx=np.interp(x,sites[:,0],sites[:,1])
    offsets=np.arange(9.,-9.01,-.25)
    y=approx[:,None]+offsets
    uv=np.stack([np.broadcast_to(x[:,None],y.shape),y],2)*[1.,-1.]*fit.scale*.01+fit.center
    N=read(fit.d/'normal.png')[:,:,1].astype('f')/127.5-1.
    D=depth_axis(read(fit.d/'depth.png'))
    # Smooth in physical space. Depth values predict an ordering only.
    def line(field):
        a=gaussian_filter1d(sample(field,uv),1.25,axis=0)
        return gaussian_filter1d(a,3.8,axis=1)
    normal=line(N)
    fall=-np.gradient(line(D),axis=1)
    align=np.exp(-.5*(offsets/5.5)**2)
    nn=np.argmax(-normal*align**.34,axis=1)
    zz=np.argmax(fall*align**.23,axis=1)
    bend=offsets[nn]
    edge=offsets[zz]
    rr=np.arange(len(x))
    power=ramp(.22,.57,-normal[rr,nn])
    power*=ramp(.00015,.002,fall[rr,zz])
    power*=ramp(4.8,1.5,abs(edge-bend))
    power*=ramp(8.,4.,abs(bend))*ramp(8.7,4.7,abs(edge))
    if (power>.45).mean()<.4:return
    # The normal turns before the depth discontinuity. The centre of
    # their short transition has lower sensitivity to field smoothing.
    target=approx+np.clip(.46*bend+.29*edge,-5.,5.)
    return dict(x=x,prior=approx,goal=target,confidence=power,normal=bend+approx,depth=edge+approx)


def chin_camera(fit,z,spec):
    x=spec['x']
    goal=spec['goal']
    offset=np.arange(11.,-11.01,-.125)
    y=goal[:,None]+offset
    uv=np.stack([np.broadcast_to(x[:,None],y.shape),y],2)*[1.,-1.]*fit.scale*.01+fit.center
    # Detect the last point on the anterior shell. Searching the minimum
    # vertex height would include the underjaw and attachment to the neck.
    a=sample(z,uv)
    visible=(a>-95.)&(a>np.median(a[:,:10],1)[:,None]-25.)
    crossing=visible[:,:-1]&~visible[:,1:]
    found=crossing.any(1)
    index=np.argmax(crossing,axis=1)
    return np.where(found,goal+offset[index]-.0625,np.nan)


def curve(rows,delta,weight,region,sigma):
    valid=(weight>0)&region&np.isfinite(delta)
    if valid.sum()<12:return np.zeros_like(rows)
    def smooth(a):return gaussian_filter1d(a,sigma/abs(rows[1]-rows[0]))
    w=np.where(valid,weight,0.)
    trend=smooth(np.nan_to_num(delta)*w)/(smooth(w)+.0001)
    return np.interp(rows,rows[valid],trend[valid])


def loss(before,goal,w):
    ok=np.isfinite(before+goal+w)&(w>0)
    if not ok.any():return 0.
    return float(np.average(abs(before[ok]-goal[ok]),weights=w[ok]))


def refine(fit):
    rows=np.arange(-120.,97.,.5)
    traces={}
    for key in ('neutral','closedSmile','gentle','full'):
        if key not in fit.studies:continue
        capture=fit.studies[key]
        img=read(fit.d/capture['source'])
        mask=silhouette(img,read(fit.d/'mask.png') if key=='neutral' else None)
        if key=='neutral':shape=mask.shape
        traces[key]=outline(mask,np.asarray(capture['matrix']),rows)
    goal=traces['neutral']
    initial,z=render(fit,rows,shape)
    if not np.all(np.isfinite(goal[(rows>0)&(rows<49)])):
        return dict(accepted=False,reason='Cropped portrait')
    # Other expressions vote on reliability. They never substitute for
    # the neutral outline and are not used to fit the held oblique pair.
    deviations=np.abs(np.stack(list(traces.values()))-goal)
    # Cropped rows have no neutral reference. Exclude them from the vote.
    valid=np.isfinite(deviations).any(0)
    diffusion=np.full_like(goal,np.inf)
    diffusion[valid]=np.nanmedian(deviations[:,valid],axis=0)
    confidence=.52+.48*ramp(4.3,.96,diffusion)
    errors=goal-initial
    delta=.69*errors+.31*np.mean(errors,axis=1,keepdims=True)
    delta=np.clip(delta,-4.,4.)
    confidence=np.where(valid&np.isfinite(delta),confidence*ramp(10.,4.7,abs(errors)),0.)
    temple=np.zeros_like(goal);mandible=np.zeros_like(goal)
    span0=abs(np.median(np.asarray(fit.studies['neutral']['landmarks'])[152,1]))
    for side in range(2):
        each=[edge_bounds(t[:,side],rows) for t in (goal,initial)]
        start=max(7.,max(a for a,b in each)+3.6)
        stop=min(-46.,min(b for a,b in each)-4.)
        temple[:,side]=confidence[:,side]*((rows>=start)&(rows<=77.))
        mandible[:,side]=confidence[:,side]*((rows>=-min(.775*span0,81.))&(rows<=stop))
    v0=fit.v.copy()
    x,y,z0=((v0-[0.,fit.eye_y,fit.eye_z])*100).T
    ax=abs(x)
    motion=np.zeros_like(v0)
    for side,sign in enumerate((-1,1)):
        high=curve(rows,delta[:,side],temple[:,side],temple[:,side]>.27,3.2)
        low=curve(rows,delta[:,side],mandible[:,side],mandible[:,side]>.27,3.9)
        temple_w=ramp(38.,62.,ax)*ramp(-28.,9.,y)*ramp(96.,67.,y)
        temple_w*=ramp(-180.,-127.,z0)*ramp(-6.,-46.,z0)
        jaw_w=ramp(27.,51.,ax)*ramp(-25.,-56.,y)*ramp(-102.,-78.,y)
        jaw_w*=ramp(-97.,-69.,z0)*ramp(4.,-21.,z0)
        push=np.interp(y,rows,high)*temple_w+np.interp(y,rows,low)*jaw_w
        motion[:,0]+=np.where(x*sign>0,sign*push,0.)
    chin=chin_target(fit)
    if chin is not None:
        cy=chin_camera(fit,z,chin)
        w=chin['confidence']*np.isfinite(cy)
        xx=chin['x']
        shift=curve(xx,np.clip(chin['goal']-cy,-5.,5.),w,w>.16,5.1)
        follow=np.interp(x,xx,shift)
        tip=np.interp(x,xx,chin['goal'])
        lip=100.*(fit.v[474,1]-fit.eye_y)
        margin=np.maximum(tip+6.,np.minimum(lip-12.,tip+22.))
        gate=ramp(margin,tip+2.,y)*ramp(tip-21.,tip-4.,y)
        gate*=ramp(-58.-.32*ax,-21.-.41*ax,z0)*ramp(48.,29.,ax)
        motion[:,1]=follow*gate
    # The displacement is shared by adjacent faces. Only the external
    # surface may move. Do not edit any tongue or oral helper vertex.
    f,_,tag=islands()
    ids=np.unique(f[tag==0])
    a=f.ravel();b=np.roll(f,1,1).ravel()
    length=np.linalg.norm(v0[a]-v0[b],axis=1)
    use=length>.0001
    alpha=1.
    while alpha>.15:
        fit.v[ids]=v0[ids]+.01*alpha*motion[ids]
        scale=np.linalg.norm(fit.v[a]-fit.v[b],axis=1)[use]/length[use]
        if scale.min()>.61 and scale.max()<1.49:break
        alpha*=.77
    final,depth=render(fit,rows,shape)
    metrics={}
    for key,weights in [('temple',temple),('mandible',mandible)]:
        metrics[key]=dict(beforeMm=loss(initial,goal,weights),afterMm=loss(final,goal,weights),
                          rowsMeasured=int((weights>.27).sum()))
    if chin is not None:
        top=chin_camera(fit,depth,chin)
        metrics['chin']=dict(beforeMm=loss(cy,chin['goal'],w),afterMm=loss(top,chin['goal'],w),
                             support=float(w.mean()),samples=int((w>.2).sum()))
    accept=alpha>.15 and sum(r['beforeMm']-r['afterMm'] for r in metrics.values())>.08
    if not accept:fit.v[:]=v0
    return dict(accepted=bool(accept),amount=float(alpha) if accept else 0.,residual=metrics,
                maxMm=float(np.linalg.norm(fit.v-v0,axis=1).max()*100.))


def temple(fit):
    """Fit the short taper between the brow and the top of each pinna.

    The cranial shell uses broad support from many views and intentionally
    fades near the ear. The front photo supplies a shorter, independent
    contour here. Register only its visible cut, above the higher of the
    two helix silhouettes. A posterior wall, an ear and a crop must never
    act as a target for skin over the temple.
    """
    from pinna_material import distance
    rows=np.arange(-15.,50.,.5)
    neutral=fit.studies['neutral']
    mask=silhouette(read(fit.d/'front.png'),read(fit.d/'mask.png'))
    matrix=np.asarray(neutral['matrix'])
    goal=outline(mask,matrix,rows)
    initial,depth=render(fit,rows,mask.shape)
    original=fit.v.copy()
    motion=np.zeros_like(fit.v[:,0])
    support=np.zeros_like(initial)
    bounds=[]
    for i,side in enumerate((-1,1)):
        high=max(edge_bounds(q[:,i],rows)[0] for q in (goal,initial))
        # Sample just within the visible cut to find its local depth.
        xy=np.c_[(initial[:,i]-.74)*side,rows]
        uv=(xy-matrix[2])@np.linalg.inv(matrix[:2])
        z=sample(depth,np.nan_to_num(uv)).ravel()
        error=goal[:,i]-initial[:,i]
        lower=max(6.,high+2.6)
        height=min(40.,lower+23.)
        valid=(rows>=lower)&(rows<=height)&(z<-27.)&(z>-130.)
        valid&=np.isfinite(error)&(abs(error)<3.1)
        if valid.sum()<18 or np.ptp(rows[valid])<12.:continue
        support[:,i]=valid
        trend=curve(rows,np.clip(error,-1.85,1.85),valid.astype(float),valid,2.1)
        # At sub-pixel errors, leave the original crown fit untouched.
        if np.max(abs(trend[valid]))<.24:continue
        ids,quad,dist=distance(fit,side)
        x,y,zz=((original[ids]-[0.,fit.eye_y,fit.eye_z])*100.).T
        axis=np.interp(y,rows[valid],gaussian_filter1d(z[valid],4.))
        edge=np.interp(y,rows[valid],initial[valid,i])
        reach=ramp(lower-15.,lower-.5,y)*ramp(height+9.,height-4.,y)
        reach*=ramp(14.,2.,edge-x*side)*ramp(38.,13.,abs(axis-zz))
        reach*=ramp(2.,11.,dist)
        motion[ids]+=side*reach*np.interp(y,rows,trend)
        bounds.append([side,lower,height])
    if not bounds:return dict(accepted=False,reason='No supported residual')
    # Preserve the surrounding edge lengths, including the attachment.
    f,_,tag=islands()
    a,b=f.ravel(),np.roll(f,1,1).ravel()
    length=np.linalg.norm(original[a]-original[b],axis=1)
    use=(length>.0001)&(abs(motion[a]-motion[b])>1.e-5)
    alpha=1.
    while alpha>.24:
        fit.v[:,0]=original[:,0]+.01*alpha*motion
        ratio=np.linalg.norm(fit.v[a[use]]-fit.v[b[use]],axis=1)/length[use]
        if np.all((ratio>.78)&(ratio<1.24)):break
        alpha*=.77
    final,_=render(fit,rows,mask.shape)
    before,after=(loss(estimate,goal,support) for estimate in [initial,final])
    accepted=alpha>.24 and before-after>.05
    if not accepted:fit.v[:]=original
    return dict(accepted=bool(accepted),beforeMm=before,afterMm=after,intervals=bounds,
                peakMm=np.max(abs(fit.v-original))*100.)
