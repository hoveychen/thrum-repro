"""Track both nasolabial folds in each smile. The path accounts for the
turn around the lip corner. Its broad form affects the cage and the narrow
valley drives tangent-space relief in the actual moving UV map.
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d
from functools import lru_cache
from base import unit,ramp,catmull
from raster import read,sample
from oral_fields import fields
from multifit import depth_axis
from pathlib import Path
import json

def remap(fit,k):
    pose=fit.studies[k]
    M=np.array(pose.get('mouthMatrix',pose['matrix']))
    m=pose['mouth']
    xx=(m['right']+m['left'])*.5
    source=fit.d/pose['source']
    rgb=read(source)
    luma=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
    a=fields(fit.d,k)
    if a is None:
        file=fit.d/(k+'-normal.png')
        a=(unit((read(file).astype('f')/127.5-1)*np.float32([-1,1,1])),None) if file.is_file() else (None,None)
    n,z=a
    return xx,m,luma,n,z,M

def solve(fit,k,debug=False):
    if not hasattr(fit,'foldPaths'):fit.foldPaths={}
    if k in fit.foldPaths and not debug:return fit.foldPaths[k]
    xx,m,image,n,z,M=remap(fit,k)
    # Search all plausible paths, minimizing departure from the expected
    # cheek topology. A moving crease seldom lies on a straight line.
    luma=lambda s:cv2.GaussianBlur(image,(0,0),s)
    value=(luma(11.)-luma(1.95))/22.
    if n is not None:
        # A valley is a negative horizontal normal derivative.
        nx=cv2.GaussianBlur(n[:,:,0],(0,0),3.7)
        if np.mean(nx[:,900:990])>np.mean(nx[:,1050:1150]):nx=-nx
        curvature=-cv2.Sobel(nx,cv2.CV_32F,1,0)*4.65
        value+=np.clip(curvature,-.5,1.3)*.65
    if z is not None:
        rel=cv2.GaussianBlur(z,(0,0),9.2)-cv2.GaussianBlur(z,(0,0),2.8)
        sigma=np.clip(np.std(rel[1150:1630,600:1450]),.004,.17)
        value+=.17*np.clip(rel/sigma,-1,1)
    traces={}
    half=m['width']*.5
    overview=cv2.cvtColor(image.astype('B'),cv2.COLOR_GRAY2RGB) if debug else None
    h=np.linspace(29.,-27.,181)
    off=np.linspace(-9,9,121)
    for sign,ix in ((1,-1),(-1,0)):
        mid=(m['lips'][1][ix]+m['lips'][2][ix])*.5
        coeff=ramp(.97,1.32,m['width']/fit.studies['neutral']['mouth']['width'])
        # Reduce local search at anatomical junctions to avoid following
        # the nostril, inner lip margin, corner shadow or an upper tooth.
        raw=np.interp(h,[-27,-15,-7,0,6,12,22,27],
                      [half-6,half-.8,half+3,half+5.9,half+6.6,half+3.,22.,17.])
        prior=gaussian_filter1d(raw,7)+(1-coeff)*ramp(22.,7.,h)*-.81
        x=prior[:,None]+off
        y=np.broadcast_to(mid+h[:,None],x.shape)
        to_px=lambda x,y:(np.stack([xx+sign*x,y],axis=-1)-M[2])@np.linalg.inv(M[:2])
        pix=to_px(x,y)
        val=np.clip(sample(value,pix),-.62,2.4)
        limit=half+1.75-np.where(h>3.,(h-3.)*.55,-(h-3.)*.23)
        loss=.0205*off[None]**2-val+.63*np.maximum(0,limit[:,None]-x)**2
        steps=(off[:,None]-off[None,:])**2*5.1
        cost=loss[0]
        memory=[]
        for row in loss[1:]:
            prev=cost[:,None]+steps
            memory.append(prev.argmin(axis=0))
            cost=row+prev.min(axis=0)
        trace=[cost.argmin()]
        for back in memory[::-1]:trace.append(back[trace[-1]])
        choose=np.array(trace[::-1])
        bx=gaussian_filter1d(prior+off[choose],3.7)
        signal=gaussian_filter1d(np.maximum(0,val[np.arange(len(h)),choose]),5.5)
        signal=ramp(.05,1.12,signal)
        # Keep contact with the cheek below the dimple even where
        # foreshortening and glints break the observed line into sections.
        signal=.67*signal+.33*gaussian_filter1d(signal,14)
        signal*=ramp(-27.,-11.,h)*ramp(29.,18.,h)
        # Sample across the fold, perpendicular to its tangent. Separate
        # the narrow contact at the sulcus from the surrounding depression.
        # Luminance ratios measure support only. No RGB from the lit image
        # is copied into the atlas. Reject a tooth or a dark commissure on
        # the medial side by using both shoulders, weighted laterally.
        tangent=np.gradient(bx,h)
        u=np.linspace(-5.4,5.4,85)
        du=u[None,:]/np.hypot(1.,tangent[:,None])
        grid=to_px(bx[:,None]+du,(mid+h)[:,None]-tangent[:,None]*du)
        lum=gaussian_filter1d(sample(image,grid),3.,axis=0)
        low=np.quantile(lum[:,abs(u)<.66],.18,axis=1)
        outer=np.quantile(lum[:,u>3.32],.58,axis=1)
        inner=np.quantile(lum[:,u<-3.32],.53,axis=1)
        baseline=np.maximum(34.,outer+.34*np.clip(inner-outer,-35.,31.))
        midtone=np.median(lum[:,(abs(u)>.94)&(abs(u)<2.13)],axis=1)
        contrast=gaussian_filter1d(np.clip(1.-low/baseline,0.,.86),3.2)
        broad=gaussian_filter1d(np.clip(1.-midtone/baseline,0.,.61),3.2)
        traces[sign]=np.c_[xx+sign*bx,mid+h,signal,contrast,broad][::-1].copy()
        if debug:
            for j,(u,v) in enumerate(to_px(bx,mid+h)):
                col=tuple(int(x) for x in [252*(1-signal[j]),205*signal[j],173*signal[j]])
                cv2.circle(overview,(round(u),round(v)),2,col,-1,cv2.LINE_AA)
    if debug:
        center=np.array([xx,np.mean(np.array(m['lips'])[1:3,20])])
        cx,cy=np.rint((center-M[2])@np.linalg.inv(M[:2])).astype(int)
        cv2.imwrite(str(fit.cache/('crease-'+k+'.jpg')),overview[cy-275:cy+250,cx-474:cx+474,::-1])
    fit.foldPaths[k]=traces
    return traces

def distance(traces,xy,details=False):
    x,y=xy[:,:2].T
    dist=np.zeros(len(y));strength=np.zeros_like(dist)
    contrast=np.zeros_like(dist);spread=np.zeros_like(dist)
    for sign,t in traces.items():
        on=x*sign>=0
        xx,yy,w,c,b=t.T
        s=gaussian_filter1d(np.gradient(xx,yy),2.)
        ortho=1/np.hypot(1.,np.interp(y[on],yy,s))
        dist[on]=(x[on]-np.interp(y[on],yy,xx))*sign*ortho
        strength[on]=np.interp(y[on],yy,w,left=0,right=0)
        contrast[on]=np.interp(y[on],yy,c)
        spread[on]=np.interp(y[on],yy,b)
    if details:return dist,strength,contrast,spread
    return dist,strength*(.25+.75*ramp(.035,.57,contrast+.4*spread))

def fit_volume(fit,posed,ids,k):
    local=posed[ids]
    trace=solve(fit,k,debug=True)
    dist,w=distance(trace,local)
    guard=ramp(-28.,-13.,local[:,2])
    _,certainty,contrast,broad=distance(trace,local,details=True)
    gain=(.75+.39*ramp(.09,.43,broad))*w*guard
    if k in ('compress','anger'):
        # A resting crease remains visible even when the mouth is closed.
        # Fit only the additional pressure in this exposure.
        _,stable,restDepth,_=distance(solve(fit,'neutral'),local,details=True)
        gain*=ramp(.027,.32,certainty*contrast-.63*stable*restDepth)
        gain*=ramp(-8.,-19.,local[:,1])*ramp(12.,21.,abs(local[:,0]))
    # Push out the cheek pad. Conserve the inner soft tissue roll.
    rise=1.81*np.exp(-((dist-6.1)/8.14)**2)-1.21*np.exp(-(dist/3.24)**2)
    result=posed.copy()
    result[ids,2]+=rise*gain
    result[ids,1]+=.58*gain*np.exp(-((dist-9.)/8.4)**2)
    return result

def anchor(fit,mesh,ids,faces,lod):
    """Fit the cheek pad and valley on the final, subdivided head.

    The cage solve distributes the broad motion. The valley is narrower
    than one cage edge in some regions. Bind its residual to the path in
    each expression camera, keeping the lip seal and dental envelope fixed.
    """
    from lip_rings import BOOTH
    from articulation import pose_weights,normalised
    from character_fit import value
    from conform import neighbor
    free=np.ones(len(ids))
    for j in range(10):
        free[np.searchsorted(ids,np.asarray(BOOTH)[:,j])]=ramp(5.4,9.,j)
    if not lod:free=catmull(len(ids),faces)[0]@free
    W=neighbor(len(mesh.v),mesh.f)
    rest=normalised(fit,mesh.v)
    surface=ramp(-34.,-13.,rest[:,2])*ramp(11.,20.,abs(rest[:,0]))
    gain=value(fit,'softTissue.creaseGain',1.)
    for key in ('closedSmile','gentle','full','laugh','stretch','compress','anger'):
        target='__'+key
        if target not in mesh.shapes or 'source' not in fit.studies.get(key,{}):continue
        w=pose_weights()[key]
        p=normalised(fit,mesh.v+sum(d*w[k] for k,d in mesh.shapes.items() if k in w))
        x,y,z=p.T
        dist,confidence=distance(solve(fit,key),p)
        visible=surface*ramp(-38.,-20.,z)*ramp(13.,22.,abs(x))
        force=confidence*visible*min(1.3,gain)
        if key in ('compress','anger'):
            # Pressed lips do not imply a relaxed cheek. Limit the roll to
            # the observed increase over the resting fold at that height.
            _,certainty,depth,_=distance(solve(fit,key),p,details=True)
            _,base,restDepth,_=distance(solve(fit,'neutral'),rest,details=True)
            pressure=ramp(.035,.31,certainty*depth-.58*base*restDepth)
            force*=pressure*ramp(-7.,-17.,y)
        # Preserve the crest on the medial side of the groove. The lateral
        # pad rolls up and forward, with the largest move off the lip axis.
        bank=np.exp(-((dist-6.2)/6.7)**2)
        valley=np.exp(-(dist/(2.05 if not lod else 3.))**2)
        ledge=np.exp(-((dist+3.45)/2.9)**2)
        change=np.c_[np.sign(x)*(.51*bank-.16*valley),
                     1.26*bank+.16*ledge,
                     2.34*bank+.39*ledge-1.53*valley]
        change*=force[:,None]
        if not lod:
            from cheek_lines import relief
            change+=relief(fit,key,p)*min(1.3,gain)
        mix=.13 if not lod else .19
        change=((1.-mix)*change+mix*(W@change))*free[:,None]
        mesh.shapes[target]+=(.01/w[target])*change


if __name__=='__main__':
    from conform import conform
    import sys
    for name in sys.argv[1:]:
        fit=conform(name)
        for k in ('full','stretch','gentle','laugh','closedSmile'):solve(fit,k,True)

