"""Extract dorsal tongue microdetail from the subject's segmented mouth study."""
import numpy as np
from PIL import Image
import cv2
from base import unit,ramp
from raster import read

def papillae(fit,size=768):
    cfg=fit.cfg['dentition']
    rng=np.random.default_rng(cfg.get('seed',20))
    path=fit.d/'maps'
    image=read(fit.d/'mouth-study.png')
    r,g,b=read(fit.d/'mouth-mask.png').transpose(2,0,1)
    valid=((r>169)&(g<58)&(b>169)).astype('B')
    valid=cv2.erode(valid,np.ones((23,23),'B'))
    Y,X=np.mgrid[0:1:size*1j,0:1:size*1j].astype('f')
    if valid.sum()>2000:
        yy,xx=np.where(valid)
        a,b=np.quantile(xx,[.055,.945])
        xm=a+(b-a)*X
        ix=np.flatnonzero(valid.max(0))
        start=valid.argmax(0)[ix]
        end=len(valid)-1-valid[::-1].argmax(0)[ix]
        top,base=[np.interp(xm,ix,col) for col in (start,end)]
        ym=top+(.04+.919*Y)*(base-top)
        ref=cv2.remap(image,xm.astype('f'),ym.astype('f'),cv2.INTER_CUBIC).astype('f')
        color=np.median(ref[(Y>.46)&(Y<.88)],0)
        ref=cv2.cvtColor(ref,cv2.COLOR_RGB2GRAY)
        local=np.clip(ref-cv2.GaussianBlur(ref,(0,0),5.2),-25,24)
    else:
        color=np.array([188,98,100]);local=np.zeros_like(Y)
    # A muted base, subtle groove and coarser papillae at the rear. Leave
    # saliva highlights to the dielectric BRDF so they follow the key.
    noise=rng.standard_normal(Y.shape).astype('f')
    grain=cv2.GaussianBlur(noise,(0,0),1.25)*21
    rough=cv2.GaussianBlur(noise,(0,0),6.)*84
    line=(X-.5-.005*np.sin(9*Y))
    groove=np.exp(-(line/.042)**2)*ramp(1.,.32,Y)
    h=local*.61+grain*.72+rough*.395
    base=.31*np.clip(color, [142,72,65],[195,119,124])+.69*np.array([201,108,105])
    rgb=base+h[:,:,None]*1.18+rough[:,:,None]*[.18,.27,.25]
    rgb*=1-.14*groove[:,:,None]
    normal=np.dstack([-cv2.Sobel(h,cv2.CV_32F,j,1-j,ksize=3)*.0084 for j in (1,0)]+[np.ones_like(h)])
    Image.fromarray(rgb.clip(0,255).astype('B')).save(path/'tongue.jpg',quality=97,subsampling=0)
    Image.fromarray((127.5*unit(normal)+127.5).astype('B')).save(path/'tongue-n.jpg',quality=96,subsampling=0)

def dorsum(fit,v):
    """Use the breadth and groove in the segmented dorsal surface as priors.
    The pressure of the dental arcade bounds widening in the anterior mouth.
    """
    from character_fit import value
    from oral_fields import fields
    x,y,z=v.T
    envelope=value(fit,'tongue.visibleEnvelope',[31,10])
    source=fields(fit.d,'mouth-study')
    dip=1.
    if source and (fit.d/'mouth-mask.png').exists():
        normal,depth=source
        mask=read(fit.d/'mouth-mask.png')
        visible=(mask[:,:,0]>150)&(mask[:,:,2]>150)&(mask[:,:,1]<84)
        if visible.sum()>1500:
            iy,ix=np.where(visible)
            xs=(ix-np.median(ix))/np.ptp(ix)
            ys=(iy-np.median(iy))/np.ptp(iy)
            mid=(abs(xs)<.047)&(ys>-.22)&(ys<.22)
            sides=(abs(xs)>.095)&(abs(xs)<.186)&(ys>-.22)&(ys<.22)
            if mid.sum()>20 and sides.sum()>60:
                mag=abs(normal[iy,ix,0])
                dip=np.clip(1.02+2*(np.median(mag[mid])-np.median(mag[sides])),.64,1.52)
                if depth is not None:
                    d=depth[iy,ix]
                    dip+=.175*np.clip((np.median(d[sides])-np.median(d[mid]))/max(.004,np.std(d)),-1.,1.)
    dip*=value(fit,'tongue.sulcus',1.)
    groove=np.exp(-((x+.48*np.sin(z*.12))/3.25)**2)
    y-=(dip-1.)*groove*1.41*ramp(-26.,-39.,z)
    x*=1.+np.clip(.5*envelope[0]/16.97-1.,-.08,.078)*ramp(-47.,-65.,z)
    return dip

def posture(fit,v,delta):
    from articulation import pose_weights
    from character_fit import value
    from scipy.ndimage import gaussian_filter1d
    width,height=value(fit,'tongue.visibleEnvelope',[31.,10.])
    home=(fit.dental_origin[1]-fit.eye_y)*100
    x,y,z=v.T
    # Match the visible dorsal contour in actual open expressions. The
    # posterior two thirds support the roll independently from the tip.
    for key,pose in fit.studies.items():
        m=pose['mouth']
        area=np.array(m.get('regions',{}).get('tongue',[]))
        if len(area)<6 or m['aperture']<8 or m.get('tongueFraction',0)<.065:continue
        weights=pose_weights()[key]
        name='__'+key
        strength=weights.get(name,0.)
        if strength<.5:continue
        p=v+100*sum(delta[k]*w for k,w in weights.items() if k in delta)
        col=np.linspace(-width*.5,width*.5,33)
        highest=np.array([max([-43.,*p[abs(p[:,0]-at)<1.9,1]]) for at in col])
        target=gaussian_filter1d(np.interp(col,area[:,0],area[:,1])-home,1.55)
        # Occlusion by the upper teeth turns the observed edge into a
        # lower bound on the height of the tongue.
        err=gaussian_filter1d(np.clip(target+.47-highest,-2.5,5.75),1.85)
        rise=np.interp(p[:,0],col,err)
        side=ramp(9,17,abs(x))
        shift=ramp(-32,-56,z)*(.76+.22*ramp(-8,1,y))
        curve=np.exp(-((z+31)/12)**2)
        lift=rise*shift+curve*(1.-.94*side)*np.clip(.21*height,.52,3.18)
        zmove=(1.34+.076*height)*np.exp(-((z+36)/16.)**2)*(1.-side)
        delta[name]=delta.get(name,0.)+np.c_[np.zeros(len(v)),lift,zmove]*.01

def mucosa(fit,i,tint):
    """Taper the wide HM08 pharynx into the buccal corridor.
    Vertices on the free lip rim stay in exact correspondence with the skin.
    """
    from character_fit import value
    width=value(fit,'teeth.visibleArchWidth',50.)*.5
    p=(fit.v[i]-fit.dental_origin)*100
    x,y,z=p.T
    amp=ramp(-27,-43,z)*ramp(-88,-68,z)*ramp(16,30,abs(x))
    amp*=ramp(32.,14.,abs(y))
    bound=width+4.4-7.*ramp(-46,-68,z)
    excess=.5*(abs(x)-bound+np.hypot(abs(x)-bound,2.1))
    x-=np.sign(x)*amp*excess
    # A thin area of cheek stays visible across the entire smile.
    # It receives scattered light even when the molars occlude the key.
    side=ramp(10.,29.,abs(x))
    vis=.056+.235*ramp(-88.,-39.,z)+.56*side*ramp(-102.,-66.,z)
    vis*=.81+.19*ramp(26.,6.,abs(y))
    c=vis[:,None]*[1.,.86,.87]
    return p*.01+fit.dental_origin,.18*tint+.82*c


def roll_evidence(fit):
    """Estimate the transverse slope of the tongue from multiple studies.

    Integrate the *paired* camera normal slopes. Depth in these crops is
    relative, so use its continuity to reject edges onto enamel, never to
    measure millimetres. A one-sided highlight or a single straight study
    cannot set the roll. Positive slope points away from the midline.
    """
    from oral_fields import panel
    from raster import sample
    traces=[]
    u=np.linspace(.075,.875,9)
    for k in ('A','jaw','laugh','stretch'):
        mouth=fit.studies.get(k,{}).get('mouth',{})
        region=np.array(mouth.get('regions',{}).get('tongue',[]))
        if len(region)<9 or mouth.get('confidence',0)<.58 or mouth.get('tongueFraction',0)<.06:continue
        X,Y,Z=region.T
        if not (np.all(np.diff(X)>0) and min(-X[0],X[-1])>9.):continue
        data=panel(fit,k)
        if data is None:continue
        normal,depth,project=data
        span=np.array([max(-X[0],9.),max(X[-1],9.)])
        if max(span)/min(span)>1.45:continue
        # A small area around each station is more stable than a single
        # texel near a salivary reflection or imperfect segmentation.
        sign=np.array([-1.,1.])[:,None,None,None]
        x=(span[:,None,None,None]*sign)*(u[None,:,None,None]+np.linspace(-.036,.036,7)[None,None,:,None])
        hi,lo=np.interp(x,X,Y),np.interp(x,X,Z)
        y=lo+(hi-lo)*np.linspace(.19,.8,17)
        x=np.broadcast_to(x,y.shape)
        px=project(np.c_[x.ravel(),y.ravel()])
        n=sample(normal,px).reshape(*x.shape,3)
        ok=(hi-lo>2.42)&(n[...,2]>.235)&(n[...,1]>-.03)
        if depth is not None:
            z=sample(depth,px).reshape(x.shape)
            ok&=abs(z-np.median(z,axis=(2,3),keepdims=True))<.055
        slopes=n[...,0]*sign/np.maximum(n[...,2],.37)
        median=np.zeros((2,len(u)))
        valid=np.mean(ok,axis=(2,3))>.27
        for side,i in zip(*np.where(valid)):
            median[side,i]=np.median(slopes[side,i][ok[side,i]])
        active=np.all(valid,axis=0)
        if active.sum()<6 or active[-3:].sum()<2:continue
        trace=np.interp(u,u[active],np.mean(median,axis=0)[active])
        # Only transfer a turn measured on both flanks. A sloping image
        # plane alone would have opposite signed slopes in the two halves.
        shoulder=np.median(median[:,active& (u>.565)],axis=1)
        if np.min(shoulder)<.15 or trace[-3:].mean()-trace[:3].mean()<.39:continue
        traces.append(dict(pose=k,slopes=trace.clip(-.75,1.87).round(4).tolist(),
                           support=int(active.sum()),relativeDepth=depth is not None))
    if len(traces)<2:return dict(shape=[],observations=traces)
    average=np.median([r['slopes'] for r in traces],axis=0)
    return dict(shape=np.c_[u,average].round(5).tolist(),observations=traces)


def cleft(fit):
    """Estimate the dorsal groove only from repeatable, visible evidence.

    Each capture may shift or stretch the tongue. Follow the central dip
    between the two shoulders in local mm. The independent camera normal
    and relative depth fields support shape, never absolute scale.
    """
    from scipy.ndimage import gaussian_filter1d
    from crown_study import face_patch
    from oral_fields import panel
    from raster import sample
    traces=[]
    for key in ('jaw','laugh','stretch','A'):
        p=fit.studies.get(key)
        if not p:continue
        region=np.array(p['mouth'].get('regions',{}).get('tongue',[]))
        if len(region)<8:continue
        x,hi,lo=region.T
        center=abs(x)<6.
        if center.sum()<5 or x.min()>-6. or x.max()<6.:continue
        top=np.percentile(hi[center],35)
        bottom=np.percentile(lo[center],65)
        if top-bottom<3.2:continue
        u=np.linspace(-8.,8.,161)
        y=top-(top-bottom)*np.linspace(.17,.62,41)
        light=face_patch(fit,p,u,y).astype('f')@[.213,.715,.072]
        profile=gaussian_filter1d(np.median(light,0),3.7)
        # Compare against a softly sloping surrounding plane. A glint
        # on one shoulder is poor evidence that the valley is deep.
        response=np.zeros_like(profile)
        for i in np.flatnonzero(abs(u)<2.65):
            left=np.median(profile[i-41:i-19])
            right=np.median(profile[i+19:i+41])
            support=.58*min(left,right)+.21*(left+right)
            response[i]=max(0.,1.-profile[i]/max(support,1.)) if support>19. else 0.
        i=response.argmax()
        if response[i]<.048:continue
        half=response[i]*.5
        a=i;b=i
        while response[a-1]>half:a-=1
        while response[b+1]>half:b+=1
        width=np.clip((u[b]-u[a]+.1)/1.665,.57,1.98)
        side=0.;depth_score=0.
        block=panel(fit,key)
        if block:
            normal,depth,project=block
            at=np.c_[np.tile(u[i]+np.array([-2.,-.94,0.,.94,2.]),len(y)),np.repeat(y,5)]
            pixels=project(at)
            n=sample(normal,pixels).reshape(-1,5,3)
            # Surface normals point toward one another on a concavity.
            side=np.median(n[:,1,0]-n[:,3,0])
            if depth is not None:
                z=sample(depth,pixels).reshape(-1,5)
                dz=.5*(z[:,0]+z[:,-1])-z[:,2]
                depth_score=np.median(dz)/max(.003,np.std(z))
        trust=np.clip(.54+side*.89+depth_score*.18,.24,.92)
        traces.append(dict(pose=key,centerMm=float(u[i]),widthMm=float(width),
                           contrast=float(response[i]),normalSlope=float(side),
                           depthScore=float(depth_score),support=float(trust)))
    if len(traces)<2:return dict(shape=[0.,1.24,.15],observations=traces)
    offsets,widths,values,weights=np.array([[r[k] for k in ('centerMm','widthMm','contrast','support')] for r in traces]).T
    mid=np.median(offsets)
    weights*=np.exp(-.5*((offsets-mid)/1.32)**2)
    amount=np.clip((weights.sum()-.32)/1.18,0.,1.)
    anchor=np.average(offsets,weights=weights)
    span=np.average(widths,weights=weights)
    strength=np.average(values,weights=weights)
    shape=[float(np.clip(anchor*amount,-1.7,1.7)),float(np.clip(1.13+(span-1.13)*amount,.69,1.88)),
           float(np.clip(.13+(strength-.13)*amount,.07,.39))]
    return dict(shape=shape,observations=traces)

