"""Fit angular change in visibility and transverse softness of active smile folds."""
import numpy as np, cv2
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from base import triangles,ramp
from articulation import normalised,pose_weights
from raster import read,raster,sample,interp
from commissure import solve,distance
from virtual_camera import registration
from observations import points

# This coefficient chart occupies a reserved area of the expression atlas.
# Its lip-side corner is well away from the seam with the eyebrow strip.
TURN=dict(rect=[.34,.565,.32,.20],width=384,height=224,row=0,neutral=128,scale=127,
          source='obliqueLeft',referenceAngle=47)

def position(fit,m,k):
    w=pose_weights()[k]
    return normalised(fit,m.v)+sum(100*d*a for j,a in w.items()
                                 if a and (d:=m.shapes.get(j)) is not None)


def plane(fit,m,k,rate=8):
    """Return XYZ on the visible cheek for each projected XY."""
    p=position(fit,m,k)
    z=raster(p*[rate,-rate,1]+[80*rate,35*rate,0],triangles(m.f),160*rate,150*rate)[2]
    def xyz(q):return np.c_[q,sample(z,q*[rate,-rate]+[80*rate,35*rate])]
    return xyz


def axis(fit,m,k,camera,sign=1,ref=False):
    """Reproject the measured groove. Correct small shifts of the observed
    near cheek using the visible corner of the mouth and the nasal wing.
    """
    xx,yy,*_=solve(fit,k)[sign].T
    xy=np.c_[xx,yy]
    level=yy-(yy.mean()-1.)
    idx=(level>-20.)&(level<23.)
    if camera=='front':return xy[idx],level[idx]
    xyz=plane(fit,m,k)
    curve=xyz(xy)
    file,R,M=registration(fit,k,camera)
    goal=curve@R[:2].T
    if ref:
        mark=points(file)
        ids=[291,327]
        if mark is not None and len(mark)>max(ids) and np.isfinite(mark[ids]).all():
            p3=xyz(np.array(fit.studies[k]['landmarks'])[ids])
            shift=mark[ids]@M[:2]+M[2]-p3@R[:2].T
            align=np.clip(shift,-6.,6.)
            u=ramp(0,21,level)[:,None]
            goal+=.80*((1.-u)*align[0]+u*align[1])
    return gaussian_filter1d(goal,3.,axis=0)[idx],level[idx]


def cross(axis,u,sign=1.):
    v=np.gradient(axis,axis=0)
    v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),.0001)
    n=sign*np.c_[v[:,1],-v[:,0]]
    return axis[:,None,:]+u[None,:,None]*n[:,None]

def select(a,u,h,span=4.2):
    """Track a continuous valley on a rectified strip at 10 samples/mm."""
    v=gaussian_filter(a,(2.3,1.9))
    def curvature(j):return (.5*(np.roll(v,-j,1)+np.roll(v,j,1))-v)
    salience=.61*curvature(14)+.49*curvature(30)+.27*curvature(6)
    salience*=ramp(span+.3,span-.1,abs(u))[None,:]
    found=np.where(abs(u)<span)[0]
    x=u[found]
    # Penalize excursions into the dark oral aperture.
    allowed=-2.-np.clip((h-7)*.53,0.,1.9)
    loss=.008*(x**2)[None]+.135*np.maximum(0.,allowed[:,None]-x)**2-np.clip(salience[:,found],-.32,.45)
    mem=[]
    cost=loss[0]
    step=1.3*(x[:,None]-x[None,:])**2
    for row in loss[1:]:
        q=cost[:,None]+step
        mem.append(q.argmin(0));cost=q.min(0)+row
    path=[np.argmin(cost)]
    for prev in mem[::-1]:path.append(prev[path[-1]])
    shifts=gaussian_filter1d(x[path[::-1]],1.78)
    return shifts

def peaks(lum):
    """Log contrast at 0.8, 2.5 and 4.7 model mm on either side."""
    sm=gaussian_filter(lum,(2.5,1.3))
    mid=sm.shape[1]//2
    mean=sm[:,mid-2:mid+3].mean(1)
    def contrast(band):
        low=sm[:,mid-band-2:mid-band+3].mean(1)
        high=sm[:,mid+band-2:mid+band+3].mean(1)
        return (.5*(low+high)-mean)
    line=contrast(8)
    ridge=contrast(25)
    bank=contrast(47)
    return np.c_[line,ridge,bank]

def evidence(fit,m,k,camera,sign):
    reg=registration(fit,k,camera)
    if reg is None:return
    file,R,M=reg
    if not file.exists():return
    if camera=='front':
        M=np.array(fit.studies[k].get('mouthMatrix',M))
    if not np.isfinite(M).all() or abs(np.linalg.det(M[:2]))<1.e-10:return
    curve,h=axis(fit,m,k,camera,sign,True)
    if not np.isfinite(curve).all() or abs(curve).max()>145:return
    im=read(file)
    lum=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f')
    log=np.log(lum+12.)
    inv=np.linalg.inv(M[:2])
    pixels=lambda xy:(xy-M[2])@inv
    u=.1*np.arange(-130,131)
    grid=pixels(cross(curve,u,sign))
    if not np.all((grid>=1)&(grid<np.array(lum.shape[::-1])-2)):return
    v=sample(log,grid)
    loc=select(v,u,h,span=1.62 if camera=='front'else 5.3)
    line=curve+(cross(curve,np.ones(1),sign)[:,0]-curve)*loc[:,None]
    probes=pixels(cross(line,np.arange(-60,61)*.1,sign))
    strength=peaks(sample(log,probes))
    return h,gaussian_filter1d(strength,5.2,axis=0)

def apply(fit,m,atlas):
    # A wider future UV layout must never be overwritten by this extension.
    if (atlas[:242]!=128).any():return {}
    from strain import ACTIONS,RECT,SIZE
    v,uv,n,t,hand,tri,vi=m.frame()
    # Reserve a soft coefficient chart in the unused 224 rows.
    anchor=np.array(TURN['rect'][:2])
    scale=np.array([TURN['width'],TURN['height']])/TURN['rect'][2:]
    pixels=(np.c_[uv[:,0],1.-uv[:,1]]-anchor)*scale-.5
    i,b,_=raster(np.c_[pixels,n[:,2]],tri,384,224)
    y,x=np.where(i>=0)
    pull=lambda q:interp(q.astype('f'),tri,i[y,x],b[y,x])
    mask=ramp(0.,.42,pull(n)[:,2])*ramp(1.,11.,np.minimum.reduce([y,x,223-y,383-x]))
    log={}
    lo=np.floor((anchor-RECT[:2])/RECT[2:]*SIZE).astype(int)
    hi=np.ceil((anchor+TURN['rect'][2:]-RECT[:2])/RECT[2:]*SIZE).astype(int)
    patch=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
    j,kx=np.mgrid[patch]
    xy=(np.stack([kx,j],2)+.5)/SIZE*RECT[2:]+RECT[:2]
    for channel,k in enumerate(ACTIONS):
        if k not in fit.studies or fit.studies[k].get('obliqueMm',0)>4.4:continue
        ref=evidence(fit,m,k,'oblique',1)
        if ref is None:continue
        pos=position(fit,m,k)
        arr=pull(pos[vi])
        trace=solve(fit,k)
        d,_=distance(trace,arr)
        soft=np.zeros((224,384),'f')
        shaded=np.zeros((224,384),'f')
        raw={}
        # Only one oblique expression is available. Use its falloff as a
        # shared prior, then condition each side on its own frontal arc.
        for sign in (-1,1):
            guide=evidence(fit,m,k,'front',sign)
            if guide is None:continue
            h,val=guide
            cross,mid,outer=val.T
            small,broad,bank=ref[1].T
            # Use two scales so that weak short filaments in a beard
            # cannot dominate the roll of the cheek under the corner.
            seen=np.maximum(.0,.63*broad+.37*small)
            head=np.maximum(.0,.63*mid+.37*cross)
            wide=ramp(.78,.28,cross/np.maximum(mid,.066))*ramp(.071,.37,mid)
            # If the near camera still sees the sharp line, retain some
            # pressure after the flank turns toward the light.
            more=ramp(.075,.31,seen-.24*head)
            surf=ramp(.014,.34,head)
            loss=(.80+.19*surf-.62*more)
            loss=np.clip(loss,.14,.98)
            yy=trace[sign][:,1]
            h0=yy.mean()-1.
            keep=arr[:,0]*sign>0
            rel=arr[keep,1]-h0
            r=lambda v:np.interp(rel,h,v)
            taper=ramp(25.,18.,rel)*ramp(-24.,-16.,rel)
            turn=ramp(11.4,4.,abs(d[keep]))*mask[keep]*taper
            shaded[y[keep],x[keep]]=r(loss)*turn
            soft[y[keep],x[keep]]=(.56*r(wide)+.036*ramp(.3,.55,r(head)))*turn
            names=('frontFine','frontMid','obliqueFine','obliqueMid','broadSupport','falloff')
            raw[int(sign)]={name:round(float(np.mean(e[(h>2)&(h<17)])),4)
                            for name,e in zip(names,(cross,mid,small,broad,wide,loss))}
        if not raw:continue
        before=atlas[:SIZE,:,channel].astype('f')
        blurred=cv2.GaussianBlur(before,(0,0),4.3)
        q=sample(soft,(xy-anchor)*scale-.5)
        atlas[:,:,channel][patch]=np.clip(np.rint(before[patch]+q*(blurred[patch]-before[patch])),1,254).astype('B')
        atlas[:224,:384,channel]=np.rint(128+127*cv2.GaussianBlur(shaded,(0,0),1.41)).clip(1,255).astype('B')
        log[k]=raw
    return log

