"""Cross-check the visible nasal aperture on the subdivided surface.

Use local colour contrast for the visible rim, and silhouette/normal
consistency in the initial cartilage fit. A shaded opening is an observation of
the visible wall. The full diameter of the passage remains an estimate.
"""
import cv2,numpy as np
from base import ramp
from raster import read,raster,interp
from nasal import RIM,WALL,CUP,pair,cavity,outer

RATE=7.
WIDTH=170
HEIGHT=120
GRID=np.stack(np.meshgrid(np.arange(WIDTH),np.arange(HEIGHT)),axis=2).astype('f')
CENTRE=np.float32([WIDTH/2,HEIGHT/2])
COORD=(GRID-CENTRE)/np.float32([RATE,-RATE])

def aperture(photo):
    """Select the strongest compact trough near a projected vestibule."""
    gray=cv2.cvtColor(photo,cv2.COLOR_RGB2GRAY).astype('f')
    soft=cv2.GaussianBlur(gray,(0,0),RATE*.26)
    skin=(soft<244.).astype('f')
    mean=lambda a:cv2.GaussianBlur(a,(0,0),RATE*3.1)
    pool=mean(skin)
    base=mean(skin*soft)/np.maximum(.02,pool)
    x,y=COORD.transpose(2,0,1)
    radius=(x/5.7)**2+(y/3.6)**2
    contrast=np.maximum(0,(base-soft)/np.maximum(64.,base))
    strength=np.percentile(contrast[radius<1.17],95.)
    if strength<.085:return
    darkness=contrast/max(.12,strength)
    gate=ramp(2.42,1.42,radius)*ramp(.3,.84,pool)
    probability=ramp(.31,.88,darkness)*gate
    count,labels,st,cent=cv2.connectedComponentsWithStats((probability>.13).astype('B'))
    if count<2:return
    value=np.exp(-radius)*probability
    which=np.argmax(np.bincount(labels.flatten(),value.flatten(),minlength=count)[1:])+1
    area=probability*(labels==which)
    mass=np.sum(area)/RATE**2
    if mass<1.8 or mass>100.:return
    trust=ramp(.07,.38,strength)*ramp(1.7,7.,mass)*ramp(97.,69.,mass)
    cx,cy=np.sum(area[:,:,None]*COORD,axis=(0,1))/area.sum()
    trust*=ramp(6.6,2.,abs(cx))*ramp(4.5,1.5,abs(cy))
    return area,float(trust)

def describe(alpha,sign):
    """Centroid, width, vertical extent, tilt, arch and area in mm."""
    p=alpha.ravel()
    total=p.sum()
    if total<.22:return np.zeros(7)
    p=p/total
    x,y=COORD.reshape(-1,2).T
    mx,my=np.sum(p*x),np.sum(p*y)
    x,y=x-mx,y-my
    sx,sy=np.sqrt(np.sum(p*x*x)),np.sqrt(np.sum(p*y*y))
    u=x/max(.26,sx)
    tilt=np.sum(p*u*y)
    bow=-np.sum(p*u*u*y)
    return np.array([mx*sign,my,4*sx,4*sy,tilt*sign,bow,total/RATE**2])

def response(tile):
    """Measure relative darkness of a visible wall and its surrounding rim."""
    found=aperture(tile)
    if not found:return
    mask,confidence=found
    x,y,w,h,tilt,bow,area=describe(mask,1)
    radius=np.linalg.norm((COORD-[x,y])/[max(1.,.5*w),max(.5,.5*h)],axis=2)
    luma=tile@np.float32([.2126,.7152,.0722])
    inside=luma[mask>.65]
    base=luma[(radius>1.3)&(radius<2.1)]
    if min(len(inside),len(base))<16:return
    dark,surround=map(float,map(np.median,(inside,base)))
    return dict(trust=round(float(confidence),3),width=round(float(w),2),
                       height=round(float(h),2),area=round(float(area),2),
                       dark=round(dark,2),surround=round(surround,2),
                       contrast=round(1.-dark/max(1.,surround),4))


def measure(fit,s,observations):
    from multifit import N
    samples=[]
    for o in observations:
        if not o.use or o.key not in ('front','left30','right30','left60','right60','west','east','below'):continue
        photo=read(fit.d/'front.png' if o.key=='front' else fit.d/'scan'/(o.key+'.png'))
        scale=photo.shape[0]/N
        px=o.px*scale
        for sign in (-1,1):
            side=o.r[2,0]*sign
            if side<-.04:continue
            base=s.cage[s.local[pair(RIM,sign)]].mean(0)
            center=(o.project(base[None])[0,:2]+.5)*scale-.5
            A=np.c_[np.eye(2)*(RATE/px),CENTRE-center*RATE/px]
            im=cv2.warpAffine(photo,A,(WIDTH,HEIGHT),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
            result=aperture(im)
            if result is None:continue
            area,trust=result
            if trust<.05:continue
            samples.append(dict(key=o.key,sign=sign,r=o.r,side=side,center=base,target=describe(area,sign),trust=trust,crest=crest(area)))
    return samples

def local(fit,s):
    p=s.v
    m=np.stack([s.stencil@np.where(fit.v[s.ids,0]*sign>0,cavity(len(fit.v))[s.ids],0.) for sign in [-1,1]],axis=1)
    ref=s.cage[s.local[317]]
    q=s.tri
    include=(np.abs(p[:,0])<.37)&(abs(p[:,1]-ref[1])<.27)&(p[:,2]>ref[2]-.26)
    tri=q[include[q].any(1)]
    ids,inv=np.unique(tri,return_inverse=True)
    return ids,inv.reshape(-1,3),m[ids]

def project(p,tri,d,item):
    xy=((p-item['center'])*100.)@item['r'].T
    xy[:,:2]=xy[:,:2]*[RATE,-RATE]+CENTRE
    q,b,_=raster(xy,tri,WIDTH,HEIGHT)
    i=int(item['sign']>0)
    inside=interp(d[:,i:i+1],tri,q,b)[:,:,0]
    return np.where(q>=0,ramp(.23,.48,inside),0.)

def modes(fit,s):
    from elastic import relax
    # Motions of the rim, alar roll and inner wall in the fixed anatomical
    # order of the template. The same motions are available on both sides.
    prior=np.array([.78,.84,1.,.51,.61,.08,.23,.44,0.,0.,0.,0.,0.,0.])
    lower=np.array([.25,.00,.05,-.28,.05,-1.,-.64,-.6,-1.2,-1.,-.8,-.52,-.68,-.31])
    upper=np.array([1.64,1.34,1.91,1.31,1.48,1.,1.26,1.52,1.35,.91,1.25,.52,.68,.31])
    amp=np.array([1.14,.80,.85,.82,.72,.66,.73,.88,.75,.82,.83,1.04,1.10,1.2])
    prior=np.r_[prior,.52,.06]
    lower=np.r_[lower,.04,-.83]
    upper=np.r_[upper,1.86,1.02]
    amp=np.r_[amp,.81,.85]
    n=len(prior)
    fixed=np.zeros(len(s.cage))
    data=np.zeros((len(fixed),3,n))
    for sign in (-1,1):
        ids=[s.local[pair(a,sign)] for a in (RIM,WALL,CUP,outer)]
        rim,wall,cap,wing=ids
        shift=np.zeros((12,3,n))
        # Rise of the wing, anterior support, pitch, width and medial roll.
        shift[:,1,0]=[-.15,-.25,-.27,-.23,-.04,.15,.57,1.12,1.61,1.71,1.,.36]
        shift[:,2,1]=[-.10,.12,.17,.52,.76,.98,1.08,1.12,1.14,1.06,.87,.17]
        shift[:,1,2]=[-.48,-.43,-.26,.21,.6,.77,.71,.55,.44,.28,.05,-.27]
        shift[:,0,3]=[.16,.27,.68,.67,.29,.12,-.36,-.56,-.63,-.69,-.61,-.23]
        shift[:,1,4]=[-.06,-.24,-.42,-.53,-.42,-.31,-.26,-.18,-.11,-.08,-.04,-.05]
        shift[:,2,4]=[.4,.51,.73,.51,.38,.14,.02,0.,0.,0.,0.,.14]
        shift[:,:,5:8]=np.eye(3)
        # Curvature of the alar arch and posterior sill, and the length
        # of the passage. Retain the photograph's mild side differences.
        shift[:,1,8]=[-.34,-.14,.14,.14,.08,-.09,-.49,-.55,-.08,.76,1.33,.58]
        shift[:,1,9]=[0.,.14,.55,.21,-.37,-.81,-.93,-.62,-.23,.14,.14,.04]
        shift[:,2,10]=[.58,.53,.27,-.24,-.45,-.58,-.59,-.41,-.27,.05,.22,.46]
        shift[:,0,11]=sign
        shift[:,1,12]=sign
        shift[:,:,13]=shift[:,:,2]*sign
        shift[:,1,14]=[-.68,-.46,.63,.79,-.08,-.53,-.65,-.48,.06,1.02,1.24,.07]
        shift[:,1,15]=[-.46,-.14,.11,-.39,-.17,.23,.62,.44,.30,.31,-.23,-.52]
        # Allow medial elevation to change the frontal slope without
        # retracting the full alar wing in the oblique views.
        shift[:,1,4]+=np.array([.14,.57,.67,.5,.21,-.01,-.16,-.24,-.26,-.17,-.07,0.])
        shift[:,0,:]*=sign
        shift=.57*shift+.215*(np.roll(shift,1,0)+np.roll(shift,-1,0))
        for indices,amount,w in ((rim,1.,1.3),(wing,.97,.74),(wall,.91,1.21)):
            fixed[indices]=w
            data[indices]=shift*amount
        fixed[cap]=.23
        data[cap]=shift.mean(0)
    rest=s.cage*100.
    delta=[]
    for move in data.transpose(2,0,1):
        delta.append((relax(rest,s.faces,rest+move,fixed,rings=5,steps=6)-rest)*.01)
    return np.array(delta),prior,lower,upper,amp


def residual(p,t,d,samples):
    loss=[]
    for sample in samples:
        a=project(p,t,d,sample)
        pred=describe(a,sample['sign'])
        # Allow for half-lit mucosa excluded by the trough detector.
        # These are capture heuristics, not physical measurements.
        actual=sample['target'].copy()
        if sample['key']=='front':
            actual[3]*=1.16
            actual[-1]*=1.2
        if sample['side']>.55:
            actual[-1]*=1.37
        diff=pred-actual
        # Shadows obscure the floor of a real passage. Give the
        # darkest central edge more authority than its total area.
        diff[-1]=np.sqrt(pred[-1])-np.sqrt(actual[-1])
        factor={'front':2.56,'below':.8,'east':.98,'west':.98}.get(sample['key'],1.)
        w=sample['trust']*factor
        loss.extend(np.array([.78,.86,.48,.83,2.3,1.8,.68])*np.clip(diff,-4.,4.)*w)
        if sample['key']!='below':
            peak=sample['crest'].copy()
            if sample['key']=='front':peak[1]*=1.2
            err=crest(a)-peak
            loss.extend(w*np.array([3.7,1.36,1.74])*np.clip(err,-1.7,1.7))
    return np.asarray(loss)

def optimise(fit,s,samples):
    from scipy.optimize import lsq_linear
    table,prior,low,high,amp=modes(fit,s)
    ids,t,d=local(fit,s)
    blend=np.array([s.stencil[ids]@m for m in table])
    def error(coef):
        v=s.v[ids]+np.einsum('i,ijk->jk',coef,blend)
        return residual(v,t,d,samples)
    def score(coef):
        return np.linalg.norm(np.r_[error(coef),amp*(coef-prior)])
    x=prior.copy()
    best=score(x)
    for it in range(4):
        r=error(x)
        A=np.array([(error(x+step)-error(x-step))/.26 for step in np.eye(len(x))*.13]).T
        smooth=.57+.28*it
        A=np.vstack([A,np.diag(amp),np.eye(len(x))*smooth])
        rhs=np.r_[-r,amp*(prior-x),x*0]
        dx=lsq_linear(A,rhs,bounds=(low-x,high-x)).x
        for rate in [1.,.54,.21]:
            q=x+dx*rate
            value=score(q)
            if value<best-1.e-5:break
        else:break
        x=q
        best=value
    delta=np.einsum('i,ijk->jk',x,table)
    return delta,x

def crest(mask):
    """Height of the top of the rim relative to both shoulders."""
    current=mask.sum(0)
    if current.sum()<.5:return np.zeros(3)
    y=COORD[:,:,1]
    center=np.sum(mask*y)/current.sum()
    mass=np.cumsum(current)/current.sum()
    columns=np.maximum(.00001,current)
    z=(mask*(y-center)).sum(0)/columns
    h=np.sqrt(np.maximum(0,(mask*(y-center)**2).sum(0)/columns-z*z))
    # Approximate upper and lower boundaries within each strip. A single
    # dark pore has too little mass to define either end of the opening.
    pos=np.array([.094,.51,.906])
    weights=np.exp(-((mass[None,:]-pos[:,None])/.108)**2)*current[None,:]
    weights/=np.maximum(.001,weights.sum(1,keepdims=True))
    high=weights@(z+1.24*h)
    low=weights@(z-.98*h)
    return np.array([high[1]-.5*(high[0]+high[2]),high[1]-low[1],low[1]-.5*(low[0]+low[2])])

def protect(s,delta):
    from deformation_quality import relax
    from conform import neighbor
    from scipy import sparse
    from base import triangles
    # Keep both the unsubdivided cage and the finest visible surface
    # well oriented. The coarse LOD uses a subset of this same stencil.
    count=len(s.base)
    W=neighbor(count,s.faces)
    stacked=sparse.vstack([sparse.eye(count),s.stencil],format='csr')
    faces=np.vstack([triangles(s.faces),s.tri+count])
    move=np.linalg.norm(delta,axis=1)>.00001
    if not move.any():return delta,dict(fraction=0.)
    move|=(W@move.astype(float))>0.
    for scale in [1.,.79,.57,.37]:
        shift=delta*100.*scale
        correction,stats=relax(s.cage*100.,shift,move,W,stacked,faces,strict=True)
        a,b=stats['after']
        if a>.38 and b>.49:
            return (shift+correction)*.01,dict(stats,fraction=scale)
    return delta*0.,dict(fraction=0.)

def reliable(samples):
    front={s['sign'] for s in samples if s['key']=='front' and s['trust']>.32}
    return len(front)==2 and all(sum(s['trust']>.28 and s['sign']==side and
        s['side']>.35 for s in samples)>=2 for side in (-1,1))


def refine(fit,s,observations):
    """Update the cage only if the protected solution still fits more evidence."""
    samples=measure(fit,s,observations)
    report={'accepted':False,'observations':[
        dict(key=q['key'],side=q['sign'],trust=q['trust'],visible=q['target'].tolist())
        for q in samples]}
    report['measurements']=['xOutMm','yUpMm','widthMm','heightMm','slopeMm','archMm','areaMm2']
    if not reliable(samples):return report
    motion,weights=optimise(fit,s,samples)
    # The shadow can cover only a fraction of the actual cavity. Retain
    # part of the structural prior and cap the absolute correction.
    peak=np.max(np.linalg.norm(motion,axis=1))*100.
    motion*=min(.85,2.7/max(peak,1.e-6))
    motion,quality=protect(s,motion)
    ids,t,d=local(fit,s)
    old=s.v[ids]
    new=old+s.stencil[ids]@motion
    def error(pos,samples):
        return float(np.linalg.norm(residual(pos,t,d,samples)))
    before=error(old,samples)
    after=error(new,samples)
    front=[q for q in samples if q['key']=='front']
    peak=float(np.linalg.norm(motion,axis=1).max()*100.)
    report.update(before=before,after=after,quality=quality,peakMm=peak,
                  weights=weights.tolist())
    report.update(frontBefore=error(old,front),frontAfter=error(new,front))
    if not np.isfinite(after) or not after<.97*before or peak>4.25:return report
    if report['frontAfter']>max(.7,1.02*report['frontBefore']):return report
    s.base+=motion
    s.step(s.x)
    report['accepted']=True
    return report
