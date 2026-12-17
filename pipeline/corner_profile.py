"""Cross-sections at the two ends of the moving lip opening.

Front coverage becomes singular at the turn around the dental arcade. Work
backwards from the visible terminus *in each camera*. A translation of a
whole observation cannot change the measured shape. Only the local arc
and aperture are used. Contact and tooth pressure are solved afterwards.
"""
import cv2
import numpy as np
from base import ramp

INSET=np.array([.5,.9,1.45,2.2,3.2,4.6,6.35,8.2])
CAMERAS={'profile':90.,'oblique':47.}
KEYS=('gentle','full','laugh','jaw')


def visible_lining(mask,scale):
    """Width of continuous tissue at the turn of an open profile.

    The centre of the cheek is visible behind the rim in a wide opening.
    Trace to the first background pixel from the back of each scanline.
    A disconnected tooth or an isolated mask dot is not extra cheek.
    """
    n,labels,st,_=cv2.connectedComponentsWithStats(mask.astype('B'))
    if n<2 or not (0.<scale<.5):return
    i=1+int(np.argmax(st[1:,-1]))
    x,y,width,height,area=st[i]
    if x+width>=mask.shape[1] or height*scale<9. or area*scale**2<20.:return
    part=labels==i
    rows=np.flatnonzero(part.any(1))
    stops=part.shape[1]-1-part[rows,::-1].argmax(1)
    center=np.median(rows[stops>=stops.max()-.2/scale])
    near=abs(rows-center)<=1.5/scale
    if near.sum()*scale<2.6:return
    dist=stops[near,None]-np.arange(part.shape[1])
    first=np.min(np.where((dist>=0)&~part[rows[near]],dist,part.shape[1]),axis=1)
    widths=first*scale
    mm=float(np.median(widths))
    if not 2.<=mm<=12. or np.median(abs(widths-mm))>.9:return
    return round(mm,4)


def lining_observation(fit):
    from returns import get
    item=get(fit,'jaw','profile')
    if item is not None:
        labels,M,*_=item
        return visible_lining(labels>=3,abs(M[0,0]))


def lining_prior(samples):
    measured=np.asarray([s for s in samples if s is not None])
    if len(measured)<max(2,len(samples)*.60):return {}
    mm=np.median(measured)
    return dict(widthMm=float(mm),spreadMm=round(float(np.median(abs(measured-mm))),4),
                count=len(measured))


def lining_target(fit):
    """Keep the one measured profile distinct from an estimate for a sparse fit."""
    if fit.identity.get('captureMode')!='compact':
        width=lining_observation(fit)
        if width is not None:return width
    from compact_fit import read_prior
    shared=read_prior().get('lining',{})
    if shared.get('count',0)>=2:return shared['widthMm']


def section(mask,scale):
    """Trace one connected aperture. Reject cut, split or noisy tips."""
    n,labels,st,_=cv2.connectedComponentsWithStats(mask.astype('B'))
    if n<2:return
    i=1+int(np.argmax(st[1:,-1]))
    x0,y0,width,height,area=st[i]
    if area*scale**2<4. or x0+width>=mask.shape[1] or width*scale<INSET[-1]+.3:return
    part=labels==i
    last=x0+width-1
    # Ignore a single detached pixel or a painted hairline at the end.
    valid=np.flatnonzero(part[:,x0:last+1].sum(0)*scale>=.18)
    if not len(valid):return
    last=x0+valid[-1]
    cols=last-np.rint(INSET/scale).astype(int)
    if cols[-1]<0:return
    column=part[:,cols]
    top=column.argmax(0)
    base=len(mask)-1-column[::-1].argmax(0)
    if not column.any(0).all() or np.min(top)<1 or base.max()>=len(mask)-1:return
    if ((base-top+1-column.sum(0))*scale>.4).any():return
    gap=(base-top+1)*scale
    # Positive rise means that the corner is higher than the inner lip.
    mid=-(top+base)*.5*scale
    rise=mid-mid[-1]
    return dict(col=cols,top=top-1,base=base+1,gap=gap,rise=rise,end=last)


def observed(fit,key):
    from returns import get
    result={}
    for mode in CAMERAS:
        item=get(fit,key,mode)
        if not item:continue
        labels,M,*_=item
        # The four interior classes plus upper enamel. Skin, vermilion and
        # background do not belong to the projected aperture.
        scale=abs(M[0,0])
        radius=max(1,int(round(.22/scale)))
        filled=cv2.morphologyEx((labels>=3).astype('B'),cv2.MORPH_CLOSE,
                                 np.ones((2*radius+1,)*2,'B'))
        data=section(filled,scale)
        if data is None:continue
        gap=data['gap']
        if gap[-1]<1.6 or np.max(np.diff(gap))>5. or np.min(np.diff(gap))<-1.:continue
        result[mode]=np.array([gap,data['rise']])
    return result


def shared(samples):
    """Aggregate only local shape. No absolute landmark or individual pose."""
    result={}
    for key in KEYS:
        for mode in CAMERAS:
            rows=[s[key][mode] for s in samples if mode in s.get(key,{})]
            if len(rows)<max(2,len(samples)*.60):continue
            med=np.median(rows,0)
            result.setdefault(key,{})[mode]=dict(trace=med.round(4),count=len(rows),
                spread=np.median(abs(np.array(rows)-med),0).round(4))
    return result


def targets(fit,key):
    if fit.identity.get('captureMode')=='compact':
        from compact_fit import read_prior
        library=read_prior().get('corners',{})
        data=library.get('laugh' if key=='stretch' else key,{})
        return {mode:(np.asarray(value['trace']),.65/(1.+np.asarray(value['spread'])))
                for mode,value in data.items() if value.get('count',0)>=2}
    if key=='stretch':
        return {mode:(v,.52) for mode,v in observed(fit,'laugh').items()}
    return {mode:(v,1.) for mode,v in observed(fit,key).items()}


def modes(ring,position):
    """Vertical displacement shared by the lining, wet roll and dry lip.

    The final upper/lower knot is one vertex, so it only has one degree of
    freedom. Use the same columns across the loops and damp into the cheek.
    """
    from lip_rings import patch
    _,ids,_,locks,A=patch()
    k=np.arange(8,16)
    radius=np.array([.79,.96,1.,1.,.98,.93,.84,.69,.49,.25,.07])
    # Decay along the margin using physical arc length. The lower lip
    # has fewer material intervals than the upper.
    chain=position[ring[2]]
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(chain,axis=0),axis=1))]
    gain=ramp(16.,6.,abs(arc[k]-arc[12]))
    weights=np.zeros((len(position),len(k)))
    weights[ring[:,k],np.arange(len(k))]=radius[:,None]*gain
    weights[ids]=A.solve(locks[:,None]*weights[ids])
    return weights


def projected(surface,p,side,center,yaw,rate=14):
    from raster import raster
    ids,P,tri=surface
    v=P@p[ids]
    a=np.deg2rad(yaw)
    c,s=np.cos(a),np.sin(a)
    x,y,z=(v-center).T
    q=np.c_[side*x*c-z*s,-y,side*x*s+z*c]
    near=(v[:,0]*side>=0.)&(q[:,0]>-22.)&(q[:,0]<12.)&(abs(y)<26.)
    t=tri[near[tri].any(1)]
    if not len(t):return
    hit,b,_=raster((q+[15.,19.,0.])*[rate,rate,1.],t,23*rate,40*rate)
    # This is the near half only. At 90 degrees the far cheek or a
    # visible tooth on the silhouette must not become a lip landmark.
    data=section(hit<0,1./rate)
    if data is None or abs(data['end']/rate-15.)>6.:return
    return data,hit,b,t


def system(surface,p,ring,side,J,views):
    from raster import interp
    rows=[]
    for mode,(target,confidence) in views.items():
        data=projected(surface,p,side,p[ring[2,12]],CAMERAS[mode])
        if not data:continue
        obs,hit,b,t=data
        def at(column):
            y,x=obs[column],obs['col']
            if (hit[y,x]<0).any():return
            return interp(J,t,hit[y,x],b[y,x])
        a=at('top')
        h=at('base')
        if a is None or h is None:continue
        mid=.5*(a+h)
        jac=np.vstack((a-h,mid-mid[-1]))
        # Normalize the opening to the live aperture at the inner end
        # of this patch. The frontal fit still owns the centre and jaw.
        size=np.clip(obs['gap'][-1]/max(target[0,-1],.1),.68,1.35)
        reference=target.copy()
        reference[0]*=size
        residual=reference-np.array([obs['gap'],obs['rise']])
        weight=np.sqrt(confidence)*np.array([[1.],[1.23]])*ramp(9.3,4.7,INSET)
        rows.append((jac,weight.ravel(),residual.ravel()))
    if rows:return tuple(np.concatenate(a) for a in zip(*rows))


def fit_end(parent,pose,ring,side,views):
    surface=parent.surface
    ids,P,_=surface
    V=modes(ring,pose)
    J=P@V[ids]
    q=pose.copy()
    total=np.zeros(V.shape[1])
    I=np.eye(len(total))
    D=np.diff(np.pad(I,((1,1),(0,0))),axis=0)
    B=np.diff(D,axis=0)
    K=.119*I+.24*D.T@D+.19*B.T@B
    first=None
    for _ in range(4):
        rows=system(surface,q,ring,side,J,views)
        if rows is None:break
        A,w,d=rows
        if first is None:first=len(d)
        if first!=len(d):break
        err=np.mean(abs(w*d))
        loss=err+.015*total@K@total
        if _==0:best=loss;start=err;result=pose;after=err
        if loss<best:result=q.copy();best=loss;after=err
        if err<.08:break
        M=A.T*(w*w)
        step=np.linalg.solve(M@A+K,M@np.clip(d,-1.7,1.7)-.51*K@total)
        total=np.clip(total+.77*step,-1.22,1.22)
        q[:,1]=pose[:,1]+V@total
    if first is None:return pose,None
    return result,dict(before=float(start),after=float(after),views=sorted(views),
                       maxMm=float(np.max(abs(result[:,1]-pose[:,1]))))


def refine(parent,shapes):
    from lip_rings import BOOTH
    from articulation import pose_weights,normalised,sample_mesh
    fit=parent.fit
    notes={}
    for key in (*KEYS,'stretch'):
        channel='__'+key
        if channel not in shapes or key not in fit.studies:continue
        if fit.studies[key]['mouth']['aperture']<2.8:continue
        views=targets(fit,key)
        if not views:continue
        w=pose_weights()[key]
        if w.get(channel,0.)<.6:continue
        current=normalised(fit,sample_mesh(fit,w,shapes))
        pose=current.copy()
        for side,ring in zip((-1,1),BOOTH):
            pose,stats=fit_end(parent,pose,ring,side,views)
            if stats:notes.setdefault(key,[]).append(stats)
        shapes[channel]+=(pose-current)*(.01/w[channel])
    return notes
