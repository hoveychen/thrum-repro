"""Fit visible changes in nostril height and alar roll in expression space."""
import cv2,numpy as np
from base import ramp
from nasal import RIM,WALL,CUP,outer,pair,cavity
from nostril_fit import aperture,describe,crest,project,CENTRE,WIDTH,HEIGHT,RATE,COORD
from raster import read
from virtual_camera import registration
from articulation import build_surface,normalised,pose_weights,sample_mesh


def surface(fit):
    ids,P,tri=build_surface(fit)
    c=cavity(len(fit.v))[ids]
    field=np.stack([P@np.where(fit.v[ids,0]*sign>0,c,0.) for sign in (-1,1)],axis=1)
    ref=fit.v[317]
    v=P@fit.v[ids]-ref
    use=(abs(v[:,0])<.36)&(abs(v[:,1])<.28)&(v[:,2]>-.31)
    ix,tri=np.unique(tri[use[tri].any(1)],return_inverse=True)
    return ids,P[ix],tri.reshape(-1,3),field[ix]


def patches(fit,k,cage):
    data=registration(fit,k)
    if data is None or not data[0].is_file():return []
    file,R,M=data
    if not np.isfinite(M).all() or abs(np.linalg.det(M[:2]))<1.e-10:return []
    image=read(file)
    out=[]
    for sign in (-1,1):
        center=cage[pair(RIM,sign)].mean(0)
        origin=normalised(fit,center)
        A=M*[RATE,-RATE]
        A[2]+=CENTRE-origin[:2]*[RATE,-RATE]
        patch=cv2.warpAffine(image,A.T,(WIDTH,HEIGHT),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        seg=aperture(patch)
        if seg is None:continue
        region,trust=seg
        x,y=COORD.transpose(2,0,1)
        radius=(x/5.7)**2+(y/3.6)**2
        lum=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY).astype('f')
        base=np.percentile(lum[(radius>1.8)&(radius<3.1)],65.)
        if np.max(region)<.36 or base<29.:continue
        dark=np.percentile(lum[region>.35],12.)
        contrast=float(np.clip((base-dark)/max(1.,base),0.,1.))
        core=region*ramp(.58,.195,lum/base)**1.55
        out.append(dict(center=center,sign=sign,r=R,target=features(core,sign),trust=trust,contrast=contrast))
    return out


def features(alpha,sign):
    return np.r_[describe(alpha,sign),crest(alpha)]


def modes(fit):
    """Smooth differential motions anchored to the ring on each side.

    The direction of alar pitch comes from the rim depth. Restrict
    displacements to the nasal patch so the established lip seal is fixed.
    """
    from elastic import relax
    from lip_rings import BOOTH
    from conform import islands
    f,_,tag=islands()
    p=normalised(fit,fit.v)
    n=len(p)
    fixed=np.zeros(n)
    field=np.zeros((n,3,8))
    for sign in (-1,1):
        rim,wall,cap,wing=(pair(seq,sign) for seq in (RIM,WALL,CUP,outer))
        axis=p[rim]-np.mean(p[rim],axis=0)
        x,y,z=(axis/np.maximum(np.ptp(axis,axis=0),1.)).T
        u=np.zeros((len(rim),3,field.shape[-1]))
        # Common vertical and lateral translations and front roll.
        u[:,1,0]=1.
        u[:,0,1]=sign
        u[:,1,2]=-z
        u[:,2,2]=.34*y
        u[:,0,3]=x
        u[:,1,4]=x*sign
        u[:,1,5]=sign
        u[:,1,6]=-z*sign
        u[:,1,7]=.34-2.67*x*x
        for ids,strength,weight in ((rim,1.,2.2),(wing,.84,1.),(wall,.93,1.3)):
            field[ids]=u*strength
            fixed[ids]=weight
        field[cap]=u.mean(0)*.62
        fixed[cap]=.39
    for ring in BOOTH:
        fixed[ring[:6]]=6.
    def delta(motion):
        return (relax(p,f[tag==0],p+motion,fixed,rings=5,steps=6)-p)*.01
    basis=np.array([delta(m) for m in field.transpose(2,0,1)])
    origin=p[np.r_[RIM,pair(RIM,-1)]].mean(0)
    x,y,z=(p-origin).T
    gate=ramp(38.,22.,abs(x))*ramp(22.,9.,y)*ramp(-17.,-6.,y)*ramp(-31.,-13.,z)
    for ring in BOOTH:gate[ring[:6]]=0.
    return basis*gate[None,:,None]


def target(rest,moving):
    neutral=rest['visible']
    base=rest['target']
    obs=moving['target']
    if min(base[6],obs[6],neutral[6])<2.1:return
    if min(rest['trust'],moving['trust'])<.30:return
    # In a smile, the sill can occlude the dark opening while the
    # surrounding shading grows wider. Downweight the latter.
    density=np.clip(moving['contrast']/max(.25,rest['contrast']),.62,1.14)
    # Discard mass contributed by an adjoining cheek fold. Changes of
    # measured width beyond the surface's own expansion are suspect.
    spread=obs[2]/max(1.,base[2])
    widening=moving['visible'][2]/max(1.,neutral[2])
    tail=max(1.,spread/np.clip(widening,1.06,1.21))
    mass=np.clip(obs[6]/base[6]*density**1.25/tail**1.31,.62,1.17)
    desired=neutral.copy()
    desired[:2]+=np.clip(obs[:2]-base[:2],[-1.85,-1.92],[1.85,1.92])
    desired[2]*=np.clip(spread*density**.72,.87,1.17)
    desired[6]*=mass
    desired[8]*=np.clip(.5*mass+.5*obs[8]/max(.5,base[8]),.54,1.2)
    desired[4]+=np.clip(obs[4]-base[4],-.6,.6)
    desired[7]+=np.clip(obs[7]-base[7],-.26,.65)
    return desired


def refine(fit,shapes):
    from scipy.optimize import lsq_linear
    ids,P,tri,c=surface(fit)
    b=modes(fit)
    gb=np.array([P@m[ids] for m in b])
    neutral={}
    notes={}
    coeff=pose_weights()
    keys=('neutral','closedSmile','gentle','full','laugh','stretch','compress','anger','jaw','surprise')
    reg=np.array([.52,.54,.42,.65,.76,1.72,1.94,.53])
    low=np.array([-1.9,-1.68,-1.01,-1.64,-1.25,-.43,-.31,-.42])
    high=np.array([1.51,1.38,1.75,1.54,1.31,.43,.31,.93])
    for key in keys:
        channel='__'+key
        if key not in fit.studies or key not in coeff:continue
        w=coeff[key]
        if key!='neutral' and (channel not in shapes or w.get(channel,0.)<.6):continue
        cage=sample_mesh(fit,w,shapes)
        p=P@cage[ids]
        usable=[]
        for item in patches(fit,key,cage):
            sign=item['sign']
            item['visible']=features(project(p,tri,c,item),sign)
            if key=='neutral':
                neutral[sign]=item
            elif sign in neutral:
                item['goal']=target(neutral[sign],item)
                if item['goal'] is not None:usable.append(item)
        if len(usable)!=2:continue
        # Balance side differences in measured aperture area, keep
        # independent positions and tilt where supported.
        ratio=[it['goal'][6]/neutral[it['sign']]['visible'][6] for it in usable]
        for it,v in zip(usable,ratio):
            it['goal'][6]*=.66+.34*min(ratio)/v
        def residual(q):
            points=p+np.einsum('i,ijk->jk',q,gb)
            errors=[]
            for item in usable:
                output=features(project(points,tri,c,item),item['sign'])
                diff=output-item['goal']
                errors.append(diff*np.array([1.4,1.33,.54,0.,.70,0.,.37,1.26,1.15,0.])*item['trust'])
            return np.concatenate(errors)
        state=np.zeros(len(reg))
        start=best=np.linalg.norm(residual(state))
        for step in (.38,.23,.13):
            r=residual(state)
            jac=np.stack([(residual(state+u*step)-r)/step for u in np.eye(len(state))],axis=1)
            q=lsq_linear(np.vstack([jac,np.diag(reg)]),np.r_[jac@state-r,np.zeros(len(reg))],bounds=(low,high)).x
            change=np.linalg.norm(np.einsum('i,ijk->jk',q,b),axis=1).max()*100
            if change>2.42:q*=2.42/change
            loss=np.linalg.norm(np.r_[residual(q),q*reg])
            if loss>=best:break
            best,state=loss,q
        if start-best<.08:continue
        off=np.einsum('i,ijk->jk',state,b)
        shapes[channel][ids]+=off[ids]/w[channel]
        notes[key]=dict(peakMm=round(float(np.linalg.norm(off,axis=1).max()*100),3),
                        start=round(float(start),3),end=round(float(best),3),controls=state.round(3).tolist())
    return notes

