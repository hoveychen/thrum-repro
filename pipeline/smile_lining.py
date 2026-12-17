"""Fit the short return under the molars in a wide smile.

The motion here is lateral. A jaw opening alone gives the wrong direction.
Measure both the line of sight under the teeth and the enamel that a new
fold would hide. The common solver tests every proposed displacement against
the real jaw, tongue and skin over the intervening frames.
"""
from itertools import product

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from base import ramp
from raster import raster

# Establish the coverage first. Relax the fold again after seating the lip,
# then close residual slivers behind the distal cusp.
STEPS=('seat','edge','blend','ease','curve','lip','reveal','ease','bridge','cusp','margin')


def edge_loss(poses,center,side,angle,rate):
    """Measure tissue crossing enamel, including unnaturally straight cutoffs."""
    c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    def depth(p,t):
        x,y,z=(p-center).T
        coords=np.c_[side*x*c-z*s,-y,side*x*s+z*c]
        return raster((coords+[16.,12.,0.])*[rate,rate,1.],t,24*rate,26*rate)[2]
    fields={}
    for name,(p,t) in poses.items():
        local=(abs(p-center)<[52.,22.,52.]).all(1)&(side*p[:,0]>-4.)
        t=t[local[t].any(1)]
        if len(t):fields[name]=depth(p,t)
    if "Teeth" not in fields:return lambda p,t:0.
    seen=np.maximum.reduce(list(fields.values()))
    enamel=(seen==fields['Teeth'])&(seen>-9999.)
    yy,xx=np.nonzero(enamel)
    if not len(xx):return lambda p,t:0.
    box=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
    enamel=enamel[box]
    levels=seen[box]
    def cost(p,t):
        cut=(depth(p,t)[box]>levels+.03)&enamel
        line=cut[1:]&~cut[:-1]&enamel[:-1]
        over=cut.sum()/rate**2
        along=line.sum(1)
        flat=0. if not len(along) else np.convolve(along,np.ones(3),mode='same').max()/rate
        return float(.07*over+.12*max(0.,flat-.72)+.014*flat**2)
    return cost


def observations(poses,center,side,width,camera,rate=8):
    """Reward a rounded cheek at the tip without screening the last tooth."""
    lateral=camera(poses,center,side,True,rate)
    frontal=camera(poses,center,side,False,rate)
    if not lateral or not frontal:return
    cast,arc,front,layers,gap=lateral
    head,_,seen,parts,_=frontal
    empty=gap&(front<-9999.)
    end=gap.shape[1]-1-gap[:,::-1].argmax(1)
    end[~gap.any(1)]=-1
    tip=np.flatnonzero(end>=end.max()-.2*rate)
    y=(np.arange(len(gap))-np.median(tip))/rate
    x=(end.max()-np.arange(gap.shape[1]))/rate
    # A thin, curved reveal from the distal tooth back to the lower lip.
    w=width+.04*np.minimum(y+.3,0.)**2+.042*np.maximum(y+.3,0.)**2
    importance=(.42+ramp(width,.2,x))*ramp(.82,-.82,x-w[:,None])
    importance*=np.exp(-.5*((y[:,None]-.7)/4.2)**2)
    weight=empty*importance
    weight/=max(.45*rate**2,weight.sum())
    cost=(seen>-9999.)*((seen==parts['Teeth'])*.008+(seen==parts['Tongue'])*.024)/rate**2
    guards=[edge_loss(poses,center,side,angle,rate) for angle in (90,47)]
    def score(p,t,curvature=False,closure=False,inspect=False):
        drawn=cast(p,t)
        filled=drawn>-9999.
        loss=cost[head(p,t)>seen+.08].sum()
        cover=(front>-9999.)&(front==layers["Teeth"])&(drawn>front+.08)
        occlusion=(cover*importance).sum()/rate**2
        visible=empty&~filled
        if inspect:
            zone=gap&(x<2.6)
            return (visible&zone).sum()>max(.12*rate**2,.018*zone.sum())
        sky=gap.shape[1]-1-visible[:,::-1].argmax(1)
        ok=visible.any(1)&(y>-2.)&(y<9.)
        distance=x[sky]
        nearest=np.min(distance[ok],initial=width)
        off=np.max(np.where(ok,(w-distance).clip(0,4.),0.),initial=0.)
        gain=weight[filled].sum()
        discontinuities=np.maximum(abs(np.diff(distance))-1.22,0.)
        abrupt=np.minimum(discontinuities[ok[1:]&ok[:-1]].sum(),6.)
        value=gain-.025*occlusion-loss+.11*min(nearest,3.8)-.05*off-.012*abrupt
        if not curvature:return float(value)
        # Keep a close shadow behind the corner. Prefer to remain below
        # and behind the enamel as much as the opening permits.
        ok=visible.astype(np.uint8)
        valid=cv2.morphologyEx(ok,cv2.MORPH_OPEN,np.ones((3,3),'B'))>0
        reach=x[valid.any(0)].min(initial=width)
        issue=sum(q(p,t) for q in guards)
        fine=(visible*(1.-ramp(1.7,3.0,x))).sum()/rate**2
        # During initial seating a tooth may need space to clear the
        # fold. Once it is safe, also reward partial closure of a slot.
        penalty=.32*issue+.91*fine if closure else .64*issue+min(1.7,.91*fine)
        return float(.4*gain+.09*min(reach,3.8)-loss-penalty-1.3*max(0.,2.8-reach))
    return arc,None,score

def options(reach):
    return product((reach,.62*reach),(.24,.38,.55,.72),(.0,1.75,3.8),
                   (-1.48,.0,1.7,3.35),(.0,1.))


def shape(v,center,rail,arc,_,reach,slope,upper,lower,blend):
    """Place the crest below the last cusp using the projected lip as a guide."""
    side,band,nodes,where=rail
    sign=np.array([side,1.,1.])
    u=(v[band]-center)*sign
    idx=np.arange(len(u))
    z0=np.min(arc[:,1])
    y0=np.mean(arc[arc[:,1]<z0+.2,0])
    y=u[:,1]
    core=int(np.argmin(abs(y[23:34]-y0)))+23
    onset=ramp(core-upper-2.,core-upper+1.,idx)*ramp(34.,31.,idx)
    target=y+lower*onset
    z=z0+reach+.042*np.minimum(target-y0+.2,0.)**2
    dz=gaussian_filter1d(np.clip(z-u[:,2],0.,reach+9.),.65)
    dy=target-y
    dx=slope*dz+.24
    wall=np.zeros_like(v[nodes])
    swing=np.zeros_like(wall)
    for i,(r,bias,bend) in enumerate(((.30,0.,.48),(1.,.26,1.9),(.33,.56,.94))):
        x=(.48+r*.52)*dx
        # Broader placement for the return going back inside.
        pt=u+np.c_[-x-bias,dy*r,dz*r]
        j=where[:,i]
        wt=np.interp(j,idx,onset)
        delta=np.stack([np.interp(j,idx,a) for a in (pt-(1.-blend)*u).T],axis=-1)
        wall[:,i]=wt[:,None]*((center-v[nodes[:,i]])*blend+delta*sign)
        swing[:,i,0]=-side*wt*np.interp(j,idx,np.clip(dz/11.,.1,1.))*bend
    return wall,swing


def offsets(phase,base,rail,center,known,down,front,y0):
    """Propose small changes to the crest. Each pass may keep the old shape."""
    side=rail[0]
    if phase in ('cusp','margin'):
        u=rail[3]
        # The crest can stop below a cusp even when the last visible
        # molar hides the centre of the gap. Seat the adjoining arc.
        high=np.min(u[(front>.8)&(u>23.)],initial=34.)
        if phase=='margin':
            # Only reached if a hole is still visible. A lighter mesh
            # can leave a narrow slot right under the tooth. Try a more
            # local lift with room to withdraw slightly behind its edge.
            choices=product((-1.35,-.73,-.18,.36),(.48,.86,1.45),(.38,.84,1.44,2.22,3.8),
                            (-.38,.0,.21,.76),(-.38,.0,.33,1.06))
        else:
            choices=product((-.78,-.18,.41,1.05),(.58,1.16,2.1),(1.2,2.5,4.15,5.25),
                            (-.34,.0,.27,.68),(.0,.45,1.18))
        for offset,span,rise,outer,height in choices:
            band=np.exp(-.5*((u-high-offset)/span)**2)*[.0,1.,.0]
            dz=band*np.clip(.8+.55*(2.-front),-.35,6.)*height
            lift=band*rise
            shift=outer*(.37*dz+.63*lift)
            yield known+np.stack((-side*shift,lift,dz),axis=2),.001*rise
        return
    if phase=='seat':
        active=np.linalg.norm(known,axis=2)>.12
        for ytrim,lead,step,bow in product((1.45,2.88,4.2,5.8),(.05,.46,.9,-.35),(.55,1.15,1.84),(.22,.6,1.15)):
            gate=active*ramp(-4.,.8,front)*ramp(7.7,.1,down)
            dy=ytrim*gate
            dx=-side*lead*dy
            dz=step*gate*(ytrim*bow+.8)
            yield known+np.stack((dx,dy,dz),axis=2),.001*ytrim
        return
    if phase=='edge':
        active=np.linalg.norm(known,axis=2)>.1
        for ytrim,lead,step,rise in product((1.25,2.6,.0),(-.32,.16,.63,1.2),(.56,1.74,2.7),(1.,3.55,5.9)):
            gate=active*ramp(-4.,.1,front)*ramp(9.,rise,down)
            dy=ytrim*gate
            dx=-side*lead*step*gate
            dz=step*gate
            yield known+np.stack((dx,dy,dz),axis=2),.003*step
        return
    if phase=='reveal':
        active=np.linalg.norm(known,axis=2)>.12
        for ytrim,lead,step,tilt in product((.35,.76,1.35,2.1,3.35),(.05,.46,-.32),(-.38,.0,.63),(0.,.48,1.)):
            gate=active*ramp(-4.,.8,front)*ramp(8.7,1.,down)
            dy=-ytrim*gate*((1.-tilt)+tilt*ramp(-.4,5.3,front))
            dx=-side*lead*dy
            dz=step*gate*ytrim
            yield known+np.stack((dx,dy,dz),axis=2),.001*ytrim
        return
    if phase in ('ease','curve','lip'):
        _,band,_,u=rail
        eligible=np.linalg.norm(known,axis=2)>.12
        arc=base[band,1]-center[1]
        peak=23+int(np.argmin(abs(arc[23:34]-y0)))
        if phase=='ease':
            # Relax the bulge behind the last tooth without moving
            # any point of the visible skin, or the end of the seal.
            for amount,station,sigma in product((.15,.36,.52,.7,.87),(peak-1,peak,peak+1,peak+2,peak+3,peak+4),(.85,1.6,2.55,3.8)):
                wt=np.exp(-.5*((u-station)/sigma)**2)*eligible
                yield known*(1.-amount*wt[...,None]),.004*amount
            return
        if phase=='curve':
            for lead,shift,slope,drop in product((.56,1.05,1.68,2.65),(-.32,.2,.77),(.12,-.32,.65,1.2),(-.35,.2,1.)):
                wt=eligible*ramp(-8.,-2.,front)*ramp(7.5,2.,down)
                dy=wt*lead*ramp(-6.+drop,2.+drop,front)
                dx=(dy*slope)*side
                dz=(lead*wt*.7+dy*.65)*shift
                yield known+np.stack((-dx,-dy,dz),axis=2),.001*lead
            return
        for drop,slope,aim,tilt in product((.52,1.12,1.85,2.45,3.45),(.19,.62,1.,-.12),(.25,.65,1.15,1.67),(-.73,.0,.68)):
            # Furthest forward on the roll moves the most at the cusp.
            wt=eligible*ramp(8.,1.,down)
            dy=drop*wt*np.clip((.7+tilt*.3)+tilt*front*.15,.1,1.55)
            dz=aim*dy
            dx=-side*slope*dy
            yield known+np.stack((dx,-dy,dz),axis=2),.001*drop
        return
    if phase=='bridge':
        eligible=np.linalg.norm(known,axis=2)>.12
        wt=eligible*ramp(-4.8,-1.7,front)*ramp(5.5,.4,down)
        for rise,advance,slant,tilt in product((.15,.38,.72,1.22),(.0,.32,.78),(-.32,.19,.54),(0.,1.)):
            d=wt*(1.-tilt*ramp(.45,4.2,front))
            yield known+np.stack((-side*d*rise*slant,d*rise,d*advance),axis=2),.001*rise
        return

    raise ValueError('Unknown inner cheek refinement '+phase)
