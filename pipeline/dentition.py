"""Fit individually contoured teeth to upper and lower arc-length parameterized arches.
The centre of the closed lip seam is the local origin. Coordinates are template mm.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from mesh import Mesh,bone_weight
from base import unit,ramp
from enamel import measure,atlas,gingiva
import json

class Arch:
    def __init__(self,fit,lower):
        self.lower=lower
        self.wear=fit.cfg['age']
        self.cfg=fit.cfg.get('dentition',{})
        self.origin=fit.dental_origin
        # Arc-length integration eases the bend between incisor block and cheek teeth.
        self.s=np.linspace(0,81,901)
        factor=self.cfg.get('archWidth',1)
        bend=(.016+.005*self.wear)*(self.s/factor)
        bend+=.038*np.maximum(self.s/factor-12,0)
        if lower:bend*=1.023
        bend=np.minimum(bend,1.48)
        dt=self.s[1]
        self.x=np.cumsum(np.cos(bend))*dt-dt
        self.z=-np.cumsum(np.sin(bend))*dt
        key='lowerCurve' if lower else 'upperCurve'
        if key in self.cfg:
            from occlusal import path
            x,z=path(self.s,*self.cfg[key]).T
            self.x,self.z=x,-z
        self.forward=-self.cfg.get('recess',8.55)-(self.cfg.get('overjet',3.03) if lower else 0)
        self.midline=self.cfg.get('midline',0)+(-.35 if lower else 0)
        self.central=0. if lower else self.cfg.get('upperMidline',self.midline)-self.midline
    def place(self,u,y,z):
        x=np.abs(u)
        side=np.sign(u)
        # Displace along the arch normal, not along the fixed camera axis.
        dx=np.interp(x,self.s,self.x)
        dz=np.interp(x,self.s,self.z)
        tx=np.interp(x,self.s,np.gradient(self.x,self.s))
        tz=np.interp(x,self.s,np.gradient(self.z,self.s))
        g=(dx-z*tz)*side+self.midline
        # A frontal incisor join locates the upper pair. Fade into the
        # unobserved curve before the posterior bite, on enamel and gums.
        if self.central:g+=self.central*ramp(21.,8.5,x)
        depth=self.forward+dz+z*tx
        # The cheek pockets sit behind the curved labial surface.
        # Tuck the gingival skirt inside the mandible throughout jaw rotation.
        back=ramp(12,26,abs(g))
        depth-=back*((2.67 if not self.lower else 3.71) if 'relief' in self.cfg else (4.15 if not self.lower else 5.2))
        if self.lower:
            depth-=1.4+.68-.33*self.wear
            y=y-(.832-.51*self.wear)
            inset=back*(.057+.104*ramp(-4,-13,y))
            g*=1-inset
            depth-=back*ramp(-4,-13,y)*2.03
        else:
            g*=1-.033*back
            # Keep maxillary canines behind the rolling upper lip.
            depth-=.34+1.12*back+(1-self.wear)*1.44
        if self.cfg.get('advance'):
            move=.51+(self.cfg['advance']-.51)*ramp(23.4,4.7,abs(g))
            depth+=move*(ramp(-13.,-5.,y) if self.lower else ramp(16.,10.,y))
        if 'biteRise' in self.cfg:
            # One occlusal plane for both arches. Its posterior ascent is
            # observed in the full bite and the open-mouth lower silhouette.
            lift=.776*self.cfg['biteRise']*ramp(7.5,23.,abs(g))
            y=y+lift+.72*ramp(-15.,-43.,depth)
            if not self.lower:
                span=np.clip(.5*self.cfg['visibleArchWidth']-25.62,-.51,1.21)
                g+=np.sign(g)*span*ramp(-23,-38,depth)
            else:
                # Posterior lower crowns turn into the mouth, behind the
                # buccal cusps, and remain visible above the lateral lip.
                g-=np.sign(g)*ramp(-25,-40,depth)*.63
        return np.stack((g,y,depth),axis=-1)

def profile(n,idx,wear):
    t=np.linspace(0,2*np.pi,n,endpoint=False)
    x,y=np.cos(t),np.sin(t)
    # Superelliptic cross-sections are used only for the unobserved crowns.
    signed=lambda x,p:np.sign(x)*abs(x)**p
    v=signed(y,.50+.23*(idx>1))
    u=signed(x,.56)*(1-.14*v)
    if idx==2:v+=.45*abs(u)*ramp(.5,-.35,v)
    if idx>=3:
        # A buccal cusp peaks near the centre of a premolar. The fissure
        # separating outer and inner cusps lies further in depth.
        phase=.081*np.sin(idx*3.+wear)
        v-=(.139-.073*wear)*np.cos((u+phase)*2.65)*ramp(.42,-.22,v)
    q=np.stack((u,v),axis=-1)
    return (q-(q.max(0)+q.min(0))*.5)/np.ptp(q,0)

def biting_profile(idx,side,wear):
    """Use one rounded buccal cusp per premolar, two per molar.

    Allocate more perimeter knots to the visible table and fewer to the
    cervical turn under the gingiva. The profile runs in the same order as
    the anterior crowns. The later plane solve still owns proximal contact.
    """
    t=np.linspace(0,np.pi,7)
    neck=np.c_[.5*np.cos(t),.485*np.sin(t)**.73+.015]
    u=np.array([-.489,-.45,-.389,-.31,-.226,-.15,-.078,0.,.078,.15,.226,.31,.389,.45,.489])
    x=u+side*(.014 if idx>=5 else .026)
    slope=np.maximum(0,(abs(u)-.332)/.168)
    shoulder=.275*slope**2+.045*slope+.026*(2*u)**2
    valley=np.exp(-(x/.091)**2)
    if idx<5:height=.62*x*x
    else:height=.104*valley+.59*(abs(x)-.19)**2
    y=-.5+shoulder+height*(1.-.56*wear)
    y-=np.min(y)+.5
    return np.vstack([neck,np.c_[u,y]])


def posterior_profile(n,idx,side,wear):
    """Spend more of the existing perimeter on the visible upper cusps.

    The even angular sampler undersamples the biting edge. In profile it
    can draw a single long chord from one shoulder to the other. Keep the
    crown span and vertex count fixed, rounding each exposed shoulder and
    putting an extra pair of knots at the two peaks of a molar.
    """
    top=5 if n>=12 else 4
    t=np.linspace(0,np.pi,top)
    neck=np.c_[.5*np.cos(t),.48*np.sin(t)**.72+.02]
    span=np.linspace(-1.,1.,n-top)
    u=.478*np.sin(span*1.29)/np.sin(1.29)
    x=u+side*(.015+.009*np.sin(idx*3.+wear))
    shoulder=.337*ramp(.28,.531,abs(u))**1.54
    if idx<5:
        # A premolar has one projecting buccal cusp. Wear reduces its
        # height without changing the gingival silhouette.
        relief=1.04*x*x
    else:
        relief=.89*(abs(x)-.212)**2+.084*np.exp(-(x/.105)**2)
    y=shoulder+relief*(1.-.49*wear)
    p=np.vstack([neck,np.c_[u,y-y.min()-.5]])
    return (p-.5*(p.max(0)+p.min(0)))/np.ptp(p,0)


def crown(arch,offset,i,side,size,observed,row,lod,params,*,finish=False):
    w,h,edge=size
    lower=arch.lower
    direction=-1 if lower else 1
    n=(32 if i<3 and not lower else 21 if i<3 else 14 if i<5 else 12) if not lod else (15 if i<3 else 9)
    if observed is not None:
        p=observed['profile']
        q=CubicSpline(np.arange(len(p)+1)/len(p),np.vstack([p,p[0]]),bc_type='periodic')(np.arange(n)/n)
        q=(q-(q.max(0)+q.min(0))*.5)/np.ptp(q,0)
        if arch.cfg.get('upperSize') and i<3:
            # The isolated mask rounds off enamel at a tooth-to-tooth
            # contact. Recover a broad proximal surface without squaring
            # off the exposed incisal contours.
            sidewall=ramp(.1,.42,abs(q[:,0]))*ramp(.485,.36,abs(q[:,1]))
            q[:,0]+=(np.sign(q[:,0])*.498-q[:,0])*sidewall*(.22 if lower else .13)
    else:q=profile(n,i,arch.wear)
    table=lower and i>=3 and observed is None and not lod and 'biteRise' in arch.cfg
    if table:
        q=biting_profile(i,side,arch.wear)
        n=len(q)
    # Keep one broad contact envelope for the inverse solve and all LODs.
    # Resolve the unobserved cusp detail only after fitting the face. The
    # finished mesh still goes through the full bite and exposure sweeps.
    if finish and not lower and i>=3 and observed is None and 'biteRise' in arch.cfg:
        q=posterior_profile(n,i,side,arch.wear)
    if arch.cfg.get('relief') and i<3:
        # Keep the incisal wear and cusp silhouette. Reconstruct the
        # obscured proximal contact into a soft, convex cervical shoulder.
        u,v=q.T
        root=ramp(-.04,.42,v)
        r=np.sqrt(u*u+v*v)
        power=2.85 if i==0 else 2.45
        envelope=.5/np.maximum((abs(u)**power+abs(v)**power)**(1/power),.02)
        q*=1+(envelope-1)[:,None]*(root*(.25 if lower else .075))[:,None]
        q/=np.ptp(q,axis=0)
        q-=.5*(q.max(0)+q.min(0))
        # A frontal mask includes perspective taper on the arch. Remove
        # part of that shear before reprojecting in three dimensions.
        if i in (1,2):
            x,y=q.T
            tilt=np.clip(np.dot(y,x)/max(1.e-5,y@y),-.46,.46)
            x-=y*tilt*(.68 if i==2 else .46)
            q[:,0]=x/np.ptp(x)
            q[:,0]-=.5*(q[:,0].max()+q[:,0].min())
        # The photographed neck disappears behind the gingiva. Continue
        # the material on the hidden side instead of terminating it in a tip.
        if lower:
            height=ramp(.15,.5,q[:,1])
            q[:,0]*=1.+.17*height
            q[:,1]+=height*(.13*abs(q[:,0])-.045)
    if arch.cfg.get('relief') and i<4:
        # Reconstruct the unobserved shoulder and round off errors from
        # segmenting an occluded tooth. Work radially, retaining silhouettes
        # around wear, chips and the incisal edge from the individual study.
        x,y=q.T
        power=np.where(y>0.,2.15 if not lower else 2.65,4.35 if i<2 else 3.08)
        radius=(abs(x)**power+abs(y)**power)**(1./power)
        shell=q*(.50/np.maximum(radius,.1))[:,None]
        bias=(.69 if i==2 else .49 if i==1 else .27 if i==0 else .44)
        gain=ramp(-.36,.21,y)*bias+.39*ramp(-.14,-.47,y)
        q+=gain[:,None]*(shell-q)
        q[:,0]*=1.+(.16 if i==2 else .08)*ramp(-.08,.42,q[:,1])
        q-=.5*(q.max(0)+q.min(0))
        q/=np.ptp(q,axis=0)
    u,v=q.T
    key=('L' if lower else 'U')+('L' if side>0 else 'R')+str(i+1)
    sag=arch.cfg.get('relief',{}).get(key,{}).get('sag',[.91,.52 if i<2 else .92])
    cant,twist,dz,mottle=params
    # Position the outer enamel, incisal bevel, contact and lingual surface.
    deep=[5.7,5.5,6.6,7.2,8.0,9.4,9.9][i]*(.89 if lower else 1)
    factors=[(0,.00),(.49,.04),(.81,.18),(.966,.39),(1,.82),(.975,1.49),(.86,deep*.71),(.46,deep*.92),(0,deep)]
    if i>=3:factors=[(0,.014),(.51,.095),(.86,.34),(.965,.74),(1,1.53),(.91,deep*.62),(.72,deep*.83),(.48,deep*.94),(0,deep)]
    elif lower and i>0:factors=[(0,.01),(.65,.12),(.91,.34),(.996,.81),(.86,deep*.53),(.68,deep*.76),(0,deep)]
    if table:
        factors=[(0,.02),(.58,.13),(.885,.43),(.979,.87),(1.,deep*.247),
                 (.969,deep*.48),(.954,deep*.7),(.832,deep*.853),(.55,deep*.961),(0.,deep)]
    if lod:factors=[(0,.03),(.83,.19),(1,.75),(.78,deep*.73),(0,deep)]
    rigid=bool(arch.cfg.get('relief'))
    if rigid:
        # Calibrate the local orientation from the actual fitted arch. The
        # anterior advance and premolar recess change its arc length. Direct
        # evaluation at every enamel vertex otherwise shears the cusps.
        center=side*(offset+.5*w)
        ref=edge+direction*.48*h
        span=np.array([center-.5*w,center+.5*w,center])
        left,right,o=arch.place(span,np.full(3,ref),np.full(3,-1.07))
        horizontal=right-left
        horizontal[1]=0.
        length=np.linalg.norm(horizontal)
        tangent=horizontal/length
        radial=np.array([-tangent[2],0.,tangent[0]])
        # Preserve crowding and the observed perspective of the proximal
        # contact at the front. Regularize thickness towards the tongue.
        strength=[.38,.67,.84,.83,.76,.66,.63][i]*(.86 if lower else 1.)
    pts=[];tex=[];colors=[]
    for j,(scale,retreat) in enumerate(factors):
        a,b=u*scale,v*scale
        rel=b+.5
        y=edge+direction*(rel*h+cant*a)
        if arch.cfg.get('relief') and i<3 and not lower:
            # The captured silhouette is considerably narrower towards
            # the neck. Use that contour right up to the enamel shoulder.
            # The hidden contact lies near the equator, behind its glaze.
            a=a+(-.006 if i==0 else .004 if i==1 else .018)*side*ramp(.68,.32,rel)
            if i==2:
                peak=.09*side
                y+=direction*ramp(.34,.026,rel)*(.23*(np.sqrt(((a-peak)*2.28)**2+.04)-.2)-.04)
        # The cutting edge of incisors is narrower in depth than the root.
        thickness=1-(.72 if i<2 else .33 if i==2 else .04)*ramp(.61,0,rel)
        z=-retreat*(thickness if retreat>1.49 else 1)
        z=z-sag[1]*((rel-.43)*1.78)**2
        if lower and rigid:z-=1.46*ramp(.821,.975,rel)
        z+=twist*a+dz
        if 'inclination' in arch.cfg:
            z-=np.tan(np.deg2rad(arch.cfg['inclination']))*(.61 if lower else 1.)*rel*h
        flank=sag[0]
        if rigid and i in (1,2):
            # The normal field includes the rotation of the arch itself.
            # Remove that component before adding a local crown bulge.
            flank*=.78 if i==1 else .54
        z-=flank*(2*a)**2 + .17*np.cos(4*a)*np.cos(5*b)
        if i>=3:
            z-=.7*ramp(.68,1,rel)
            # Round the buccal and lingual cusps around a recessed fissure.
            # The biting surface should catch a thin reflection at the ridge.
            d=retreat/deep
            fissure=(.86-.43*arch.wear) if table else .54
            y+=direction*ramp(.37,.03,rel)*(fissure*np.exp(-((d-.51)/.166)**2)+.105*np.sin((a+.07)*8.)**2)
            y+=direction*1.14*np.maximum(0,(d-.8)*5.)**2*ramp(.46,0.,rel)
            if 'biteRise' in arch.cfg:
                # The occlusal table wraps over the inward cusps. Leave a
                # shallow fissure between successive pairs of cusps.
                fac=ramp(.43,.02,rel)
                y+=direction*fac*(-.13*np.cos(a*5.)+.068*np.cos(a*11.3+side*.4))
                if lower:y-=fac*.76*ramp(.37,.95,d)
        if not lower and i==0:
            z+=.053*np.cos(a*15)*ramp(.94,.37,rel)
            if side<0:
                y+=arch.wear*.81*np.exp(-((a-.34)/.102)**2)*ramp(.29,.006,rel)
        s=side*(offset+w*.5)+a*w
        p=arch.place(s,y,z)
        if rigid:
            spread=np.clip(length/w,.94,1.255)*w
            local=o+np.outer(a*spread,tangent)+np.outer(z+1.07,radial)
            local[:,1]+=y-ref
            p+=strength*(local-p)
            # Contact grows gently as the surface turns towards the lingual
            # side. The support-plane pass below shares that additional
            # width across neighbours and reinstates the intended gap.
            pad=ramp(.21,.49,abs(a))*ramp(.098,.48,retreat)
            pad*=ramp(deep*.93,deep*.37,retreat)
            power=[.18,.26,.41,.30,.15,.07,.07][i]
            p+=np.outer(np.sign(a)*pad*power,tangent)
        pts.append(p)
        tex.append(np.c_[(i+.5+.92*a)/8,1-(row+.5-.91*b)/4])
        # Gentle contact shadows. Incisal enamel is bright even inside the cavity.
        ao=1-.42*ramp(.5,1,rel)-.24*ramp(.282,.50,abs(a))
        ao*=.97-.155*ramp(.68,1,2*abs(b))
        ao*=1-.56*ramp(.85,3.8,retreat)
        ao*=1-(.78 if arch.cfg.get('relief') else .88)*ramp(15.,42.5,abs(s))
        if i>=3:
            ao*=.92-.32*ramp(.12,.83,retreat/deep)
            if lower:ao+=.075*ramp(.45,.0,rel)
        if lower and i>=3:ao*=.90-.27*ramp(18,39,abs(s))
        ao*=.87 if lower else 1
        if not lower and arch.cfg.get('relief'):ao*=1.+.21*ramp(.63,.98,rel)
        colors.append(ao[:,None]*mottle)
    ids=np.arange(n*(len(factors)-1))
    right=ids//n*n+(ids+1)%n
    # From the pole forward, clockwise first edge, then the next ring.
    faces=np.stack([ids,ids+n,right+n,right],1)
    if lower:faces=faces[:,::-1]
    # Store real triangles at both caps so glTF can use a welded, closed crown.
    from base import triangles
    faces=triangles(faces)
    faces[faces<n]=0
    last=n*(len(factors)-1)
    faces[faces>=last]=last
    faces=faces[(faces!=np.roll(faces,1,axis=1)).all(1)]
    return np.vstack(pts),np.vstack(tex),faces,np.vstack(colors)

def gum(arch,specs,lod,crowns=None,studies=None):
    # Interdental papillae are placed between the corresponding crowns.
    pts=[];shades=[];texture=[]
    for side in (-1,1):
        half=[];clr=[];tex=[]
        for index,(start,(w,h,edge),params) in enumerate(specs[side]):
            nt=(12,12,11,6,6,4,4)[index] if crowns else (8 if start<21 else 4)
            t=np.linspace(0,1,nt if lod==0 else 4)
            if start>1:t=t[1:]
            s=(start+t*w)*side
            direction=-1 if arch.lower else 1
            # Each free gingival margin follows the crown. The interdental
            # papilla transitions with a rounded tip, slightly off-centre.
            a=t+.045*side*np.sin(np.pi*t)*np.sin(.71*start+1.6*arch.wear)
            arc=1-(.5+.5*np.cos(2*np.pi*a))**1.25
            dip=arch.cfg.get('scallop',.226)*(.95+.105*np.cos(.87*start+side))
            margin=h*(.997-dip*.88*(1.-arc))+params[0]*(a-.5)*side
            if 'biteRise' in arch.cfg:
                margin+=.018-.57*(1.-arc)*ramp(26.,5.,start)
                margin+=.081*np.cos(.93*s)
            for k,at in enumerate(s):
                scallop=margin[k]
                # Carry the gingival sulcus down to the inside of the lip.
                # Remove the height oscillation where it becomes inner mucosa.
                root=18.9 if arch.lower else 15.2
                far=root+(5.45 if arch.lower else 2.4)
                heights=np.array([max(2,scallop-3.1),scallop-.58,scallop,scallop+.56,scallop+1.6,
                                  scallop+1.6+.32*(root-scallop-1.6),scallop+1.6+.66*(root-scallop-1.6),root,far,far+1.2,root-1.,scallop+1,scallop-.93])
                z=np.array([-3.2,-1.69,-.99,-.75,-.58,-.64,-.75,-1.8,-5.7,-8.9,-9.6,-7.2,-5.7])
                if arch.cfg.get('relief'):
                    # The soft edge must meet the back of the cervical
                    # shoulder rather than cut an angular notch in its face.
                    z[:8]-=np.array([.0,.33,.32,.30,.23,.16,.03,.0])*(.94+.10*(1-arc[k]))
                    # Rounded interdental papilla. Its contact point is
                    # separate from the high, convex gum over each root.
                    z[:8]+=(1.-arc[k])*ramp(27.,8.,abs(s[k]))*np.array([.34,.72,.93,.92,.78,.39,.11,.0])
                z[:7]+=np.array([.05,.26,.38,.32,.27,.12,0])*(arch.cfg.get('gumThickness',1)-.65)
                z[:7]-=np.tan(np.deg2rad(arch.cfg.get('inclination',0)))*(.61 if arch.lower else 1.)*scallop*.72
                z+=(params[2]+params[1]*(t[k]-.5)*side-.60*((t[k]-.5)*2)**2+.36*np.sin(t[k]*np.pi))*ramp(15,9,heights)
                y=direction*heights+edge*ramp(16,11,heights)
                half.append(arch.place(np.full(len(z),at),y,z))
                # The upper and lower bands have independent texture
                # space. Follow the scalloped outline between the crowns.
                tex.append(np.c_[np.full(len(z),.5+at/141.),
                    (0 if arch.lower else .5)+np.array([.008,.034,.081,.131,.206,.268,.30,.335,.37,.40,.43,.46,.49])])
                amount=np.array([.34,.66,.97,1.,.89,.71,.455,.205,.068,.024,.059,.17,.13])*(1-.937*ramp(11,31,abs(at)))
                if arch.lower:amount*=.33+.46*ramp(12.4,6.2,heights)
                tissue=.032*np.sin(at*1.08)+.054*np.cos(at*3.13)
                band=ramp(12,6,heights)
                clr.append((amount*(1+tissue))[:,None]*np.stack([
                    .78+.365*band,.65+.49*band,.60+.49*band],axis=1))
            if crowns:
                from cervical import seat
                inp=studies.get((side,index,True) if arch.lower else (side,index))
                part=crowns[(7 if side>0 else 0)+index]
                half[-len(t):]=list(seat(arch,part,index,side,start,(w,h,edge),t,np.array(half[-len(t):]),inp))
        if side==-1:half=half[::-1];clr=clr[::-1];tex=tex[::-1]
        pts.extend(half);shades.extend(clr);texture.extend(tex)
    if crowns:
        from cervical import smooth
        pts=smooth(pts,lod)
        if lod==0:
            # Keep the scallop and its neighbouring rows intact. Distribute
            # fewer bands over the broad root and unseen gingival return.
            keep=[0,1,2,3,4,6,7,9,10,11,12]
            pts,shades,texture=(np.asarray(a)[:,keep] for a in (pts,shades,texture))
    n=len(pts[0])
    idx=np.arange((len(pts)-1)*n).reshape(-1,n)[:,:-1].ravel()
    f=np.c_[idx,idx+n,idx+n+1,idx+1]
    if arch.lower:f=f[:,::-1]
    return np.vstack(pts),np.vstack(texture),f,np.vstack(shades)

def combine(parts):
    v=[];tex=[];f=[];color=[];lower=[]
    size=0
    for (p,uv,q,c),lo in parts:
        v.append(p);tex.append(uv);f.append(q+size);color.append(c)
        lower.append(np.full(len(p),lo,dtype='f'));size+=len(p)
    return np.vstack(v),np.vstack(tex),np.vstack(f),np.vstack(color),np.hstack(lower)

def jaw_delta(fit,p,amount=1.):
    cfg=fit.cfg.get('dentition',{})
    joint=np.array(cfg.get('hinge',[0,24,-79.]))
    angle=cfg.get('jawAngle',.312)*amount
    c=np.cos(angle);s=np.sin(angle)
    rotation=np.array([[1,0,0],[0,c,-s],[0,s,c]])
    glide=np.array(cfg.get('glide',[0,cfg.get('jawGlide',.6),2.1]))
    return (p-joint)@rotation.T+joint-p+amount*glide

def incisal_support(m):
    """Trust an exposed cutting edge only when both sides agree in head space."""
    if m.get('lowerTip') is None or m.get('upperEdge') is None:return 0.
    if m['upperEdge']-m['lowerTip']<1.6:return 0.
    row=np.asarray(m.get('regions',{}).get('mandible',[]))
    if row.ndim!=2 or row.shape[1]!=3:return 0.
    x,y,base=row[abs(row[:,0])<7.].T
    if len(x)<6 or min(-x.min(),x.max())<3.:return 0.
    # A thin fragment can be a reflection or a mislabelled gum margin.
    spread=np.median(abs(y-np.median(y)))
    visible=np.median(y-base)
    steady=ramp(.62,.19,spread)*ramp(.49,1.14,visible)
    return float(steady*ramp(.54,.84,m['confidence'])*ramp(6.2,10.,np.ptp(x)))

def jaw_samples(fit,arcs=None):
    """Inverse projection of the mandibular incisal edge at measured poses."""
    from articulation import pose_weights
    cfg=fit.cfg['dentition']
    if arcs is None and fit.identity.get('jawSamples'):
        return {'__'+k:(v['control'],v['excursion']) for k,v in fit.identity['jawSamples'].items()}
    arch=Arch(fit,True)
    edge=arch.place(np.array([2.6]),np.array([cfg['lowerEdge']]),np.array([-.94]))[0]
    home=(fit.dental_origin[1]-fit.eye_y)*100
    upper=cfg['upperEdge']
    if arcs is not None:
        p,lower=arcs
        center=abs(p[:,0])<5.45
        low=p[center&lower]
        high=p[center&~lower]
        def tip(row,highest):
            samples=[]
            for side in (-1,1):
                sidepoints=row[row[:,0]*side>.32]
                index=sidepoints[:,1].argmax() if highest else sidepoints[:,1].argmin()
                samples.append(sidepoints[index])
            return np.mean(samples,axis=0)
        edge=tip(low,True)
        upper=tip(high,False)[1]
    steps=np.linspace(0,1,101)
    levels=[home+edge[1]+jaw_delta(fit,edge,t)[1] for t in steps]
    result={}
    for k,data in fit.studies.items():
        m=data['mouth']
        from crown_study import lower_only
        isolated=lower_only(m)
        if m['aperture']<5.5 and not isolated:continue
        target=m.get('lowerTip')
        # A registered macro can measure the lower row even when the lip
        # outlines are sparse. Express this thickness from the lower lip
        # in the landmark frame. Preserve the separate lip confidence.
        pair=m.get('pairedEnamel')
        if pair and target is None:
            target=m['lips'][2][20]+pair['lowerMm']
        top=m.get('upperEdge')
        if top is not None and (target is not None or k=='gentle'):
            # Read the bite within one image. At a small smile the shadowed
            # strip may be too small to label. Keep the arches together if
            # this character's fuller smile already establishes contact.
            if target is None:
                full=fit.studies.get('full',{}).get('mouth',{})
                if full.get('lowerTip') is None or full.get('upperEdge') is None:continue
                gap=np.clip(full['upperEdge']-full['lowerTip'],.0,1.3)
            else:
                gap=top-target
            if gap<1.6:
                target=home+upper-gap+.27
        if target is None:continue
        requested=pose_weights()[k].get('jawOpen',0)
        support=.62 if isolated else incisal_support(m)
        # Match the median cutting edge, allowing for the rounded bevel.
        desired=np.interp(target+.085-.20*support,levels[::-1],steps[::-1])
        # A synthetic double can suggest an impossible bite. The relaxed
        # contact is a hard bound and oblique measurements limit excursion.
        amount=np.clip(desired,max(.001,requested-.335),min(1.,requested+.18+.16*support))
        confidence=np.clip(m['confidence']*(1.13 if k in ('full','gentle','laugh','E') else 1.035 if k not in ('A','O') else .855),.25,.997)
        if pair:
            confidence=pair['confidence']
            if m.get('marginDropMm') and pair.get('lowerMargin'):
                # Independent colour boundaries on both sides support
                # this particular jaw target. Lip confidence stays sparse.
                seen=pair['lowerMargin']['samples']
                confidence+=.90*ramp(12,26,seen)*max(0.,.984-confidence)
        confidence=confidence+support*(.984-confidence)
        # Account for the exact activation of the contact correction.
        # Use the same coefficient that the real-time driver computes.
        u=pose_weights()[k].get('__'+k,1.)
        result['__'+k]=(requested,np.clip(requested+confidence*(amount-requested)/max(.7,u),.0,1.))
    return result

def seat_return(fit,skin,p,q,lower,lod):
    """Find the smallest lift for an unseen posterior gum return under rotation.

    Only the underside of the lower arch can move. Keep all crowns, their
    gingival margins, the anterior gums and the jaw transform unchanged.
    No collision means the original positions are returned byte for byte.
    """
    import bpy
    from mathutils.bvhtree import BVHTree
    from base import triangles
    weight=lower*ramp(-15.,-24.,p[:,1])*ramp(-23.,-40.,p[:,2])
    tri=triangles(q)
    tri=tri[(weight[tri]>0.).any(1)]
    if not len(tri):return p
    keep,indices=np.unique(tri,return_inverse=True)
    facets=indices.reshape(-1,3).tolist()
    face=triangles(skin.f)
    rest=(skin.v-fit.dental_origin)*100.
    walls=[]
    for t in (1.,.94,.83,.68,.5,0.):
        v=rest+100.*(t*skin.shapes['jawOpen']+4*t*(1-t)*skin.shapes.get('__jawArc',0.))
        # Reject only triangles wholly outside the swept lower arch.
        use=np.all((v[face].max(1)>[-45.,-60.,-95.])&(v[face].min(1)<[45.,4.,-10.]),axis=1)
        ids,f=np.unique(face[use],return_inverse=True)
        walls.append((t,BVHTree.FromPolygons(v[ids].tolist(),f.reshape(-1,3).tolist(),all_triangles=True)))
    def contacts(lift):
        gum=p[keep].copy()
        gum[:,1]+=lift*weight[keep]
        for t,wall in walls:
            v=gum+jaw_delta(fit,gum,t)
            if wall.overlap(BVHTree.FromPolygons(v.tolist(),facets,all_triangles=True)):
                return True
        return False
    if not contacts(0.):return p
    # Keep several millimetres of material below the roots. A more severe
    # conflict needs extra evidence and will fail the independent bite test.
    for step in range(1,17):
        lift=.25*step
        if not contacts(lift):
            if step<16 and not contacts(lift+.25):lift+=.25
            p=p.copy()
            p[:,1]+=lift*weight
            print(fit.d.name,'lower gum return lift (mm)',lod,lift,flush=True)
            break
    return p


def dentition(fit,joints,doc,lod,skin=None):
    measures=measure(fit)
    age=fit.cfg['age']
    cfg=fit.cfg.get('dentition',{})
    lower_studies={}
    if 'lowerSize' in cfg:
        from occlusal import front_shapes
        lower_studies=front_shapes(fit)
    if doc is not None:
        path=fit.d/'maps/enamel.jpg'
        if lod==0 or not all((path.parent/k).exists() for k in ['enamel.jpg','enamel-n.jpg','gum.jpg','gum-n.jpg']):
            atlas(fit,measures,path,lower_studies)
            gingiva(fit,path.parent)
        doc.material('Teeth',[1.,1.,1.],.215,dict(base=path,normal=path.parent/'enamel-n.jpg'))
        doc.material('Gingiva',[1.,1.,1.],.263,
                     dict(base=path.parent/'gum.jpg',normal=path.parent/'gum-n.jpg'),double=True)
    seed=cfg.get('seed',int(1000*age))
    rng=np.random.default_rng(seed)
    elements={'Teeth':[],'Gingiva':[]}
    measurements=[]
    for lower in (False,True):
        arch=Arch(fit,lower)
        specs={-1:[],1:[]}
        for side in (-1,1):
            row=(side>0)+2*int(lower)
            start=cfg.get('gap',.07)*.5 if not lower else .011
            for i in range(7):
                observed=measures.get((side,i)) if not lower else lower_studies.get((side,i,True))
                if lower:
                    width=[5.35,5.83,6.96,7.15,7.63,10.2,9.6][i]
                    h=[7.8,7.6,8.6,7.4,7.3,7.7,7.1][i]
                    edge=cfg.get('lowerEdge',.35)+[0,.21,.53,.15,.22,.33,.6][i]
                else:
                    width=[8.66,6.8,7.6,7.2,7.1,10.7,9.96][i]
                    h=[9.7,8.,8.5,7.6,7.6,7.9,7.4][i]
                    rise=[0,1.2,1.4,2.,2.85,3.41,4.4][i]
                    if observed is not None:
                        width,h,rise=[observed[k] for k in ('width','height','rise')]
                    edge=cfg.get('upperEdge',-2.55)+rise
                dims=cfg.get('lowerSize' if lower else 'upperSize')
                if dims:
                    width,h=dims[0][i],dims[1][i]
                    if observed is not None and not lower:
                        width*=np.clip(observed['width']/np.mean([measures[j,i]['width'] for j in (-1,1) if (j,i) in measures]),.96,1.04)
                        h*=np.clip(observed['height']/np.mean([measures[j,i]['height'] for j in (-1,1) if (j,i) in measures]),.95,1.05)
                        h+=.31 if i<2 else .22
                if cfg.get('relief') and not lower:
                    if i>=3:h-=.18
                    if i==0:h+=.36
                    if i==1:h+=.54
                    if i==2:h+=.21
                f=(.37+age*1.1)*(.84 if lower else .46)
                width*=1+rng.normal(0,.026*f)
                edge+=rng.normal(0,.24*f)
                if 'biteRise' in cfg and not lower and i==1:edge-=.49
                params=[rng.normal(0,.48*f),rng.normal(0,1.15*f),rng.normal(0,.28*f),np.array([1.,.992,.98])*rng.uniform(.91,1.01)]
                if 'edgeRefinement' in cfg:
                    adjustment=cfg['edgeRefinement'][row*7+i]
                    edge+=adjustment
                    h+=adjustment*(.5 if lower else -.53)
                if not lower and 'crownExtension' in cfg:
                    h+=cfg['crownExtension'][row*7+i]
                # Optional art direction for selected crowns, specified by arch and side.
                key=('L' if lower else 'U')+('L' if side>0 else 'R')+str(i+1)
                if key in cfg.get('adjust',{}):
                    off=cfg['adjust'][key]
                    edge+=off.get('edge',0)
                    params[0]+=off.get('cant',0)
                    params[1]+=off.get('twist',0)
                    params[2]+=off.get('depth',0)
                    params[3]*=off.get('tint',[1,1,1])
                size=(float(width),float(h),float(edge))
                measurements.append(dict(tooth=key,width=size[0],height=size[1],edge=size[2],measured=observed is not None,
                                          source=observed.get('source') if observed else 'prior'))
                specs[side].append((start,size,params))
                piece=crown(arch,start,i,side,size,observed,row,lod,params,finish=skin is not None)
                elements['Teeth'].append((piece,lower))
                start+=width-(.13 if i==0 else .19 if i==1 else .97 if i==2 and not lower else .31)
        # Separation is a geometry constraint. It applies even when no
        # additional enamel relief study was supplied with a fitted arch.
        if fit.identity or cfg.get('relief'):
            from proximal import arrange
            arrange(elements['Teeth'],lower,cfg.get('gap',0.))
        row=[piece for piece,bottom in elements['Teeth'] if bottom==lower] if fit.identity or cfg.get('relief') else None
        elements['Gingiva'].append((gum(arch,specs,lod,row,lower_studies if lower else measures),lower))
    if doc is not None and lod==0:(fit.d/'maps/bite.json').write_text(json.dumps(measurements,indent=2))
    results=[]
    for name,pieces in elements.items():
        p,uv,q,color,lo=combine(pieces)
        if name=='Gingiva' and skin is not None and (fit.identity or {}).get('captureMode')=='compact':
            p=seat_return(fit,skin,p,q,lo,lod)
        local=p*.01+fit.dental_origin
        move=dict(jawOpen=jaw_delta(fit,p)*.01*lo[:,None])
        if fit.identity:
            move['__jawArc']=jaw_delta(fit,p,.5)*.01*lo[:,None]-.5*move['jawOpen']
            for key,(t,u) in jaw_samples(fit).items():
                move[key]=jaw_delta(fit,p,u)*.01*lo[:,None]-t*move['jawOpen']-4*t*(1-t)*move['__jawArc']
        for k,disp in [('jawForward',[0,-4.22,5.86]),('jawLeft',[4.53,-3.22,.42]),('jawRight',[-4.53,-3.22,.42])]:
            move[k]=lo[:,None]*disp*.01
        results.append(Mesh(name,local,q,uv,q,name,bone_weight(joints,len(p)),move,colors=np.clip(color,0,1)))
    return results
