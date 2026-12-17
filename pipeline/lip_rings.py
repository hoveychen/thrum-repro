"""Coupled inner, wet, dry and skin contours around the mouth corners.

Global Cartesian offsets reverse individual short edges where the oral
fissure ends. Work in a moving arch frame centred on each corner, using
the same material columns in each radial loop. Do the eyelid-like closure
and the turn into the cheek in that frame before the hard contact pass.
"""
from functools import lru_cache
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import splu
from base import T,obj,ramp,unit,subset
from conform import mirror,neighbor,islands

# One side of the canonical template. Rows run from the buccal lining
# through the wet junction (row 2) and out into the cheek. The twelfth
# interval from the upper centre ends at the commissure.
RINGS=np.array([
 [537,7282,7283,7276,7277,11961,7278,7270,7269,7273,10398,7271,7272,10377,7274,7275,7281,7280,7279,540],
 [520,7267,7268,7261,7262,11962,7263,7181,7180,7196,10399,7194,7195,10376,7205,7206,7266,7265,7264,523],
 [474,7229,7228,7227,7226,11964,7225,7179,7178,7193,10400,7191,7192,10375,7204,7197,7230,7236,7242,493],
 [468,7224,7221,7218,7213,11955,7209,7177,7176,7190,10401,7188,7189,10374,7203,7198,7231,7237,7243,494],
 [509,7257,7256,7255,7254,11963,7253,7246,7247,7248,10402,7249,7250,10373,7252,7251,7258,7259,7260,513],
 [467,7223,7220,7217,7212,11954,7208,7175,7174,7187,10403,7185,7186,10372,7202,7199,7232,7238,7244,495],
 [466,7222,7219,7216,7211,11953,7207,7173,7172,7184,10404,7182,7183,10371,7201,7200,7233,7239,7245,496],
 [455,7214,7210,7215,7169,11956,7170,7171,7168,7167,10405,7162,7163,10370,7164,7165,7166,7235,7241,492],
 [362,7118,7117,7116,11938,11966,11943,7135,7123,7128,11942,7129,7122,11941,7133,7131,7130,11939,11940,5337],
 [5342,11945,11946,11947,11948,11965,11944,7134,7137,7138,10406,7139,7140,10369,7159,7160,7161,7234,7240,491],
 [5072,11687,11689,11752,11688,11749,11751,7132,7136,7434,10407,7435,7447,10368,7451,7452,7444,7445,7446,724]
])
BOOTH=[mirror()[RINGS],RINGS]

def frame(theta,side):
    c=np.cos(theta);s=np.sin(theta)
    return np.array([[side*c,0,-s],[0,1,0],[side*s,0,c]])

@lru_cache(maxsize=1)
def patch():
    f,ft,tag=islands()
    ids,_,quad,_=subset(f,ft,(tag==0)|(tag==1))
    J=np.full(f.max()+1,-1)
    J[ids]=np.arange(len(ids))
    W=neighbor(len(ids),quad)
    L=sparse.eye(len(ids))-W
    native=100*obj(T/'base.obj')[0]
    uvw=(native[RINGS]-native[7192])@frame(.704,1).T
    # Carry support into the cheek and the oral lining, never pin the
    # isolated shared seam without its neighbours.
    w=np.zeros(len(ids))
    w[J[np.asarray(BOOTH)]]=34.
    A=(1.34*L.T@L+.29*(L.T+L)+sparse.diags(.024+w)).tocsc()
    return uvw,ids,J,w,splu(A)

def corners(p,m):
    src,ids,J,locks,A=patch()
    target=p.copy()
    u,v,d=src.transpose(2,0,1)
    j=np.arange(20)
    r=np.arange(11)[:,None]
    old=100*obj(T/'base.obj')[0]
    t=np.abs(old[RINGS[2],0])/old[7192,0]
    expansion=ramp(38.,64.,m['width'])
    opening=ramp(.21,10.,m['aperture'])
    reach=.86+.37*expansion
    rad=.83+.36*opening+.14*expansion
    # Rotate progressively over the arch instead of using a single head-on
    # front plane. The two sides can have different curvature and travel.
    for sign,ix in zip((-1,1),BOOTH):
        C=p[ix[2,12]].copy()
        L=p[ix[2,7]]
        theta=np.clip(np.arctan2(L[2]-C[2],sign*(C[0]-L[0])),.46,1.04)
        basis=frame(theta,sign)
        seen=(p[ix]-C)@basis.T
        # The corner is a recess between the cheek and the lip, not the
        # forward-most point. Give the small, overlying pad actual depth.
        depth=np.median(seen[7:10,11:14,2])
        C+=basis[2]*np.clip((depth-1.76)*.47,-1.62,.24)
        C[2]-=.33*expansion
        C[1]-=.26*opening
        x0=m['left'] if sign<0 else m['right']
        a,b=np.array(m['lips'])[1:3]
        grid=np.linspace(m['left'],m['right'],41)
        X=x0-sign*(1.-t)*m['width']*.50
        height=np.where(j<=12,np.interp(X,grid,a),np.interp(X,grid,b))
        dy=height-height[12]
        # Turn the terminal sample under smoothly at both wet surfaces.
        height=np.clip(dy,-14,10)
        height[11:14]+=np.array([.16,0.,-.23])*opening
        height+=np.where(j<12,.076,np.where(j>12,-.076,0.))*(1.-opening)
        y=(v-v[2:3])*(.91+.30*opening)+height[None,:]
        y+=v[2:3]*.28
        # Preserve relative spacing along the folds. No term moves the two
        # adjacent lips independently at the shared end of the opening.
        S=u*reach
        D=d*rad
        S+=.19*np.sin(np.linspace(0,np.pi,len(u)))[:,None]
        # Allow lower lip to rotate back into cheek as it opens.
        D-=.67*ramp(12,15,j)[None,:]*opening
        Q=C+np.stack([S,y,D],axis=-1)@basis
        wt=ramp(.65,.914,t)[None,:]*ramp(11.45,7.23,r)
        wt=np.clip(wt,0.,1.)
        target[ix]=p[ix]+(Q-p[ix])*wt[:,:,None]
    change=A.solve(locks[:,None]*(target[ids]-p[ids]))
    out=p.copy()
    out[ids]+=change
    return out

def envelope(p,m):
    """Press the upper/lower margins about the SAME registered contact.

    A broad mouth can contain sealed portions on both sides of a vowel.
    Compare strips in X, since a lower lip has fewer control points than
    its upper partner. Move the lining under the roll in the same pass.
    """
    out=p.copy()
    grid=np.linspace(m['left'],m['right'],41)
    ul,ll=np.asarray(m['lips'])[1:3]
    normal=(ul+ll)*.5
    gap=ul-ll
    mid=grid[20]
    for s,ix in zip((-1,1),BOOTH):
        X,Y,Z=out[ix].transpose(2,0,1)
        end=X[2,12]
        side=X[2,0]
        u=lambda x:np.maximum(0,(x-side)/(end-side))
        seam=np.clip(u(X[2]),0,1)
        # Keep central points on the same interpolant when the mask is
        # closed. A sparse lower curve under a dense upper one may otherwise
        # overshoot at individual knots.
        xx=X[2,19:11:-1]*s
        contact=np.interp(xx*s,grid,normal)
        contact[-1]=Y[2,12]
        for j,part in ((1,slice(0,12)),(-1,slice(19,12,-1))):
            a=seam[part]
            track=X[2,part]
            open_mm=np.interp(track,grid,gap)
            press=ramp(1.48,.24,open_mm)*ramp(1.015,.82,a)
            goal=np.interp(track*s,xx,contact)
            layer=out[ix[2,part],1]
            layer+=press*(goal+j*.024-layer)
            out[ix[2,part],1]=layer
            y0=np.r_[layer,Y[2,12]]
            x0=np.r_[track,end]*s
            for r,eps in ((1,.19),(0,.86),(3,.43),(4,.77)):
                ids=ix[r,part]
                x=X[r,part]
                threshold=np.interp(s*x,x0,y0)
                c=np.interp(x,grid,gap)
                h=ramp(1.4,.15,c)
                # Retain lip thickness beyond the wet reflection.
                b=np.maximum(.07,ramp(.984,.66,a))
                shift=eps*b
                current=p[ids,1]
                target=j*(current-threshold)
                fixed=np.maximum(shift,target)
                if r==1:fixed+=h*(.126*b-fixed)
                if r==0:fixed=np.maximum(fixed,.9*b)
                change=(fixed-target)*ramp(.935,.689,a)
                out[ids,1]=current+j*change
    return out

def revise(p,m,key=None):
    shaped=even_rows(envelope(corners(p,m),m))
    if 'seam' in m:
        line=m['seam']
        sx,sy,c=[np.array(line[k]) for k in ('x','y','weight')]
        edge=shaped[np.r_[BOOTH[0][2,:0:-1],BOOTH[1][2]]]
        upper=edge[7:-7]
        lower=np.r_[edge[7::-1],edge[-2:-8:-1]]
        def curve(q):
            a=q[np.argsort(q[:,0])]
            return np.interp(sx,a[:,0],a[:,1])
        y=.5*(curve(upper)+curve(lower))
        raw=sy-y
        dy=(raw-.76*gaussian_filter1d(raw,17))*c
        # The upper and lower wet boundaries need the same offset to seal.
        # Taper out through the dry lip. Keep the lining behind the teeth.
        strength=[0.,.61,1.,1.,.86,.66,.43,.27,.12,0.,0.]
        center=(m['left']+m['right'])*.5
        for j,g in enumerate(strength):
            if not g:continue
            ids=np.unique(np.asarray(BOOTH)[:,j])
            x=shaped[ids,0]
            slope=ramp(.365,.24,abs(x-center)/m['width'])
            shift=np.interp(x,sx,np.clip(dy*1.16,-.69,.99))*g*slope
            shaped[ids,1]+=shift
            depression=np.exp(-((x-center)/2.16)**2)*np.clip(line['notch'],0.,.9)
            shaped[ids,2]-=.64*g*depression
    if key=='pucker':
        # The edge of the pigment and the buried corner of the commissure
        # are different landmarks. Gather the roll radially into the
        # observed contact. The central dimple is a depression in depth,
        # not a literal opening in a closed pucker.
        center=(m['left']+m['right'])*.5
        end=np.mean([abs(shaped[ix[2,12],0]-center) for ix in BOOTH])
        target=.475*m['width']
        compress=np.clip(end-target,.61,2.1)
        x,y,z=(shaped-[center,shaped[474,1],shaped[474,2]]).T
        u=abs(x)/max(end,1.)
        w=ramp(1.69,1.,u)*ramp(19,9,abs(y))*ramp(-30.,-13.,z)
        shaped[:,0]-=np.sign(x)*(compress*ramp(0,1,u)+1.08*np.sin(np.pi*np.minimum(1,u)))*w
        cupid=np.exp(-((abs(x)-5.9)/5.7)**2)*.437-.41*np.exp(-(x/4.61)**2)
        shaped[:,1]+=cupid*w*ramp(10.,1.,abs(y))
        shaped[:,2]-=w*1.54*np.exp(-((x/4.28)**2+(y/1.76)**2))*ramp(3.2,1.,z)
    return shaped


def even_rows(p):
    """Keep the channels around the lip from doubling back under compression."""
    out=p.copy()
    for ix in BOOTH:
        for j,part in ((1,slice(0,9)),(-1,slice(19,15,-1))):
            a=ix[:,part]
            P=p[a]
            x,y,z=P.transpose(2,0,1)
            h=y*j
            # The lining passes behind the wet border before turning up
            # toward the gum. Leave room for tilted lip cross-sections.
            h[1]=np.maximum(h[1],h[2]+.115)
            h[0]=np.maximum(h[0],h[1]+.89)
            # Subdivide soft tissue height as an ordered interval. Spread
            # a correction over the neighbouring loops rather than creating
            # a new kink one row away.
            for _ in range(5):
                for i in [3,5,7,9,4,6,8]:
                    dx=np.maximum(.0,h[i]+.37-h[i+1])
                    shift=.54 if i<9 else .9
                    h[i]-=shift*dx
                    h[i+1]+=(1-shift)*dx
            out[a,1]=j*h
    return out

def refine(parent,collar,shapes):
    """Refine the complete deformed shapes. Transfer the change in rest
    position out of each corrective so that the offset is applied once.
    """
    from articulation import pose_weights,normalised,sample_mesh
    f=parent.fit
    poses=pose_weights()
    changes={}
    for k,w in poses.items():
        driver='__'+k
        if k!='neutral' and driver not in shapes:continue
        points=normalised(f,sample_mesh(f,w,shapes))
        adjusted=revise(points,f.studies[k]['mouth'],k)
        adjusted=parent.tuck(adjusted)
        adjusted=collar.solve(adjusted,w)
        changes[driver]=(adjusted-points)*.01
    base=changes.pop('__neutral')
    f.v+=base
    for key,delta in changes.items():
        coeff=poses[key[2:]][key]
        shapes[key]+=(delta-base)/coeff
    rest=normalised(f,f.v)
    moved,deltas=condition(rest,{k:d*100 for k,d in shapes.items()})
    f.v+=(moved-rest)*.01
    for k,d in deltas.items():shapes[k]=.01*d

def flow(q):
    """Orient the final vestibular return outwards, including the pressure
    moved by dental contact. The lining cannot overtake the lip in local
    arch coordinates when the corner is pulled behind the premolars."""
    p=q.copy()
    for sign,ix in zip((-1,1),BOOTH):
        j=np.r_[0:10,15:20]
        a=ix[:,j]
        t=np.r_[np.linspace(0,1.05,10),np.linspace(1.,0.,5)]
        n=np.stack([sign*np.sin(t),np.zeros_like(t),np.cos(t)],-1)
        # Relative depth along the arch normal, never pull a point towards
        # a crown already in contact. Shift a small amount into the cheek.
        for r,minimal in ((1,.40),(2,.54),(3,.43),(4,.16)):
            prior=p[a[r-1]];cur=p[a[r]]
            d=np.clip(minimal-((cur-prior)*n).sum(1),0.,3.55)
            move=d[:,None]*n
            p[a[r]]+=move
            for nxt in range(r+1,7):
                p[a[nxt]]+=move*(.55**(nxt-r))
        part=ix[3:11,4:11]
        h=p[part,1];old=h.copy()
        for _ in range(18):
            for r in (1,3,5,0,2,4,6):
                d=np.maximum(h[r]+.513-h[r+1],.0)
                h[r]-=.47*d;h[r+1]+=.53*d
        p[part,1]+=ramp(10.65,9.,np.arange(4,11))*(h-old)
    return p

def condition(v,d):
    from articulation import pose_weights
    bank=pose_weights()
    def pose(k):
        return v+sum(d[c]*amount for c,amount in bank[k].items() if c in d)
    measured={k:flow(pose(k)) for k in bank if '__'+k in d}
    v=flow(v)
    # The isolated jaw control uses the jaw study, with a passive upper
    # lip and the full measured range of the subject's hinge.
    x,y,z=(v-v[474]).T
    gate=ramp(-40,-22,z)*ramp(44,30,abs(x))*ramp(-56,-27,y)*ramp(25.,11.,y)
    jaw=measured['jaw']-v
    lower=ramp(3.2,-4.,y)
    extra=np.array([0.,-2.85,-.71])*lower[:,None]
    carry=jaw+extra
    carry[:,1]-=ramp(1.,5.,y)*ramp(40.,22.,abs(x))*1.91
    d['jawOpen']+=(carry-d['jawOpen'])*gate[:,None]
    for key,sign in [('jawLeft',1.),('jawRight',-1.),('jawForward',0.)]:
        move=np.c_[sign*(.54+2.01*lower),-.14-2.32*lower,(.34 if sign else 2.95)*(.2+.80*lower)]
        d[key]+=(move-d[key])*gate[:,None]
    from solo import distribute
    distribute(v,d,measured)
    for k,target in measured.items():
        key='__'+k
        d[key]+=(target-pose(k))/bank[k][key]
    return v,d


def refine_aperture(parent,shapes):
    """Fit the final pair of visible curves after soft tissue and pressure.

    Each material column around the mouth has one vertical degree of
    freedom. Back-project residuals through the rendered triangle and the
    subdivision stencils. The pressure of a tooth can change which strip
    of a lip is the visible boundary, so correspondences are refreshed.
    """
    from articulation import pose_weights,normalised,sample_mesh
    from observations import SAMPLES
    from raster import raster,interp
    ids,P,tri=parent.surface
    n=2*(RINGS.shape[1]-1)
    local=np.zeros((len(ids),n))
    for sign,ix in zip((-1,1),BOOTH):
        cols=sign*np.arange(RINGS.shape[1])%n
        for row,strength in enumerate((.66,.94,1.,.98,.93,.87,.79,.69,.52,.33,.13)):
            local[np.searchsorted(ids,ix[row]),cols]=strength
    J=P@local
    E=np.eye(n)
    D=E-np.roll(E,1,0)
    L=D.T@D
    prior=.22*L+.44*(L@L)+.108*E
    fit=parent.fit
    for k,w in pose_weights().items():
        target='__'+k
        if target not in shapes:continue
        obs=fit.studies[k]['mouth']
        if obs['aperture']<2.8 or obs['confidence']<.45:continue
        x=np.linspace(obs['left'],obs['right'],len(SAMPLES))
        upper,lower=np.array(obs['lips'])[1:3]
        center=np.mean([upper[20],lower[20]])
        span=obs['aperture']
        s=13.
        cols=np.rint(x*s+570).astype(int).clip(1,1138)
        wet=(upper-lower>.66)&(abs(SAMPLES)<.984)
        trust=ramp(.97,.79,abs(SAMPLES))*ramp(.42,2.4,upper-lower)
        pos=normalised(fit,sample_mesh(fit,w,shapes))[ids]
        total=np.zeros(n)
        trace=[]
        for _ in range(3):
            p=P@pos
            projection=(p-[0,center,0])*[s,-s,1]+[570,355,0]
            labels,b,_=raster(projection,tri,1140,710)
            slit=labels[:,cols]<0
            slit&=abs(np.arange(len(labels))[:,None]-355)<s*(span*.68+6.)
            top=slit.argmax(0)-1
            base=len(labels)-slit[::-1].argmax(0)
            valid=wet&slit.any(0)&(top>=0)&(base<len(labels))
            if valid.sum()<8:break
            col=np.tile(cols[valid],2)
            y=np.r_[top[valid],base[valid]]
            label=labels[y,col]
            if np.any(label<0):break
            actual=(355-y+np.repeat([-.5,.5],valid.sum()))/s+center
            residual=np.r_[upper[valid],lower[valid]]-actual
            trace.append(round(float(np.mean(abs(residual))),3))
            weights=np.tile(trust[valid],2)
            jac=interp(J,tri,label,b[y,col])
            rhs=jac.T@(weights*np.clip(residual,-2.,2.))-.35*(prior@total)
            step=np.linalg.solve((jac.T*weights)@jac+prior,rhs)
            limit=min(1.93,.32*span)
            step=np.clip(total+.805*step,-limit,limit)-total
            total+=step
            pos[:,1]+=local@step
        shapes[target][ids,1]+=.01*(local@total)/w[target]
        parent.photometric.notes.setdefault(k,{})['apertureErrorMm']=trace
