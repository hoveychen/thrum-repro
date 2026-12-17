"""Generate layered ribbons from scalp coordinates and build spring chains along the locks."""
from bake import *
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter
import math

def atlas(fit):
    rng=np.random.default_rng(539)
    short=fit.cfg['style']=='swept'
    H,W=2048,256
    cards=[]
    for col,density in enumerate([190,172,140,99,69,46,19,6]):
        buf=np.zeros((H,W,4),np.uint8)
        shade=([92,84,76] if short else [45,28,21])
        buf[:,:,:3]=shade
        for strand in range(density):
            u=np.clip(rng.normal(.5,.184),.09,.91)
            v=np.linspace(0,1,100)
            w=(u-.5)*(.71+.34*np.sin(v*np.pi)-.4*v**5)
            bend=rng.uniform(-.09,.09)*v*v
            wave=rng.uniform(.012,.065)*np.sin(rng.uniform(3,14)*v+rng.random()*6.28)
            x=(.5+w+bend+wave+.024*np.sin(10*v+col))*W
            y=(v*(.985-rng.random()**2*.19)+.007+rng.random()*.025)*H
            path=np.c_[x,y].round().astype('i')
            tint=np.asarray(shade)*np.clip(rng.lognormal(.02,.43),.34,2.1)
            if short and rng.random()<.30:tint=np.array([185,179,164])*rng.uniform(.68,1.14)
            if not short and rng.random()<.13:tint=np.array([105,60,37])*rng.uniform(.65,1.13)
            width=int(rng.choice([1,1,2,2,3])) if col<6 else 2
            color=tuple((np.clip(tint,1,248)).tolist()+[255])
            cv2.polylines(buf,[path],False,color,width,cv2.LINE_AA)
        y=np.arange(H)/H
        buf[:,:,:3]=np.clip(buf[:,:,:3]*(.62+.42*ramp(0,.37,y))[:,None,None],0,255)
        buf[:,:,3]=(buf[:,:,3]*ramp(0,.074,y[:,None])*ramp(1,.82,y[:,None]))
        buf[:,:2,3]=0;buf[:,-2:,3]=0
        cards.append(buf)
    Image.fromarray(np.hstack(cards)).save(fit.d/'maps/fibres.png',compress_level=2)

def hairline(fit):
    # Register hairline using pupil spacing, retaining the asymmetric front outline.
    img=read(fit.d/'hairmask.png')
    hair=(img[:,:,0]>128)&(img[:,:,2]>128)
    orig,s=camera(landmarks(fit.d,'concept'),fit.cfg.get('pupilSpanMm',62.5)*.01)
    x=np.arange(hair.shape[1])
    y=orig[1]-np.arange(len(hair))
    edge=np.max(np.where(hair,np.arange(len(hair))[:,None],0),axis=0)
    good=(edge>0)&(abs(x-orig[0])<s*.59)&((orig[1]-edge)>.38*s)
    xx=(x[good]-orig[0])/s
    yy=(orig[1]-edge[good])/s
    if len(xx)<10:raise ValueError('Hairline not visible')
    yy=gaussian_filter1d(yy,5)
    return lambda x:np.interp(x,xx,yy)

class Scalp:
    def __init__(self,fit):
        self.short=fit.cfg['style']=='swept'
        self.fit=fit
        self.origin=np.array([0,fit.eye_y+.04,.52])
        self.rad=np.array([.74,.99,1.035] if self.short else [.68,.925,.938])
        f,ft,tag=islands()
        v=fit.v[np.unique(f[tag==0])]
        p=(v-self.origin)/self.rad
        p=p[(p[:,1]>-.74)&(abs(p[:,0])<1.09)&((p[:,1]>.11)|(p[:,2]<.6))]
        tree=cKDTree(unit(p))
        a,b=np.meshgrid(np.linspace(-np.pi,np.pi,256),np.linspace(0,2.36,180))
        direction=self.dir(a,b)
        distance,idx=tree.query(direction,k=5)
        wt=1/(.003+distance**2)
        r=(np.linalg.norm(p,axis=1)[idx]*wt).sum(2)/wt.sum(2)
        self.table=gaussian_filter(np.clip(r,.86,1.06),1.2)
        self.line=hairline(fit)
    def dir(self,a,b):
        return np.stack(np.broadcast_arrays(np.sin(a)*np.sin(b),np.cos(b),np.cos(a)*np.sin(b)),-1)
    def xyz(self,a,b):
        a,b=np.broadcast_arrays(a,b)
        scale=self.table[(abs(b)*179/2.36).astype(int).clip(0,179),((a%(2*np.pi)+np.pi)%(2*np.pi)*255/(2*np.pi)).astype(int)]
        return self.origin+self.dir(a,b)*self.rad*scale[...,None]
    def boundary(self,a):
        x=np.sin(a)*self.rad[0]*.72
        front=self.line(x)-.038
        # The temples turn down at the ends of the forehead, in front of the ears.
        y=front*(1-ramp(.78,1.37,abs(a)))+.08*ramp(.78,1.37,abs(a))
        y+=.093*np.exp(-((abs(a)-1.57)/.185)**2)-.57*ramp(1.59,2.36,abs(a))
        return np.arccos(np.clip((y-.04)/self.rad[1],-.94,.96))
    def normal(self,p):
        return unit((p-self.origin)/(self.rad**2))

def spring_rig(fit,joints):
    short=fit.cfg['style']=='swept'
    chains=[]
    for i in range(10):
        theta=.78+i*(2*np.pi-1.56)/9
        radial=np.array([np.sin(theta),0,np.cos(theta)])
        points=[]
        for k in range(4):
            h=([.82,.54,.27,.12] if short else [.75,.16,-.44,-1.02])[k]
            r=([.42,.61,.72,.74] if short else [.60,.88,.94,.87])[k]
            points.append(radial*r+[0,fit.eye_y+h,.52])
        chain=[]
        for k in range(3):
            bone=f'Lock_{i:02d}_{k}'
            joints[bone]=(points[k],points[k+1],chain[-1] if chain else 'Head')
            chain.append(bone)
        chains.append(chain)
    return chains

class Cards:
    def __init__(self,fit,joints,lod,chains):
        self.s=Scalp(fit)
        self.joints=joints
        self.chains=chains
        self.lod=lod
        self.rng=np.random.default_rng(1337)
        self.v=[];self.uv=[];self.f=[];self.n=[];self.w=[];self.count=0;self.cards=0
        self.offset=fit.eye_y
    def add(self,p,width,col,theta,twist,soft=1.,dynamic=True):
        self.cards+=1
        if self.lod==1 and (self.cards%3==0 or col==7):return
        if self.lod==2 and (self.cards%4!=0 or col>4):return
        if self.lod:
            p=p[np.unique(np.r_[np.arange(0,len(p),self.lod+1),len(p)-1])]
            width*=1.24 if self.lod==1 else 1.65
        n=len(p)
        d=unit(np.gradient(p,axis=0))
        v=np.linspace(0,1,n)
        normal=self.s.normal(p)
        radial=unit((p-self.s.origin)*[1,.16,1])
        radial=unit(normal*(1-v[:,None])+radial*v[:,None])
        side=unit(np.cross(d,radial))
        # Parallel transport the ribbon frame through tight bends and corkscrews.
        for i in range(1,n):
            prev=side[i-1]-np.dot(side[i-1],d[i])*d[i]
            if prev@side[i]<0:side[i]*=-1
            side[i]=unit(.65*prev+.35*side[i])
        angle=twist[0]+twist[1]*v
        side=unit(side*np.cos(angle[:,None])+np.cross(d,side)*np.sin(angle[:,None]))
        edge=width*(.40+.60*np.sin(v*np.pi)**.72-.361*v**6)
        pos=(p[:,None,:]+side[:,None,:]*edge[:,None,None]*np.array([-.5,.5])[None,:,None]).reshape(-1,3)
        idx=self.count+2*np.arange(n-1)
        self.f.append(np.c_[idx,idx+1,idx+3,idx+2])
        self.count+=n*2
        self.v.append(pos)
        self.uv.append(np.stack([np.tile((col+np.array([.002,.998]))/8,n),np.repeat(1-v,2)],1))
        self.n.append(unit(np.repeat(radial,2,0)+np.tile([-.34,.34],n)[:,None]*np.repeat(side,2,0)))
        w=np.zeros((n,len(self.joints)),dtype='f')
        names=list(self.joints)
        w[:,names.index('Head')]=1.
        if dynamic:
            chain=int(np.clip(round(((theta%(2*np.pi))-.78)*9/(2*np.pi-1.56)),0,9))
            if self.s.short:
                stage=2*v**1.5
            else:
                stage=np.clip((self.offset+.82-p[:,1])*1.9,0,3)*ramp(0,.24,v)
            wt=[ramp(i,i+1,stage)*soft for i in range(3)]
            w[:,names.index('Head')]=1-wt[0]
            for i,b in enumerate(self.chains[chain]):
                w[:,names.index(b)]=wt[i]-(wt[i+1] if i<2 else 0)
        self.w.append(np.repeat(w,2,axis=0))

    def sweep(self):
        r=self.rng;s=self.s
        for i in range(1570):
            fly=i>=1280
            col=int(r.choice([6,7])) if fly else int(r.choice([0,1,2,3,4,5],p=[.12,.15,.18,.21,.19,.15]))
            theta=r.uniform(-np.pi,np.pi)
            if i<420 or (fly and r.random()<.5):theta=r.uniform(-1.32,1.32)
            boundary=s.boundary(theta)
            beta=boundary*(1-.85*r.random()**2.05)
            if abs(theta)<1.29:beta*=.895
            elif abs(theta)<1.87:beta=min(beta,1.30)
            if 1.24<abs(theta)<1.67:beta*=.92
            steps=14 if abs(theta)<1.36 else 9
            t=np.linspace(0,1,steps+1)
            # Root lift, then short back and sides with a longer brushed crown.
            if abs(theta)<1.36:
                length=r.uniform(.48,1.17)
                a=theta-np.sign(.39-theta)*(.12+r.random()*.29)*np.sin(t*2.35)
                b=beta-t*length
                lift=r.uniform(.057,.153)*(1-.55*ramp(.45,1.32,abs(theta)))
                sweep=-.123*np.sin(t*np.pi*.79)*(1-ramp(.33,1.31,abs(theta)))
            else:
                a=theta+np.sign(theta)*r.uniform(.28,.65)*t
                b=beta+t*r.uniform(.03,.24)
                lift=r.uniform(.024,.062)
                sweep=0
            p=s.xyz(a,b)
            p[:,0]+=sweep
            amp=lift*(1.46 if fly else 1)
            p+=s.normal(p)*(amp*np.sin(t*2.47)**.82-.018+.011*np.sin(t*6+r.random()*4))[:,None]
            p[:,1]+=.009*np.sin(10*t+r.random()*3)
            if 1.1<abs(theta)<1.82:
                p[:,1]=np.maximum(p[:,1],self.offset+.123-.09*ramp(.62,.85,p[:,2]))
            if fly:
                p+=s.normal(p)*(.053*np.sin(t*3.1))[:,None]
            width=r.uniform(.056,.118) if not fly else r.uniform(.023,.055)
            self.add(p,width,col,theta,[r.uniform(-.95,.95),r.uniform(-.67,.67)],soft=.24,dynamic=beta>1.16)
    def curls(self):
        r=self.rng;s=self.s
        for i in range(344):
            fly=i>=296
            hero=i<92 or (fly and r.random()<.6)
            side=-1 if r.random()<.57 else 1
            a=side*r.uniform(.74,1.44) if hero else r.uniform(.97,np.pi*2-.97)
            if a>np.pi:side=-1
            end=r.uniform(-1.19,-.68)
            if hero and side>0:end+=r.uniform(.0,.28)
            if i%7==0:end+=.42
            layer=r.random()
            reach=(.77+.39*layer)*(1.05 if side<0 else .955)
            if not hero:reach-=.09
            startTheta=(a+np.pi)%(2*np.pi)-np.pi
            b0=s.boundary(startTheta)
            b=b0*(.07+.88*r.random()**1.5)
            root=s.xyz(startTheta,b)
            root[1]-=self.offset
            radial=np.array([np.sin(a),0,np.cos(a)])
            tang=np.array([np.cos(a),0,-np.sin(a)])
            if hero:
                # Off-centre part and swept forelocks. Preserve a clear brow and
                # turn the curls around (not through) the temple on each side.
                x=r.uniform(-.48,.245) if side<0 else r.uniform(.269,.50)
                y=float(s.line(x))+.038+.133*r.random()
                z=.52+s.rad[2]*np.sqrt(max(.035,1-(x/s.rad[0])**2-((y-.04)/s.rad[1])**2))
                root=np.array([x,y,z])
                top=np.array([x+side*.19,y+.105+.127*layer,z+.03])
                if abs(x)>.4:top[1]-=.12
                mid=np.array([side*(.50+.22*layer),.668+.13*layer,1.013+.18*r.random()])
            else:
                top=root+radial*.162+[0,.118,0]
                mid=radial*max(.67,reach*.73)+[0,min(top[1]-.06,.62+.29*layer),.53]
            bend=radial*reach+[0,.28,.52]
            if hero:
                bend[0]=side*(.59+.46*layer)
                bend[2]=r.uniform(.97,1.33)
            below=bend+[.068*side,-.70,.037]
            tail=below+[-.128*side,end-below[1],.035]
            if hero and side==1:
                bend[2]-=.135;below[2]-=.16
                below[0]+=.09
            controls=np.array([root,top,mid,bend,below,tail])
            dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(controls,axis=0),axis=1))]
            t=np.linspace(0,1,65)
            curve=CubicSpline(dist/dist[-1],controls,bc_type='natural')(t)
            phase=2*np.pi*(r.uniform(2.1,4.76)*t+r.random())
            torsion=(r.uniform(.036,.122)+(.025 if fly else 0))*ramp(0,.31,t)
            curve+=torsion[:,None]*(np.cos(phase)[:,None]*radial+np.sin(phase)[:,None]*tang)
            curve[:,1]+=.037*np.cos(phase+1.38)*ramp(0,.28,t)
            if hero and side<0:
                curve[:,0]+=ramp(.15,.55,t)*ramp(.82,.55,layer)*.11
                curve[:,0]=np.minimum(curve[:,0],-.527-.06*np.cos(t*7))
                curve[:10,0]=CubicSpline([0,5,10,11],[root[0],(root[0]+curve[10,0])*.5,curve[10,0],curve[11,0]])(np.arange(10))
            curve[:,1]+=self.offset
            col=int(r.choice([6,7])) if fly else int(r.choice([0,1,2,3,4,5],p=[.20,.22,.19,.15,.15,.09]))
            width=r.uniform(.089,.206) if not fly else r.uniform(.039,.084)
            self.add(curve,width,col,a,[r.uniform(-1.1,1.1),r.uniform(-2.2,2.2)])
    def edges(self):
        r=self.rng;s=self.s
        # A discontinuous row of baby hairs follows the registered temples.
        for i in range(173):
            a=r.uniform(-1.35,1.35)
            b=s.boundary(a)+r.uniform(-.085,.032)
            if abs(a)>1.16:b=min(b,1.32)
            t=np.linspace(0,1,10)
            side=-1 if a<.26 else 1
            azimuth=a+t*side*r.uniform(.09,.32)
            beta=b-r.uniform(.11,.34)*t
            p=s.xyz(azimuth,beta)
            p+=s.normal(p)*(-.009+r.uniform(.02,.076)*np.sin(t*2.8))[:,None]
            p[:,0]+=.009*np.sin(t*5)
            self.add(p,r.uniform(.026,.061),int(r.choice([5,6,6,7])),a,[.03,r.uniform(-.5,.5)],dynamic=False)
    def build(self):
        if self.s.short:self.sweep()
        else:self.curls()
        self.edges()
        f=np.vstack(self.f)
        return Mesh('Groom',np.vstack(self.v),f,np.vstack(self.uv),f,'Fibres',np.vstack(self.w),custom_n=np.vstack(self.n))

def hair(fit,joints,lod,chains,doc):
    path=fit.d/'maps/fibres.png'
    if not path.exists():atlas(fit)
    doc.material('Fibres',[1,1,1],.55,dict(base=path),alpha=True)
    return Cards(fit,joints,lod,chains).build()
