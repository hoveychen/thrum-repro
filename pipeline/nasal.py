"""Fit the alar rim to front and inferior observations on the HM08 cage.

The visible opening and the underside have separate constraints. Only the
anterior surface can inherit the photographed albedo. Projecting it straight
through a thin rim creates a second dark triangle on the rear wall.
"""
from functools import lru_cache
import cv2,numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from base import unit,ramp
from conform import mirror,neighbor
from cameras import project
from fit_capture import calibration
from raster import read,raster,interp,sample

# Two annular strips and blind end of each nasal passage. Fixed topology.
RIM=[7089,7090,7091,7092,7093,7094,7096,7105,7108,7107,7106,7125]
WALL=[7109,7110,7111,7112,7113,7114,7115,7141,7144,7143,7142,7126]
CUP=[7145,7146,7147,7148,7149,7150,7151,7152,7153,7154,7155,7156,7157,7158]
outer=[7043,7064,7068,7072,7076,7054,7095,7082,7087,7086,7083,7124]
def pair(ids,sign):
    return mirror()[ids] if sign<0 else np.asarray(ids)

def cavity(n):
    field=np.zeros(n)
    for sign in (-1,1):
        field[pair(RIM,sign)]=.18
        field[pair(WALL,sign)]=.79
        field[pair(CUP,sign)]=1.
    return field

def observe(fit):
    results={}
    for view in ('front','below'):
        front=view=='front'
        file=fit.d/('front.png' if front else 'scan/below.png')
        if not file.exists():continue
        photo=read(file)
        if front:
            px=fit.scale/100
            proj=fit.pixels(fit.v)
            rot=np.eye(3)
        else:
            cam=calibration(fit,view)
            px=cam[2]/100
            proj=project(fit.v,cam)[:,:2]
            rot=cam[0]
        gray=cv2.cvtColor(photo,cv2.COLOR_RGB2GRAY).astype('f')
        gray=cv2.GaussianBlur(gray,(0,0),px*.26)
        normal=file.with_name('normal.png' if front else 'below-normal.png')
        field=None
        if normal.is_file():
            field=unit((read(normal).astype('f')/127.5-1)*np.float32([-1,1,1]))
        for sign in (-1,1):
            # Centre the window on the vestibule, not on the visible alar tip.
            a=proj[pair([7090,7091,7110,7111,7106,7126,7125,7093],sign)].mean(0)
            x,y=np.rint(a).astype(int)
            radius=round(px*10.)
            roi=np.s_[y-radius:y+radius,x-radius:x+radius]
            luma=gray[roi]
            yy,xx=np.mgrid[:luma.shape[0],:luma.shape[1]]
            xx,yy=(xx+x-radius-a[0])/px,(a[1]-yy-y+radius)/px
            core=(xx/5.5)**2+(yy/(3.8 if front else 5.2))**2
            if (core<1).sum()<20:continue
            base=np.percentile(luma[(core>1.8)&(core<3.1)],65.)
            dark=np.percentile(luma[core<1],5.)
            quality=ramp(.10,.53,(base-dark)/max(1.,base))
            if quality<.16:continue
            u=np.clip((base-luma)/max(1.,base-dark),0,1.15)
            # Find a compact, dark component. Downweight a moustache and
            # the crease between the wing and the cheek.
            gate=ramp(2.8,1.14,core)
            weight=ramp(.63,.975,u)*gate
            if field is not None:
                n=field[roi]
                variance=1.-np.linalg.norm(cv2.GaussianBlur(n,(0,0),px*.84),axis=-1)
                weight*=.83+.28*ramp(.002,.106,variance)
            n,lbl,st,c=cv2.connectedComponentsWithStats((weight>.187).astype('B'))
            if n<=1:continue
            picks=[np.sum((weight*np.exp(-core))*(lbl==j)) for j in range(1,n)]
            choose=1+int(np.argmax(picks))
            w=weight*(lbl==choose)
            area=w.sum()/px**2
            if not 4.<area<108.:continue
            w=w/w.sum()
            center=np.array([(xx*w).sum(),(yy*w).sum()])
            X=xx-center[0];Y=yy-center[1]
            xy=np.stack([X.ravel(),Y.ravel()],-1)
            cov=(xy*w.ravel()[:,None]).T@xy
            size=np.sqrt(np.diag(cov))*4.
            results[view,sign]=(a+center*[px,-px],size,cov,quality,rot,px)
    return results

if __name__=='__main__':
    from conform import conform
    import sys
    for name in sys.argv[1:]:
        f=conform(name)
        for k,(c,s,C,q,r,z) in observe(f).items():
            wing=k[1]
            target=f.pixels(f.v) if k[0]=='front' else project(f.v,calibration(f,'below'))[:,:2]
            print(name,k,np.round(c,1),'w/h',s.round(2),'q',round(float(q),2),'offset vs rim',
                 np.round((c-target[pair(RIM,wing)].mean(0))/[z,-z],1))

def fit_rims(fit,cage,ids,quad):
    """Measure two soft apertures per side and reshape their three walls.

    A photographed opening is smaller than the complete ring. The inferior
    camera estimates the hidden axis. Only accept its depth correction if
    it agrees with the existing cartilage within a few millimetres.
    """
    scans=observe(fit)
    index=np.full(len(fit.v),-1)
    index[ids]=np.arange(len(ids))
    origin=np.r_[0,fit.eye_y,fit.eye_z]
    points=(cage-origin)*100
    fixed=np.zeros(len(points))
    d=np.zeros_like(points)
    stats=[]
    for sign in (-1,1):
        frontal=scans.get(('front',sign))
        if frontal is None:continue
        locate=lambda ring:index[pair(ring,sign)]
        rim,wall,cap,wing=map(locate,(RIM,WALL,CUP,outer))
        if min(np.r_[rim,wall,cap,wing])<0:continue
        primary=(frontal[0]-fit.center)/[frontal[5],-frontal[5]]
        w,h=frontal[1]
        q=float(frontal[3])
        # Suppress pigmentation extending into the moustache. Compare the
        # dark component with its counterpart and the lower-angle capture.
        other=scans.get(('front',-sign))
        if other is not None:
            dy=(frontal[0][1]-other[0][1])/frontal[5]
            if h>1.3*other[1][1] and dy>.12:
                primary[1]+=.76*dy
                h=.3*h+.7*other[1][1]
                q*=.76
        below=scans.get(('below',sign))
        base=points[rim].mean(0)
        z=base[2];extent=np.ptp(points[rim,2])
        bw=w
        if below is not None:
            mat=calibration(fit,'below')
            center=project(np.array([origin]),mat)[0,:2]
            off=(below[0]-center)/[below[5],-below[5]]
            lat,up=below[4][1,1:]
            dz=(off[1]-primary[1]*lat)/max(.18,up)-z
            z+=np.clip(dz,-1.25,4.0)*.62
            primary[0]+=.29*np.clip(off[0]-primary[0],-2.5,2.5)
            bw=below[1][0]
            extent=.66*extent+.34*np.clip((below[1][1]*1.21-h*lat)/max(.18,up),8.,14.)
        z=max(z,points[index[317],2]-.95)
        z=min(z,base[2]+1.9)
        extent=np.clip(.54*extent+3.4,8.0,11.3)
        width=np.clip(.37*w+.49*bw+.098*np.ptp(points[rim,0]),5.,9.2)
        height=np.clip(h,2.4,4.3)
        primary=np.clip(primary,base[:2]-[2.65,1.],base[:2]+[2.65,2.9])
        # Arc coordinates run from the high anterior rim around the
        # columella and posterior sill to the lateral ala.
        angle=np.deg2rad([0,36,71,107,141,171,192,209,228,251,282,322])
        a=np.sin(angle);b=np.cos(angle)
        x=primary[0]+sign*(-.629*width*a-1.05*b)
        y=primary[1]+.62*height*b-np.clip(1.95*height/width,.74,1.14)*a-.45+(.65 if below is not None else .33)*b
        depth=z+.5*extent*b-.58*a
        target=np.c_[x,y,depth]
        # Roll the posterior edge back to a real floor and turn the
        # complete wall inwards. Solve the blind end from its boundary.
        inward=np.array([-.55*sign,1.23,-.88])
        center=np.r_[primary,z]
        inside=center+.91*(target-center)+inward
        roll=center+1.22*(target-center)-inward*.48
        roll[:,1]-=.67*ramp(.28,-.48,a)
        roll[:,1]+=.93*ramp(-.35,-.84,b)
        roll[:,2]+=.77*ramp(-.60,-.96,b)
        mix=.92+.08*q
        for ring,goal,lock in ((rim,target,1.1),(wall,inside,1.42),(wing,roll,.21)):
            d[ring]=(goal-points[ring])*mix
            fixed[ring]=lock
        # The outer attachment is observed independently of the opening.
        # Preserve its lateral extent and projection as the sill rounds off.
        for j,g in [(6,.24),(7,.5),(8,.81),(9,.96),(10,.6),(11,.14)]:
            v=wing[j]
            carry=np.maximum(-2.,np.minimum(d[v],[.5,.9,1.3]))
            carry[:2]=np.clip(d[v,:2],-.35,.45)
            d[v]+=g*(carry-d[v])
            fixed[v]+=.83*g
        fixed[cap]=-1
        stats.append(dict(centre=primary,width=w,height=h,inferiorWidth=bw,confidence=q))
    if not stats:return cage,[]
    from elastic import relax
    fixed[fixed<0]=0
    trial=relax(points,quad,points+d,fixed)
    return cage+(trial-points)*.01,stats
