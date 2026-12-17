"""Deformation transfer and inverse fitting for HM08 and its anatomical studies."""
import json,subprocess
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from functools import lru_cache
from base import ROOT,T,obj,FACS,unit,normals,ramp,catmull,triangles,subset
from conform import mirror,neighbor,islands,UPPER,LOWER
from character_fit import value
from observations import BROW,CHEEK,SAMPLES
from raster import raster

@lru_cache()
def pose_weights():
    query="""import {studyPoses,resolvePoses} from './web/poses.js'
    console.log(JSON.stringify(Object.fromEntries(Object.entries(studyPoses).map(([k,v])=>[k,resolvePoses(v)]))))"""
    return json.loads(subprocess.check_output(['node','--input-type=module','-e',query],cwd=ROOT))

def transfer(fit,stack):
    # Local least-squares deformation gradients, using a six-step heat
    # neighbourhood to obtain an overdetermined support for each vertex.
    # A normal constraint completes the rank in near-planar neighbourhoods.
    f,ft,tag=islands()
    ids,_,q,_=subset(f,ft,(tag==0)|(tag==1))
    v0=obj(T/'base.obj')[0][ids];v=fit.v[ids]
    W=neighbor(len(ids),q)
    def heat(a):
        for _ in range(6):a=.18*a+.82*(W@a)
        return a
    def outer(a,b):return a[:,:,None]*b[:,None,:]
    a=v0-heat(v0);b=v-heat(v)
    def cov(u,w):
        return heat(outer(u,w).reshape(len(v),-1)).reshape(-1,3,3)-outer(heat(u),heat(w))
    E=np.eye(3)[None];n0=normals(v0,q);n=normals(v,q)
    C=cov(v0,v0)
    K=(.31*np.trace(C,axis1=1,axis2=2))[:,None,None]
    prior=.093*K*E
    G=(cov(v,v0)+K*outer(n,n0)+prior)@np.linalg.inv(C+K*outer(n0,n0)+prior+1.e-10*E)
    u,s,vt=np.linalg.svd(G)
    g=u@(np.clip(s,.69,1.42)[:,:,None]*vt)
    g[np.linalg.det(g)<.5]=np.eye(3)
    g=heat(g.reshape(len(ids),-1)).reshape(-1,3,3)*.52+.48*g
    g=.65*g+.35*E
    # Retain bespoke globe contact and rigid jaw kinematics. They are
    # re-solved in the target frame, independently of soft tissue.
    chosen=[i for i,k in enumerate(FACS) if k.startswith(('mouth','nose','brow','cheek'))]
    stack[ids[:,None],chosen]=np.einsum('ijk,imk->imj',g,stack[ids[:,None],chosen])
    return stack

# Ordered margin, inner return, and outer roll. These are topological
# landmarks on HM08, shared across every fitted character.
ROWS=[
    [UPPER,[520,7267,7268,7261,7262,11962,7263,7181,7180,7196,10399,7194,7195],
        [468,7224,7221,7218,7213,11955,7209,7177,7176,7190,10401,7188,7189],
        [455,7214,7210,7215,7211,11953,7207,7173,7172,7184]],
    [LOWER,[523,7264,7265,7266,7206,7205,10376,7195],
        [494,7243,7237,7231,7198,7203,10374,7189],[496,7245,7239,7233,7200,7201]]
]
def both(r):
    return np.r_[mirror()[r[:0:-1]],r]

def vestibule(fit):
    """Turn the oral lining back from the corner and into the cheek.
    The mesh and the oral lining meet on this ring. Apply the same offsets
    before splitting charts so neither piece can open a crack.
    """
    f,ft,tag=islands()
    ids=np.unique(f[tag==1])
    x,y,z=((fit.v[ids]-fit.v[474])*100).T
    lateral=ramp(17,26,abs(x))*ramp(-36,-20,z)
    w=np.exp(-((y-1.6)/8.5)**2)*lateral
    shoulder=ramp(15.,22.,abs(x))*ramp(27.,22.,abs(x))*ramp(-27,-17,z)
    v=np.c_[-np.sign(x)*w*2.9,w*.14,w*.20+.90*shoulder]
    return ids,w,v

def sample_mesh(fit,weights,shapes):
    p=fit.v.copy()
    for k,u in weights.items():
        if u and k in shapes:p+=u*shapes[k]
    return p

def normalised(fit,v):return (v-[0,fit.eye_y,fit.eye_z])*100

def build_surface(fit):
    f,ft,tag=islands()
    ids,_,q,_=subset(f,ft,tag==0)
    S,quads=catmull(len(ids),q)
    sel=(S@fit.v[ids])[quads].mean(1)
    x,y,z=((sel-fit.v[474])*100).T
    near=(np.abs(x)<53)&(abs(y)<53)&(z>-48)
    return ids,S,triangles(quads[near])

def aperture(surface,v,m):
    ids,S,t=surface
    s=7.
    y0=np.mean(np.array(m['lips'])[1:3,20])
    a=(S@v[ids]-[0,y0,0])*[s,-s,1]+[308,189,0]
    q,b,z=raster(a,t,616,378)
    xx=np.linspace(m['left'],m['right'],len(SAMPLES))
    cols=np.rint(xx*s+308).astype(int).clip(0,615)
    upper,lower=np.array(m['lips'])[1:3]
    valid=q[:,cols]<0
    valid&=abs(np.arange(len(q))[:,None]-189)<s*(m['aperture']*.66+7)
    high=(189-valid.argmax(0)+.5)/s+y0
    low=(189-(len(q)-valid[::-1].argmax(0))+.5)/s+y0
    inside=valid.any(0)
    middle=(upper+lower)*.5
    high=np.where(inside,high,middle);low=np.where(inside,low,middle)
    return high,low

def supported_depth(sx,z,origin):
    """Keep the wet edge in front of the arch, in its rest frame (mm).

    The arch follows the upper central seam. Its centre need not coincide
    with the midpoint of the pupils. This is a lower bound only, so actual
    left and right travel can still differ.
    """
    return np.maximum(z,origin[2]-(4.32+.0190*(sx-origin[0])**2))


class PoseFit:
    def __init__(self,fit):
        self.fit=fit
        self.v=normalised(fit,fit.v)
        self.neutral=fit.studies['neutral']
        self.surface=build_surface(fit)
        f,ft,tag=islands()
        ids,_,q,_=subset(f,ft,(tag==0)|(tag==1))
        self.ids=ids
        self.where=np.full(len(fit.v),-1)
        self.where[ids]=np.arange(len(ids))
        self.W=neighbor(len(ids),q)
        self.L=sparse.eye(len(ids))-self.W
        # The base point pins prevent an edit at the mouth propagating
        # through a narrow cheek or an eyelid seam into the other features.
        x,y,z=(self.v[ids]-self.v[474]).T
        shell=normals(fit.v[ids],q)
        self.pin=.009+1.4*ramp(39,60,abs(x))+.8*ramp(32,59,abs(y))+1.8*ramp(-28,-47,z)
        self.reg=2.3*self.L.T@self.L+.16*(self.L.T+self.L)
        self.mask=ramp(58,38,abs(x))*ramp(52,34,abs(y))*ramp(-51,-31,z)
        # One set of mostly vertical tracks, ordered from upper to lower.
        self.sites=[both(row) for layers in ROWS for row in layers]
        self.indices=np.unique(np.concatenate(self.sites))
        fixed=np.zeros(len(ids))
        for k,r in enumerate(self.sites):
            fixed[self.where[r]]=[49,18,8,7.5][k%4]
        self.factor=splu((self.reg+sparse.diags(self.pin+fixed)).tocsc())
        self.fixed=fixed
        # Associate expressive anchors where the original reference ray
        # sees a forward-facing surface. Eyes have separate contact solvers.
        exposed=(shell[:,2]>.23)&(self.v[ids,2]>-26)
        sites=[*BROW,*CHEEK,4,98,327,2,97,326,199,152,175,211,431,36,266]
        lm=self.neutral['landmarks'][sites]
        distances,nearest=cKDTree(self.v[ids[exposed],:2]).query(lm)
        good=distances<6
        self.features=np.array(sites)[good]
        self.vertex=ids[exposed][nearest[good]]
        self.width=value(fit,'lips.width')
        self.controls=self.fit.identity['profiles']
        from expression_fields import FieldFit
        self.photometric=FieldFit(self)
    def tissue(self,current,k):
        f=self.fit;v=self.v
        d=f.studies[k];delta=d['landmarks']-self.neutral['landmarks']
        ids=self.features
        # Skin sliding, keyed to tracked medial and lateral cheek movement.
        goal=delta[ids]
        corrections=goal-(current[self.vertex,:2]-v[self.vertex,:2])
        dz=np.zeros(len(ids))
        if 'obliqueDelta' in d:
            predicted=(.682*goal[:,0]-d['obliqueDelta'][ids,0])/.731
            dz=np.clip(predicted-(current[self.vertex,2]-v[self.vertex,2]),-3,3)*.38
        response=np.c_[np.clip(corrections,-4.5,4.5),dz]
        x,y,z=v.T
        out=np.zeros_like(current);weight=np.zeros(len(v))
        for j,i in enumerate(ids):
            r=10.4 if i in BROW else 13.6 if i in CHEEK else 9.2
            center=v[self.vertex[j]]
            dist=np.sum(((v-center)/[r,r,14])**2,1)
            w=np.exp(-dist)*(.87 if i in BROW else .63)
            out+=response[j]*w[:,None]
            weight+=w
        out/=np.maximum(weight,1.)[:,None]
        # Preserve the globe aperture and the neck seam while permitting
        # cheek lift just underneath the lower lid.
        socket=np.hypot((abs(x)-31)/18,y/8.6)
        out*=(ramp(.91,1.53,socket)*ramp(-40,-20,z))[:,None]
        return current+out
    def desired(self,current,k):
        d=self.fit.studies[k]
        m=d['mouth']
        neutral=self.neutral['mouth']
        old=self.v
        # Compensate for small registration differences in the source masks.
        half=(m['width']+self.width-neutral['width'])*.5
        centre=(m['right']+m['left'])*.5
        a,b,c,e=np.array(m['lips'])
        pressed=m['aperture']<.55
        gain=value(self.fit,'softTissue.lipGain')
        target=current.copy()
        s_open=ramp(.15,5.4,m['aperture'])
        for j,rows in enumerate(ROWS):
            sign=1 if j==0 else -1
            seam,inner,roll,edge=[both(r) for r in rows]
            restx=old[seam,0]
            baseX=old[seam[len(seam)//2],0]
            u=(restx-baseX)/np.where(restx<baseX,baseX-restx[0],restx[-1]-baseX)
            u=np.clip(u,-1,1)
            # Volume-preserving roll on the vermilion and a unique
            # commissure shared by upper and lower strips.
            sx=centre+u*(half+.26)
            sy=np.interp(u,SAMPLES,(b if j==0 else c))
            sy+=sign*(-.115*(1-s_open)+.04*s_open)*ramp(1,.86,abs(u))
            thickness=np.maximum(.2,np.interp(u,SAMPLES,(a-b if j==0 else c-e)))
            # The profile is authoritative over a single oblique estimate.
            forward=self.controls.get(k,{}).get('projectionDeltaMm')
            dz=np.zeros_like(u)
            if 'obliqueDelta' in d:
                ref=np.array([61,0 if j==0 else 17,291])
                dis=d['landmarks'][ref]-self.neutral['landmarks'][ref]
                depths=(.682*dis[:,0]-d['obliqueDelta'][ref,0])/.731
                dz=np.interp(u,[-1,0,1],np.clip(depths,-9.,6.))
            default=(current[seam,2]-old[seam,2])
            travel=.66*default+.34*dz if 'obliqueDelta' in d else default
            if forward is not None:
                travel+=(forward[j]-travel[len(u)//2])*.71*ramp(.92,.17,abs(u))
            if k in ('U','O','pucker'):
                start=self.controls.get('pucker',{}).get('projectionDeltaMm',[3.5,4.2,0])[j]
                goal=start*(1.15 if k=='U' else .71 if k=='O' else 1.0)
                travel=.23*travel+.77*(goal-.81*abs(u)**2)
            z=old[seam,2]+travel
            # Keep enough roll to catch a highlight along the inside edge.
            # A bounded safety envelope protects the cavity wall behind it.
            z=supported_depth(sx,z,old[474])
            arch=np.c_[sx,sy,z]
            t=ramp(.99,.53,abs(u))
            target[seam]=arch
            for ids,sense in ((inner,-1),(roll,1)):
                diff=old[ids]-old[seam]
                if sense==-1:
                    dy=sign*(.28+.066*thickness)
                    dz=np.minimum(-.83,diff[:,2])
                    dx=diff[:,0]
                else:
                    dy=sign*(.10+np.clip(.186*thickness,.34,1.66))
                    dz=np.maximum(.72,diff[:,2])+.19
                    dx=diff[:,0]*1.05
                # Fade from the seal into the turning surface on opening.
                shifted=np.c_[dx,dy,dz]
                weight=ramp(1.02,.74,abs(u))*(.74+.26*s_open)
                if pressed:weight*=.16
                target[ids]=arch+diff+(shifted-diff)*weight[:,None]
            # The lip edge is a soft constraint, independently tracked to
            # preserve the full bow and lower cushion as corners move.
            edgeU=np.clip((old[edge,0]-baseX)/(self.width*.5),-1.,1.)
            edgeX=centre+edgeU*(half+.2)
            edgeY=np.interp(edgeU,SAMPLES,a if j==0 else e)
            moveZ=np.interp(edgeU,u,travel)
            edgeZ=old[edge,2]+moveZ+.43*np.sin(np.pi*np.clip(m['aperture']/19,0,1))*ramp(1,.2,abs(edgeU))
            candidate=np.c_[edgeX,edgeY,edgeZ]
            w=ramp(1.01,.70,abs(edgeU))
            target[edge]+=(candidate-target[edge])*(.89*w[:,None])
        return current+gain*(target-current)
    def carry(self,cur,target):
        out=cur.copy()
        rhs=(target[self.ids]-cur[self.ids])*self.fixed[:,None]
        change=self.factor.solve(rhs)
        out[self.ids]+=change*self.mask[:,None]
        return out
    def tuck(self,pose):
        # The free lining follows soft tissue, but a long pressure stroke can
        # put a non-shared interior point on the skin side of a folded lip.
        # Test in projection against the actual subdivided outside surface.
        ids,S,tri=self.surface
        f,ft,tag=islands()
        inner=np.setdiff1d(np.unique(f[tag==1]),ids)
        origin=self.v[474]
        uv=(S@pose[ids]-origin)*[9.,-9.,1.]+[360.,320.,0.]
        hit,bc,skin=raster(uv,tri,720,640)
        x,y,z=((pose[inner]-origin)*[9.,-9.,1.]+[360.,320.,0.]).T
        ix=np.rint(x).astype(int).clip(0,719)
        iy=np.rint(y).astype(int).clip(0,639)
        from scipy.ndimage import maximum_filter
        # A small local dilation avoids discontinuities where an edge
        # projects onto the open cavity between two adjacent skin triangles.
        top=maximum_filter(skin,5)[iy,ix]
        valid=(top>-30.)&(x>16)&(x<704)&(y>12)&(y<628)&(z>-28.)
        clearance=np.clip(z+2.6-top,0.,6.5)*valid
        pose[inner,2]-=clearance
        return pose

    def match(self,cur,k):
        pose=self.fit.studies[k]
        m=pose['mouth']
        from facial_tissue import pads
        goal=pads(self,self.tissue(cur,k),k)
        # Carry the modiolus and its surrounding cheek as a pad. The
        # tiny triangles wrapping the corner must follow the same path.
        ids=self.ids
        x,y,z=(self.v[ids]-self.v[474]).T
        gate=np.exp(-((abs(x)-23)/12.)**2-(y/10.)**2)*ramp(-32,-13,z)
        base=goal[ids]-self.v[ids]
        smooth=base.copy()
        for _ in range(10):smooth=.18*smooth+.82*(self.W@smooth)
        goal[ids]+=(smooth-base)*gate[:,None]*.87
        target=self.desired(goal,k)
        posed=self.carry(goal,target)
        posed=self.photometric.outer(posed,k)
        posed=self.photometric.fields(posed,k)
        if not pose.get('prior') and k in ('full','laugh','stretch','gentle','closedSmile','compress','anger'):
            from commissure import fit_volume
            posed=fit_volume(self.fit,posed,self.ids,k)
        from returns import shape
        posed=shape(self,posed,k)
        # Render the actual subdivided opening. Correct pressure at the
        # turning edge, invisible to point-only fitting, in the next pass.
        if m['aperture']>.72:
            for iteration in range(3):
                a,b=aperture(self.surface,posed,m)
                fix=posed.copy()
                for j,rows in enumerate(ROWS):
                    err=np.array(m['lips'][1+j])-(a if j==0 else b)
                    err=gaussian_filter1d(np.clip(err,-2.,2.),1.28)*ramp(1,.72,abs(SAMPLES))
                    for row,strength in zip(rows,[.91,1.,.65,.21]):
                        ids=both(row)
                        u=(posed[ids,0]-.5*(m['left']+m['right']))/(.5*m['width'])
                        fix[ids,1]+=strength*np.interp(u,SAMPLES,err)
                posed=self.carry(posed,fix)
        if k in ('pucker','O','U','M','closedSmile','parted','anger'):
            ids=self.ids
            a=posed[ids]-self.v[ids]
            weight=np.exp(-((abs(x)-25.)/6.)**2-(y/5.)**2)*ramp(-29,-18,z)
            for _ in range(12):
                a+=.68*weight[:,None]*((self.W@a)-a)
            posed[ids]=self.v[ids]+a
        from returns import fit_wetline,round_lips,wrap_lower
        posed=fit_wetline(self,posed,k)
        posed=round_lips(self,posed,k)
        posed=wrap_lower(self,posed,k)
        return self.tuck(posed)


def fit_motion(fit,shapes):
    from compact_fit import targets
    fit=targets(fit)
    from contact import Collar
    collar=Collar(fit)
    collar.rest(fit,shapes)
    p=PoseFit(fit)
    v=p.v
    x,y,z=v.T
    mx,my,mz=(v-v[474]).T
    age=fit.cfg['age']
    roll=ramp(-18,-5,mz)*ramp(25,11,abs(mx))*ramp(15,5,abs(my))
    for key in ('mouthRollUpper','mouthRollLower'):
        move=shapes[key]
        move[:,2]*=1-.67*roll
        move[:,2]+=.014*roll
    wall=ramp(-23,-10,mz)*ramp(22,12,abs(mx))*ramp(15,7,abs(my))
    shapes['jawOpen'][:,2]+=.013*wall*ramp(-4,1,my)
    # Isolated excursion must clear the swept inner surface at the peak
    # of the individual glide, before the registered poses are fitted.
    glide=value(fit,'jaw.glide')[2]
    base=ramp(-10.,-3.,my)*ramp(1.7,-.6,my)*ramp(18.,7.,abs(mx))*ramp(-24.,-9.,mz)
    shapes['jawOpen'][:,2]+=.01*(.63+.29*glide)*base
    support=ramp(14.,21.,abs(mx))*ramp(29.,24.,abs(mx))*ramp(-25.,-14.,mz)
    support*=ramp(-5.,1.,my)*ramp(13.,6.,my)*ramp(-6.,-13.,mz)
    shapes['jawOpen'][:,2]+=.0185*support
    for side in ('Left','Right'):
        gate=ramp(-.2,.2,mx if side=='Left' else -mx)
        shapes['mouthPress'+side][:,2]+=.016*support*(.78+.22*gate)
    for k in ('mouthLeft','mouthRight'):
        shapes[k][:,2]+=.008*wall
    pad=value(fit,'softTissue.cheekGain')
    # Combination shapes keep the cheek pad round during a squint and
    # prevent the corners stretching twice during speech through a smile.
    cheeks=np.exp(-((abs(x)-36)/16.)**2-((y+22)/12.1)**2)*ramp(-29,-11,z)
    shapes['__smileSquint']=cheeks[:,None]*[0,.014*pad,.017*pad]
    corners=np.exp(-((abs(mx)-22)/11.)**2-(my/12.5)**2)*ramp(-29,-12,mz)
    shapes['__smileSpeech']=corners[:,None]*np.c_[-.026*np.sign(mx),np.full(len(x),-.007),np.full(len(x),.019)]
    from dentition import jaw_delta
    jaw=jaw_delta(fit,v-v[474])*.01
    attach=ramp(-10,-23,my)*ramp(-54,-33,my)*ramp(-55,-26,mz)*ramp(46,27,abs(mx))
    shapes['jawOpen']+=(jaw-shapes['jawOpen'])*(.31*attach[:,None])
    shapes['__jawArc']=(jaw_delta(fit,v-v[474],.5)*.01-jaw*.5)*attach[:,None]
    for k,w in pose_weights().items():
        if k not in fit.studies or k in ('neutral','blink'):continue
        cur=normalised(fit,sample_mesh(fit,w,shapes))
        goal=p.match(cur,k)
        goal=collar.solve(goal,w)
        shapes['__'+k]=(goal-cur)*.01
    from mandible import couple
    p.photometric.notes['mandible']=couple(fit,shapes)
    from throat_motion import temper
    from mandible import release,cushion
    response=temper(fit,shapes)
    response['clearance']=release(fit,shapes['jawOpen'],*cushion(fit)[1:])
    p.photometric.notes['throat']=response
    from chin_pad import condition as shape_chin
    p.photometric.notes['chinPad']=shape_chin(fit,shapes)
    from submental import condition as shape_throat
    p.photometric.notes['submental']=shape_throat(fit,shapes)
    ids,gate,offset=vestibule(fit)
    for driver,factor in [('jawOpen',.8),('mouthSmileLeft',.12),('mouthSmileRight',.12)]:
        shapes[driver][ids]+=offset*(.01*factor)
    # Convex combinations of contact-free poses can still intersect the
    # incisor edges. Sample the swept lip wall, then store one smooth reserve
    # shape that vanishes at both measured endpoints.
    from lip_rings import refine,refine_aperture
    refine(p,collar,shapes)
    refine_aperture(p,shapes)
    from cheek_exposure import refine as fit_return
    p.photometric.notes['lowerLipReturn']=fit_return(p,shapes)
    from cheek_contour import refine as fit_turn,crest as fit_cheek_pad
    from alar_motion import refine as fit_nose
    p.photometric.notes['cheekContour']=fit_turn(fit,shapes,collar.teeth[0])
    p.photometric.notes['alarMotion']=fit_nose(fit,shapes)
    p.photometric.notes['cheekPad']=fit_cheek_pad(fit,shapes)
    from corner_profile import refine as fit_corners
    p.photometric.notes['corners']=fit_corners(p,shapes)
    from jaw_return import refine as open_jaw
    p.photometric.notes['jawReturn']=open_jaw(p,shapes)
    from labiodental import correct as fit_f
    p.photometric.notes['labiodental']=fit_f(fit,shapes,collar.teeth[0])
    shapes['__lipClear']=collar.reserve(fit,shapes)
    from pressure import correct,limit_release,translation_frames
    p.photometric.notes['pressurePasses']=correct(fit,shapes)
    p.photometric.notes['smileClearance']=limit_release(fit,shapes,collar)
    p.photometric.notes['jawTranslationPasses']=correct(fit,shapes,translation_frames(),translations=True)
    from character_fit import clean
    (fit.cache/'performance-fit.json').write_text(json.dumps(clean(p.photometric.notes),indent=2))
    return shapes
