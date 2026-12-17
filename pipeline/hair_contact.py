"""Rest garment clearance and a direction-dependent motion budget in head space.

All maps use millimetres. Cast along the same axis used by the wind bases so
that both signs can share one conservative bound, even during a gust.
"""
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter1d, gaussian_filter1d
from base import unit, ramp
from exported import parse, joint_origins
from raster import raster, sample

WIND_MM = np.array([23.,3.,-4.])
MAX_DRIVE = 1.62    # full wind plus the maximum angular lag
LAYERS = ('Face','Neck','Storm collar','Collar','Piping')


class Contacts:
    scale = 3.
    size = 1230

    def __init__(self, s, body):
        head = joint_origins(body,('Head',))['Head']
        self.center = s.center
        self.layers = []
        self.axis = unit(WIND_MM)
        self.vertical = unit(np.cross(self.axis,[0.,0.,1.]))
        self.forward = np.cross(self.vertical,self.axis)
        self.basis = np.stack((self.forward,self.vertical,self.axis),1)
        self.wall = np.full((self.size,self.size,2),-10000.,dtype='f')
        self.top = np.full(self.wall.shape[:2],-10000.,dtype='f')
        verts,faces=[],[]
        for label,(v,tri,_) in parse(body,LAYERS,neutral=True):
            self.layers.append(label)
            local = (v-head+s.head-s.eye)*1000-self.center
            self.cast(local,tri)
            if label=='Face' and hasattr(s,'excursion'):
                # The root layer follows expressions. Reserve room for the
                # lower face during a gust that pushes free tips inwards.
                self.cast(local+s.normals*(s.excursion*1.45)[:,None],tri)
            if label!='Face':
                faces.append(tri.astype(int)+sum(map(len,verts)))
                verts.append(local+self.center)
                _,_,height = raster(np.c_[self.pixel(local[:,[0,2]]),local[:,1]],tri,self.size)
                np.maximum(self.top,height,out=self.top)
        from hair_segments import Surface
        self.outfit=Surface(np.concatenate(verts),np.concatenate(faces)) if faces else None
        # A small pad absorbs subpixel errors and leaves room for the
        # thickness of a clump. Keep empty pixels free beyond the silhouette.
        self.top = maximum_filter(self.top,size=15)
        # A thin collar has open seams. Cast the same conservative upper
        # envelope used for trimming, including its vertical boundary, into
        # both wind views. Otherwise a strand can slide under the seam.
        upper = maximum_filter(self.top,size=5)[::3,::3].clip(-230.)
        z,x = np.indices(upper.shape)*3./self.scale-self.size*.5/self.scale
        verts = np.c_[x.ravel(),upper.ravel(),z.ravel()]
        width = upper.shape[1]
        first = np.arange(upper.size).reshape(upper.shape)[:-1,:-1].ravel()
        cells = first[:,None]+[0,1,width+1,width]
        cells = cells[(upper.ravel()[cells]>-230).any(1)]
        if len(cells):
            self.cast(verts,cells[:,[0,1,2,0,2,3]].reshape(-1,3))
        self.wall = maximum_filter(self.wall,size=(7,7,1))

    def cast(self,points,tri):
        proj = points@self.basis
        uv = self.pixel(proj[:,:2])
        for i,sign in enumerate([1.,-1.]):
            _,_,z = raster(np.c_[uv,proj[:,2]*sign],tri,self.size)
            np.maximum(self.wall[:,:,i],z,out=self.wall[:,:,i])

    def pixel(self, xy):
        return xy*self.scale+self.size*.5

    def height(self,p):
        uv = self.pixel((p-self.center)[...,[0,2]])
        return sample(self.top,uv)+self.center[1]

    def trim(self,p):
        """End a descending lock at first contact. Never pull the root."""
        from hair_guides import sample as arc
        margin = self.height(p)+2.4
        low = (p[...,1]<margin)
        low[:,:2] = False
        hit = low.any(1)
        if not hit.any():
            return 0
        q = p[hit]
        distance = np.cumsum(np.c_[np.zeros(len(q)),np.linalg.norm(np.diff(q,axis=1),axis=2)],axis=1)
        target = distance[np.arange(len(q)),low[hit].argmax(1)-1]
        fraction = (target/np.maximum(distance[:,-1],1e-6)).clip(.15,1.)
        p[hit] = arc(q,np.linspace(0,1,q.shape[1])*fraction[:,None])
        return int(hit.sum())

    def scale_for(self,p,soft):
        proj = (p-self.center)@self.basis
        walls = sample(self.wall,self.pixel(proj[...,:2]))
        room = np.maximum(proj[...,2]-walls[...,0],-proj[...,2]-walls[...,1])
        factor = np.linspace(0,1,p.shape[1])**2.15
        travel = soft[:,None]*factor*np.linalg.norm(WIND_MM)*MAX_DRIVE
        ratio = np.clip((room-.65)/np.maximum(.001,travel),0,1)
        # Widen short contacts and feather into the rest of the lock.
        # Never smooth past the hard clearance limit.
        ratio = gaussian_filter1d(minimum_filter1d(ratio,size=3,axis=1),1.12,axis=1)
        return np.minimum(ratio,np.clip((room-.35)/np.maximum(.001,travel),0,1))


def swept_edges(surf,a,b,travel):
    x,y=a[:,:-1].copy(),b[:,1:]
    dx,dy=travel[:,:-1].copy(),travel[:,1:]
    # A root is an intended contact. Start the sweep 0.01 mm down its fibre.
    frac=np.minimum(1.,.01/np.maximum(np.linalg.norm(y[:,0]-x[:,0],axis=1),1.e-6))
    x[:,0]+=(y[:,0]-x[:,0])*frac[:,None]
    dx[:,0]+=dy[:,0]*frac[:,None]
    return surf.sweep(x,y,dx,dy)


def swept_limit(surface,p,soft,limit,ribbon=None):
    """Intersect the continuous segment motion with the current LOD triangles."""
    amp=soft[:,None]*np.linspace(0,1,p.shape[1])**2.15*limit*MAX_DRIVE
    travel=amp[...,None]*WIND_MM
    safe=swept_edges(surface,p,p,travel)
    if ribbon is not None:
        left,right=ribbon[:,:,0],ribbon[:,:,1]
        for a,b in ((left,left),(right,right),(left,right),(right,left)):
            np.minimum(safe,swept_edges(surface,a,b,travel),out=safe)
        bars=surface.sweep(left[:,1:],right[:,1:],travel[:,1:],travel[:,1:])
        np.minimum(safe,bars,out=safe)
    room=np.ones_like(limit)
    room[:,1:]=safe
    room[:,:-1]=np.minimum(room[:,:-1],safe)
    return limit*np.minimum(room,gaussian_filter1d(room,.96,axis=1,mode='nearest'))


def release_falloff(release,count):
    """Keep the original length response up to a lock, then flex the free end."""
    t=np.linspace(0,1,count)
    start=release[:,None]
    loose=np.clip((t-start)/np.maximum(.001,1.-start),0.,1.)
    flexible=(loose/np.maximum(t,.001))**2.15
    return np.where(start<=0.,1.,.045+.955*flexible)


def allowance(s,p,soft,ribbon=None,release=None):
    contact = getattr(s,'contacts',None)
    limit=contact.scale_for(p,soft) if contact else np.ones(p.shape[:2])
    if contact and ribbon is not None:
        for side in range(2):
            limit=np.minimum(limit,contact.scale_for(ribbon[:,:,side],soft))
    if release is not None and np.any(release):
        limit*=release_falloff(release,p.shape[1])
    if hasattr(s,'collider'):
        limit=swept_limit(s.collider,p,soft,limit,ribbon)
    outfit=getattr(contact,'outfit',None)
    if outfit is not None and ribbon is not None:
        limit=swept_limit(outfit,p,soft,limit,ribbon)
    return limit


def curve_allowance(s,p,soft,sub=4,release=None):
    """Include Catmull-Rom overshoot in the Blender motion envelope."""
    from hair_segments import subdivide
    from hair_fibres import widen_intervals
    limit=allowance(s,p,soft,release=release)
    if not hasattr(s,'collider') or sub==1:return limit
    exposure=soft[:,None]*np.linspace(0,1,p.shape[1])**2.15*limit*MAX_DRIVE
    # Negative spline weights can amplify local oscillation. Sum the
    # absolute contributions so both wind signs and any phases fit.
    before=np.pad(exposure,((0,0),(1,1)),mode='edge')
    before[:,0]=2*exposure[:,0]+exposure[:,1]
    before[:,-1]=2*exposure[:,-1]+exposure[:,-2]
    q=subdivide(p,sub)
    envelope=np.empty(q.shape[:2],'f')
    envelope[:,-1]=exposure[:,-1]
    for j in range(sub):
        t=j/sub
        weights=.5*np.array([t*(1-t)**2,2-5*t*t+3*t**3,t+4*t*t-3*t**3,t*t*(1-t)])
        envelope[:,j:-1:sub]=sum(w*before[:,i:i+p.shape[1]-1] for i,w in enumerate(weights))
    safe=swept_edges(s.collider,q,q,envelope[...,None]*WIND_MM.astype('f'))
    safe=safe.reshape(len(p),-1,sub).min(-1)
    room=minimum_filter1d(widen_intervals(safe),size=3,axis=1)
    weight=np.minimum(room,gaussian_filter1d(room,.96,axis=1))
    # At a sharp ear fold the cubic can cross between adjacent chords.
    # Bound every span over all phases and drives. Lowering the four
    # contributing controls together preserves the bound on neighbouring spans.
    safe=s.collider.curve_motion(p,exposure*weight,WIND_MM)
    if np.any(safe<1.):
        room=minimum_filter1d(widen_intervals(safe),size=3,axis=1)
        weight*=np.minimum(room,gaussian_filter1d(room,.96,axis=1))
    return limit*weight


def radial_penetration(s,q):
    """Approximate outer shell. This chart fills concavities at the nape."""
    dirs = unit((q-s.center)/s.axes)
    penetration = ((s.surface(dirs)-q)*unit(q-s.center)).sum(-1)
    penetration[:,0] = 0
    return penetration


def trial(s,q):
    penetration = radial_penetration(s,q)
    below = s.contacts.height(q)-q[...,1]
    below[:,0] = 0
    return dict(headPaths=int((penetration.max(1)>.5).sum()),
                maxHeadMm=round(float(penetration.max()),3),
                neckOrCollarPaths=int((below.max(1)>.5).sum()),
                maxNeckOrCollarMm=round(float(below.max()),3))


def report(s,g):
    """Check the actual guide paths through a range of signed load cases."""
    response = np.linspace(0,1,g.points.shape[1])**2.15*g.soft[:,None]
    p = g.points
    free = response[...,None]*WIND_MM
    constrained = free*curve_allowance(s,p,g.soft,release=g.release)[...,None]
    return dict(layers=s.contacts.layers,toleranceMm=.5,trimmed=getattr(s,"trimmed",0),
                unbounded={str(k):trial(s,p+k*free) for k in (-1,1)},
                constrained={str(k):trial(s,p+k*constrained) for k in (-MAX_DRIVE,-1,-.5,0,.5,1,MAX_DRIVE)},
                maxTipTravelMm=round(float(np.linalg.norm(constrained[:,-1],axis=1).max()),3))
