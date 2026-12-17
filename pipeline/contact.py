"""Close the buccal surface over the fitted rigid arches on the shared cage.
The projection is in head space, in mm. It never stretches a tooth or the
jaw to clear a collision, and it runs once when authoring the morphs.
"""
import numpy as np
from scipy.ndimage import maximum_filter
from base import triangles,ramp
from raster import raster,sample
from dentition import dentition
from conform import islands,neighbor

class Collar:
    def __init__(self,fit):
        self.home=fit.dental_origin.copy()
        self.teeth=dentition(fit,{'Head':None},None,0)
        f,ft,tag=islands()
        ids=np.unique(f[tag==0])
        x,y,z=((fit.v[ids]-self.home)*100).T
        self.ids=ids[(abs(x)<34)&(abs(y)<35)&(z>-35)]
        self.W=neighbor(len(fit.v),f)[self.ids][:,self.ids]
        self.origin=([0,fit.eye_y,fit.eye_z]-self.home)*100
        self.cached={}
        # A soft, monotone projection for the oral wall. Keep folds in
        # front of the adjacent gum even between open and closed samples.
        self.repose=(fit.v[self.ids]-self.home)*100
        self.influence=ramp(34,26,abs(self.repose[:,0]))*ramp(-33,-23,self.repose[:,2])
        self.influence*=ramp(33.,24.,abs(self.repose[:,1]))
        self.influence[self.ids==474]=0.
        self.faces=[triangles(q.f) if q.f.shape[1]==4 else q.f for q in self.teeth]

    def render(self,w):
        keys=tuple((k,round(v,5)) for k,v in w.items() if k in self.teeth[0].shapes and v)
        if keys in self.cached:return self.cached[keys]
        layers=[]
        for m,t in zip(self.teeth,self.faces):
            v=m.v+sum(m.shapes[k]*a for k,a in keys)
            p=(v-self.home)*[700,-700,100]+[260,210,0]
            hit,b,z=raster(p,t,520,490)
            layers.append(z)
        surface=np.maximum(*layers)
        surface=maximum_filter(surface,17)
        self.cached[keys]=surface
        return surface

    def solve(self,pose,weights):
        p=pose[self.ids]+self.origin
        x,y,z=p.T
        surface=self.render(weights)
        xy=p[:,:2]*[7,-7]+[260,210]
        target=sample(surface,xy)
        force=target+1.12-z
        # Keep a nonzero thickness where several loops share a normal.
        lift=.5*(force+np.hypot(force,.81))
        lift=np.maximum(0.,lift-.086*np.maximum(0.,force))
        lift=np.minimum(lift,7.)*self.influence
        lift*=ramp(9.2,6.,force)
        smooth=lift.copy()
        for _ in range(7):
            smooth=np.maximum(lift,.75*(self.W@smooth))
        result=pose.copy()
        result[self.ids,2]+=smooth*self.influence
        return result

    def rest(self,fit,shapes):
        origin=[0,fit.eye_y,fit.eye_z]
        p=(fit.v-origin)*100
        v=self.solve(p,{})
        diff=v-p
        fit.v+=diff*.01
        # Contact in isolated controls is also a constraint when blending
        # a non-registered expression between the captured poses.
        for key,d in shapes.items():
            if not key.startswith(('jaw','mouth','tongue','nose')):continue
            posed=v+d*100
            accepted=self.solve(posed,{key:1.})
            d+=(accepted-posed)*.01


    def reserve(self,fit,shapes):
        from articulation import pose_weights,normalised,sample_mesh
        bank=pose_weights()
        a,b=bank['closedSmile'],bank['gentle']
        reserve=np.zeros_like(fit.v)
        for t in np.linspace(.125,.875,7):
            w={k:(1-t)*a.get(k,0)+t*b.get(k,0) for k in sorted(a.keys()|b.keys())}
            w['__jawArc']=4*w['jawOpen']*(1-w['jawOpen'])
            p=normalised(fit,sample_mesh(fit,w,shapes))
            inc=self.solve(p,w)-p
            reserve=np.maximum(reserve,inc/(4*t*(1-t)))
        x,y,z=self.repose.T
        gate=ramp(-10.,-4.,y)*ramp(5.,1.,y)*ramp(-24.,-12.,z)*ramp(22.,14.,abs(x))
        amount=np.clip(reserve[self.ids,2]*1.17-.085,0.,2.85)*gate
        for _ in range(5):amount=np.maximum(amount,.89*(self.W@amount))
        reserve[self.ids,2]=amount
        return reserve*.01

