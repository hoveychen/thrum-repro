"""Fit the shape of the chin without changing the registered facial height.

The absolute vertical offset between profile and portrait can be larger
than the motion of the chin. Trace depth at heights *above the measured
menton* and compare profile motion relative to rest. A small basis moves
the entire pad on the master cage, never the oral seam or the teeth.
"""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.ndimage import gaussian_filter1d
from base import ramp,subset,catmull,triangles
from conform import islands,neighbor
from lip_rings import BOOTH


def sagittal(v,edges,levels):
    """Extremal depth at each continuous Y, and the supporting edge."""
    i,j=edges.T
    z,y=v[:,2],v[:,1]
    denom=y[j]-y[i]
    t=(levels[:,None]-y[i])/np.where(abs(denom)<1.e-7,1.,denom)
    surface=z[i]+t*(z[j]-z[i])
    pick=np.argmax(np.where((t>=0)&(t<=1)&(abs(denom)>1.e-7),surface,-np.inf),axis=1)
    w=t[np.arange(len(t)),pick]
    return surface[np.arange(len(t)),pick],i[pick],j[pick],w


class Pad:
    def __init__(self,fit):
        from character_fit import value
        self.fit=fit
        self.width=.5*value(fit,'jaw.width')
        f,ft,tag=islands()
        ids,_,q,_=subset(f,ft,tag==0)
        S,faces=catmull(len(ids),q)
        self.ids=ids
        self.rest=(fit.v[ids]-fit.v[474])*100.
        self.S=S
        self.leftout=np.isin(ids,f[tag!=0])|np.isin(ids,np.asarray(BOOTH)[:,:9])
        self.W=neighbor(len(ids),q)
        P=S@self.rest
        x,y,z=P.T
        self.region=(abs(x)<.46*self.width)&(z>-34.)&(y<-12.)
        self.bottom=y[self.region].min()
        t=triangles(faces)
        t=t[(abs(x[t])<.54*self.width).all(1)&(z[t]>-44.).all(1)&(y[t]<-6.).all(1)]
        self.edges=np.unique(np.sort(np.stack([t.ravel(),np.roll(t,1,1).ravel()],1),axis=1),axis=0)
        self.q=q
        self.profiles=fit.identity.get('profiles',{})
        home=self.profiles.get('neutral',{}).get('chin',{})
        h=np.clip(home.get('padHeightMm',24.),12.,34.)
        levels=self.bottom+h*np.linspace(.20,.76,32)
        self.peak=np.quantile(sagittal(P,self.edges,levels)[0],.90)

    def form(self,posed,key):
        study=self.profiles.get(key,{})
        info=study.get('chin',{})
        curve=np.asarray(info.get('arcZmm',[]))
        offset=np.zeros_like(posed)
        if len(curve)<22:return offset,{}
        base=posed[self.ids]
        surface=self.S@base
        y0=surface[self.region,1].min()
        h=info['padHeightMm']
        Y=.75+np.arange(len(curve))*.5
        observed=gaussian_filter1d(curve,1.35)
        peak=self.peak+study.get('projectionDeltaMm',[0.,0.,0.])[2]
        x,y,z=base.T
        height=y-y0
        # The pad rolls into the throat. Keep its transition moving
        # smoothly by diffusing the support beyond the extreme point.
        width=self.width
        gate=ramp(.74*width,.25*width,abs(x))*ramp(peak-39.,peak-12.,z)
        gate*=ramp(h+4.,.54*h,height)*ramp(-6.,1.,height)
        gate*=ramp(-.26,-.53,self.rest[:,1]/abs(self.bottom))
        gate[self.leftout]=0.
        shape=np.exp(-((height[:,None]-np.array([.01,.31,.59,.83])*h)/(.34*h))**2)
        basis=shape/np.maximum(.1,shape.sum(1,keepdims=True))*gate[:,None]
        for _ in range(2):
            basis=.72*basis+.28*(self.W@basis)
            basis[self.leftout]=0.
        limit=self.S@basis
        actual,i,j,w=sagittal(surface,self.edges,y0+Y)
        residual=peak+observed-actual
        valid=(w>=0.)&(w<=1.)&(abs(residual)<9.)
        weights=ramp(.25,2.,Y)*ramp(.95,.63,Y/h)*valid
        if weights.sum()<7 or np.median(abs(residual[valid]))>6.5:return offset,{}
        A=(1.-w[:,None])*limit[i]+w[:,None]*limit[j]
        bound=2.15 if key=='neutral' else 4.65
        prior=np.vstack([np.eye(4)*.53,np.diff(np.eye(4),axis=0)*.79])
        result=lsq_linear(np.vstack([weights[:,None]*A,prior]),
                    np.r_[weights*residual,np.zeros(len(prior))],bounds=(-bound,bound),method='bvls')
        dz=basis@result.x
        # Backtrack if the update compresses a short material edge.
        a,b=self.q.ravel(),np.roll(self.q,1,1).ravel()
        mask=(abs(dz[a]-dz[b])>.0001)
        a,b=a[mask],b[mask]
        original=base[a]-base[b]
        factor=1.
        while len(a) and factor>.12:
            delta=original.copy()
            delta[:,2]+=factor*(dz[a]-dz[b])
            scale=np.linalg.norm(delta,axis=1)/np.maximum(.001,np.linalg.norm(original,axis=1))
            same=np.sum(delta*original,axis=1)/np.maximum(1.e-6,np.sum(original**2,axis=1))
            if scale.min()>.64 and scale.max()<1.45 and same.min()>.54:break
            factor*=.79
        if factor<=.12:factor=0.
        def score(v):return float(np.average(abs(v),weights=weights))
        support={}
        lift=np.zeros(len(dz))
        if 'supportDeltaMm' in info:
            # Several poses barely open. Do not trade convincing small
            # travel for the exact curvature of another synthetic study.
            # Use a second measurement against the neutral profile here.
            from mandible import AXIS
            region=self.region
            def span(p):return (p[region,1:]@AXIS.T).max(0)
            target=span(self.S@self.rest)+info['supportDeltaMm']
            def error(p):return float(np.mean(abs(span(p)-target)))
            old=error(surface)
            headroom=1.35*ramp(.1,2.1,old)
            changes=np.zeros_like(surface)
            changes[:,2]=self.S@dz
            shift=self.S@basis.sum(1)
            best=score(residual)*.51+old
            chosen=0.,0.,old
            for scale in np.linspace(0.,factor,13):
                next_surface=surface+scale*changes
                # A higher pad reduces the projected span at every angle.
                jj=np.argmax(next_surface[region,1:]@AXIS.T,axis=0)
                offset_y=AXIS[:,0]*shift[region][jj]
                amount=np.clip((target-span(next_surface))@offset_y/(.74+offset_y@offset_y),-headroom,headroom)
                next_surface[:,1]+=amount*shift
                err=error(next_surface)
                if err>old+.065:continue
                cost=score(residual-A@result.x*scale)*.51+err+.12*amount**2
                if cost<best:
                    best=cost
                    chosen=scale,amount,err
            factor,amount,new=chosen
            lift=basis.sum(1)*amount
            support=dict(motionBeforeMm=old,motionAfterMm=new,liftMm=amount)
        updated=residual-A@result.x*factor
        accept=score(updated)+.08<score(residual) or abs(lift).max()>.22
        if accept:
            offset[self.ids,2]=dz*factor
            offset[self.ids,1]=lift
        return offset,dict(accepted=bool(accept),beforeMm=score(residual),afterMm=score(updated),
             maxMm=float(np.max(abs(dz))*factor),factor=float(factor),support=float(weights.mean()),**support)


def neutral(fit):
    if 'arcZmm' not in fit.identity.get('profiles',{}).get('neutral',{}).get('chin',{}):return {}
    pad=Pad(fit)
    delta,data=pad.form((fit.v-fit.v[474])*100.,'neutral')
    fit.v+=delta*.01
    return data


def condition(fit,shapes):
    """Apply in pose space, leaving the full manual control range available."""
    from articulation import pose_weights,sample_mesh
    if 'arcZmm' not in fit.identity.get('profiles',{}).get('neutral',{}).get('chin',{}):return {}
    pad=Pad(fit)
    report={}
    for k,w in pose_weights().items():
        key='__'+k
        if key not in shapes or w.get(key,0.)<.98 or k not in pad.profiles:continue
        pos=(sample_mesh(fit,w,shapes)-fit.v[474])*100.
        delta,info=pad.form(pos,k)
        if not info:continue
        report[k]=info
        shapes[key]+=delta*.01/w[key]
    return report
