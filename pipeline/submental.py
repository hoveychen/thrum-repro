"""Fit the underside of the jaw and the transition to the throat.

Use the visible profile relative to the chin itself. Absolute vertical
agreement between the generated profile and portrait isn't assumed.
Distances use the scale of the registered portrait in model millimetres.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear
from base import ramp,subset,catmull,triangles
from conform import islands,neighbor
from lip_rings import BOOTH


def trace(floor,px,peak,tip,half_width,height):
    """Trace the skin under the chin to the start of the neck.

    Exclude a cropped background, the lower lip and the far shoulder.
    Require a continuous turn downward before trusting the side study.
    """
    if px<=1. or tip<peak:return
    dist=np.arange(0.,min((len(floor)-peak-2.)/px,1.9*half_width),.5)
    begin=(tip-peak)/px
    if len(dist)<48 or begin>half_width*.57:return
    profile=np.interp(peak+dist*px,np.arange(len(floor)),floor)
    y=gaussian_filter1d(profile,.85/.5)/px
    choice=(dist>=begin-.6)&(dist<begin+min(.19*half_width,9.))
    if not choice.any():return
    # Positive rise means tissue curves upward behind the chin.
    origin=y[choice].max()
    rise=origin-y
    slope=gaussian_filter1d(y,1.3/.5,order=1)/.5
    neck=(dist>begin+.24*half_width)&(slope>.80)&(profile<height-2.)
    turns=np.flatnonzero(neck)
    if not len(turns):return
    end=turns[0]
    clipped=np.flatnonzero((profile>height-2.)&(dist>begin))
    if len(clipped) and clipped[0]<=end:return
    if (dist[end]>1.39*half_width or dist[end]-begin<11. or
        np.max(abs(rise[choice.argmax():end]))>.34*half_width):return
    # Sample the wall of the throat by height to avoid a nearly vertical
    # target in the depth parametrization.
    target={}
    clean=profile<height-3.
    for depth in (5.,9.,13.,17.,21.):
        cells=np.flatnonzero((rise<=-depth)&clean&(dist>=dist[end]-5.))
        if not len(cells):continue
        j=cells[0]
        if j<1 or rise[j-1]<=-depth or slope[j]<.5:continue
        target[str(int(depth))]=np.interp(-depth,rise[j-1:j+1][::-1],dist[j-1:j+1][::-1])
    return dict(bendMm=dist[end],originMm=begin,heightsMm=np.round(rise[:end+1],4),wallMm=target)


class Underside:
    """A small smooth displacement field across the jaw and neck seam."""

    def __init__(self,fit):
        from character_fit import value
        from scipy import sparse
        self.fit=fit
        self.width=.5*value(fit,'jaw.width')
        f,ft,tag=islands()
        c=fit.v[f].mean(axis=1)
        neck=(tag==2)&(c[:,1]>fit.eye_y-1.94)&(abs(c[:,0])<1.10)
        keep=(tag==0)|neck
        self.ids,_,Q,_=subset(f,ft,keep)
        self.Q=Q
        self.face=np.isin(self.ids,f[tag==0])
        self.oral=np.isin(self.ids,np.r_[np.asarray(BOOTH)[:,:9].ravel(),f[tag==1].ravel()])
        self.adjacency=neighbor(len(self.ids),Q)
        self.rest=(fit.v[self.ids]-fit.v[474])*100.
        self.profiles=fit.identity.get('profiles',{})
        # Independent subdivision charts share their limit on the border.
        pieces=[];indices=[];start=0
        for group in (tag==0,neck):
            idx,_,q,_=subset(f,ft,group)
            F,patches=catmull(len(idx),q)
            scatter=sparse.csr_matrix((np.ones(len(idx)),(np.arange(len(idx)),np.searchsorted(self.ids,idx))),
                                      shape=(len(idx),len(self.ids)))
            pieces.append(F@scatter)
            indices.append(triangles(patches)+start)
            if group is neck:
                self.neck=np.searchsorted(self.ids,idx)
                self.seam=self.face[self.neck]
                from throat_motion import attachment
                self.transfer=attachment(self.rest[self.neck],np.flatnonzero(self.seam))
            start+=len(pieces[-1].indptr)-1
        self.S=sparse.vstack(pieces,format='csr')
        t=np.vstack(indices)
        self.all_triangles=t
        x,y,z=(self.S@self.rest).T
        use=(abs(x)<.87*self.width)&(y<-9.)&(z>-105.)
        self.edges=np.unique(np.sort(np.stack([t[use[t].all(1)].ravel(),
                            np.roll(t[use[t].all(1)],1,axis=1).ravel()],1),axis=1),axis=0)

    def follow(self,delta):
        """Extend seam displacement as in anatomy.join_skin."""
        move=delta.copy()
        move[self.neck]=self.transfer@move[self.neck[self.seam]]
        return move

    def solve(self,posed,key,*,final=False):
        from chin_pad import sagittal
        observation=self.profiles.get(key,{}).get('chin',{})
        target=observation.get('underside')
        empty=np.zeros_like(posed)
        if not target or not len(self.edges):return empty,{}
        base=posed[self.ids]
        motion=key!='neutral'
        if motion:base=self.rest+self.follow(base-self.rest)
        skin=self.S@base
        xx,yy,zz=skin.T
        width=self.width
        h=observation['padHeightMm']
        begin=target['originMm']
        end=target['bendMm']
        if end-begin<12.:return empty,{}
        near=(abs(xx)<width*.35)&(zz>-35.)
        if not near.any():return empty,{}
        bottom=yy[near].min()
        levels=bottom+np.linspace(.23*h,.72*h,23)
        front=float(np.quantile(sagittal(skin,self.edges,levels)[0],.90))
        dist=np.arange(begin+4.,end-.4,.9)
        rise=np.interp(dist, np.arange(len(target['heightsMm']))*.5,target['heightsMm'])
        floor=bottom+rise
        wall=sorted((float(a),b) for a,b in target['wallMm'].items())
        x,y,z=base.T
        a=front-z
        b=y-bottom
        gate=ramp(.83*width,.22*width,abs(x))*ramp(begin+1.,begin+13.,a)
        gate*=ramp(end+40.,end+10.,a)*ramp(22.,7.,b)*ramp(-41.,-17.,b)
        gate[self.oral]=0.
        # The first modes put a soft transition behind the chin, the
        # last two can change neck depth without extending the chin.
        centres=np.array([begin+9.,.57*end,.81*end,end,end+8.,end+18.])
        spread=np.maximum(8.,width*.22)
        weights=np.exp(-((a[:,None]-centres)/spread)**2)
        basis=gate[:,None]*weights/np.maximum(.05,weights.sum(1,keepdims=True))
        for _ in range(2):
            basis=.74*basis+.26*(self.adjacency@basis)
            basis[self.oral]=0.
        if motion:basis=self.follow(basis)
        B=self.S@basis
        count=basis.shape[1]
        def observe(v):
            # At a given depth the silhouette is the lowest surface.
            height,i,j,w=sagittal(v[:,[0,2,1]]*[1.,1.,-1.],self.edges,front-dist)
            T=(1-w[:,None])*B[i]+w[:,None]*B[j]
            dz=v[j,2]-v[i,2]
            slope=np.clip((v[j,1]-v[i,1])/np.where(abs(dz)>.01,dz,1.),-2.,2.)
            A=np.hstack([T,-slope[:,None]*T])
            residual=floor+height
            valid=(w>=0.)&(w<=1.)&(abs(residual)<14.)
            finish=ramp(end+2.7,end-2.3,dist) if final else ramp(end+.5,end-5.,dist)
            wt=ramp(begin+3.,begin+10.,dist)*finish*valid
            if len(wall)>=2 and (not motion or final):
                ht,depth=np.array(wall).T
                actual,i,j,w=sagittal(v,self.edges,bottom-ht)
                T=(1-w[:,None])*B[i]+w[:,None]*B[j]
                dy=v[j,1]-v[i,1]
                slope=np.clip((v[j,2]-v[i,2])/np.where(abs(dy)>.01,dy,1.),-1.,1.)
                A=np.vstack([A,np.hstack([-slope[:,None]*T,T])])
                err=front-depth-actual
                residual=np.r_[residual,err]
                confidence=.33 if final else 1.08
                wt=np.r_[wt,confidence*(w>=0.)*(w<=1.)*ramp(21.,10.,abs(err))]
            return A,residual,wt
        A,e,W=observe(skin)
        if W.sum()<7 or np.average(abs(e),weights=W)>9.:return empty,{}
        # Freeze the support after the first iteration. It is not
        # improvement if moving a point only moves it out of the samples.
        support=W.copy()
        def score(v):
            _,err,w=observe(v)
            return np.average(abs(err),weights=support)
        prev=score(skin)
        if prev<.38:return empty,dict(beforeMm=prev,accepted=False)
        best=prev
        chosen=np.zeros_like(base)
        t=np.zeros(count*2)
        prior=np.vstack([np.eye(count)*.44,np.diff(np.eye(count),axis=0)*.68,
                         np.diff(np.eye(count),n=2,axis=0)*.69])
        from scipy.linalg import block_diag
        penalty=block_diag(prior,prior*1.03)
        limit=np.r_[np.full(count,4.35 if motion else 4.65),np.full(count,2.4 if motion else 6.7)]
        i,j=self.Q.ravel(),np.roll(self.Q,1,1).ravel()
        active=abs(basis[i]-basis[j]).max(1)>.0001
        i,j=i[active],j[active]
        length=base[i]-base[j]
        for _ in range(3):
            new=lsq_linear(np.vstack([W[:,None]*A,penalty]),
                          np.r_[W*(e+A@t),np.zeros(len(penalty))],
                          bounds=(-limit,limit),method='bvls').x
            found=False
            for scale in (1.,.75,.5,.3,.15,.075):
                trial=t+(new-t)*scale
                dv=np.zeros_like(base)
                dv[:,1:]=basis@trial.reshape(2,-1).T
                delta=length+dv[i]-dv[j]
                sq=np.maximum(.0001,(length*length).sum(1))
                if len(delta) and (np.min((delta*length).sum(1)/sq)<.60 or np.max((delta*delta).sum(1)/sq)>1.65**2):continue
                surf=skin+self.S@dv
                err=score(surf)
                if err>=best-.012:continue
                A,e,W=observe(surf)
                t=trial
                chosen=dv
                best=err
                found=True
                break
            if not found:break
        accepted=best+.14<prev
        if accepted:empty[self.ids]=chosen
        return empty,dict(accepted=bool(accepted),beforeMm=prev,afterMm=best,
                          maxMm=np.linalg.norm(chosen,axis=1).max(),bendMm=end)


def resample_path(points,count=45):
    """Parameterize a chin-to-throat path by distance along the skin."""
    distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    sample=np.linspace(0.,distance[-1],count)
    return np.stack([np.interp(sample,distance,line) for line in points.T],1)


def seat_throat(fit):
    """Place the base of the neck before fitting local curvature.

    A lean template and a subject with loose submental tissue can disagree
    by more than the range of the local basis. Match the complete profile
    by arc length. The bottom of the chin anchors the first sample and the
    visible, descending wall anchors the last. Exclude the shoulder, which
    can project in front of the throat despite being well below the chin.
    """
    from scipy import sparse
    from scipy.spatial.distance import cdist
    from chin_pad import sagittal
    from deformation_quality import relax
    u=Underside(fit)
    data=u.profiles['neutral']['chin']
    target=data['underside']
    wall=sorted((float(a),b) for a,b in target.get('wallMm',{}).items())
    if len(wall)<3 or not len(u.edges):return {}
    h,observed=np.array(wall).T
    skin=u.S@u.rest
    x,y,z=skin.T
    anterior=(abs(x)<u.width*.35)&(z>-35.)
    if not anterior.any():return {}
    bottom=y[anterior].min()
    levels=bottom+np.linspace(.23*data['padHeightMm'],.72*data['padHeightMm'],23)
    front=float(np.quantile(sagittal(skin,u.edges,levels)[0],.90))
    depth,_,_,w=sagittal(skin,u.edges,bottom-h)
    current=front-depth
    begin=target['originMm']
    end=target['bendMm']
    if (np.any((w<0.)|(w>1.)) or min(end,current[0])-begin<12.
            or np.any(np.diff(current)<-2.) or np.max(abs(current-observed))>.56*u.width):return {}
    edges=u.edges[(y[u.edges].min(axis=1)>bottom-h[-1]-8.)&
                  (abs(x[u.edges]).max(axis=1)<u.width*.47)]
    if not len(edges):return {}
    dist=np.linspace(begin,current[0],92)
    low,_,_,w=sagittal(skin[:,[0,2,1]]*[1.,1.,-1.],edges,front-dist)
    floor=-bottom-low
    if np.any((w<0.)|(w>1.)) or np.min(floor)<-h[0]-2. or np.max(floor)>.36*u.width:return {}
    goal=np.linspace(begin,end,92)
    height=np.interp(goal,np.arange(len(target['heightsMm']))*.5,target['heightsMm'])
    model=resample_path(np.vstack([np.c_[dist,floor],np.c_[current,-h]]))
    measured=resample_path(np.vstack([np.c_[goal,height],np.c_[observed,-h]]))
    error=np.linalg.norm(model-measured,axis=1)
    report=dict(accepted=False,wallGapMm=float(np.median(current-observed)),
                meanArcGapMm=float(np.mean(error)))
    if np.mean(error)<.55 or error.max()>.58*u.width:return report
    # Carry the displacement into the lateral neck. The lips, rear of the
    # skull and lower collar are fixed. Keep the two sides of the seam on
    # a single displacement field before their separate subdivision stencils.
    x,y,z=u.rest.T
    dis=cdist(np.c_[front-z,y-bottom],model)
    coeff=np.exp(-(dis/7.)**2)
    movement=(coeff@(measured-model))/np.maximum(.00001,coeff.sum(1,keepdims=True))
    gate=ramp(.97*u.width,.23*u.width,abs(x))*ramp(40.,12.,dis.min(1))
    gate*=ramp(begin+1,begin+19,front-z)*ramp(38.,11.,y-bottom)*ramp(-70.,-28.,y-bottom)
    gate[u.oral]=0.
    delta=np.c_[x*0,.97*gate[:,None]*movement[:,::-1]*[1.,-1.]]
    for _ in range(2):
        delta=.65*delta+.35*(u.adjacency@delta)
        delta[u.oral]=0.
    F=sparse.vstack([sparse.eye(len(x)),u.S],format='csr')
    t=np.vstack([triangles(u.Q),u.all_triangles+len(x)])
    active=(np.linalg.norm(delta,axis=1)>.0001)&~u.oral
    if not np.any(active):return report
    for fraction in (1.,.8,.6,.4):
        correction,quality=relax(u.rest,delta*fraction,active,u.adjacency,F,t,strict=True)
        if np.any(np.asarray(quality['after'])<[.39,.51]):continue
        proposed=delta*fraction+correction
        neck=skin+u.S@proposed
        depth,_,_,w=sagittal(neck,u.edges,bottom-h)
        gap=float(np.mean(abs(front-depth-observed)))
        if np.any((w<0.)|(w>1.)) or gap>np.mean(abs(current-observed))+.3:continue
        fit.v[u.ids]+=proposed*.01
        report.update(accepted=True,scale=fraction,quality=quality,
                      maxMm=float(np.linalg.norm(proposed,axis=1).max()),wallMAEMm=gap)
        break
    return report



def neutral(fit):
    if not fit.identity['profiles'].get('neutral',{}).get('chin',{}).get('underside'):return {}
    base=seat_throat(fit)
    delta,data=Underside(fit).solve((fit.v-fit.v[474])*100.,'neutral')
    fit.v+=delta*.01
    data['throatBase']=base
    return data


def condition(fit,shapes):
    from articulation import pose_weights,sample_mesh
    if not fit.identity['profiles'].get('neutral',{}).get('chin',{}).get('underside'):return {}
    model=Underside(fit)
    stats={}
    for key,w in pose_weights().items():
        driver='__'+key
        if driver not in shapes or w.get(driver,0.)<.98 or key not in model.profiles:continue
        pos=(sample_mesh(fit,w,shapes)-fit.v[474])*100.
        delta,info=model.solve(pos,key)
        if info:
            shapes[driver]+=delta*.01/w[driver]
            stats[key]=info
    from chin_motion import correct
    stats['attachment']=correct(model,shapes)
    # A deep opening rotates the chin away from its original support
    # edge. Recompute the silhouette and throat bend on the coupled pose.
    # Preserve the measured opening and the hinge of the lower arch.
    for key,w in pose_weights().items():
        driver='__'+key
        if key not in model.profiles or w.get('jawOpen',0.)<.36:continue
        if driver not in shapes or w.get(driver,0.)<.98:continue
        pos=(sample_mesh(fit,w,shapes)-fit.v[474])*100.
        delta,info=model.solve(pos,key,final=True)
        if info:
            shapes[driver]+=delta*.01/w[driver]
            stats.setdefault('final',{})[key]=info
    return stats
