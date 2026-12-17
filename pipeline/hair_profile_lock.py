"""Recover a hanging front lock partially hidden behind the head in profile."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from hair_reconstruction import portrait
from hair_ridges import matte
from hair_tails import connect
from raster import sample


def support(target,guides,skin,span):
    """Keep the one-sided trace within reach of its actual temple.

    The leading edge in a side camera can be at the depth of the nose,
    far from any hair at the x coordinate seen by the frontal camera.
    Find the front of a tube around the surrounding locks and skull.
    Only limit sustained air gaps. Keep the trace on its frontal rays.
    """
    from scipy.spatial import cKDTree
    points=np.vstack([guides.reshape(-1,3),skin])
    radius=.244*span
    groups=cKDTree(points[:,:2]).query_ball_point(target[:,:2],radius)
    excess=np.zeros(len(target))
    for i,group in enumerate(groups):
        if not group:continue
        nearby=points[group]
        d=np.linalg.norm(nearby[:,:2]-target[i,:2],axis=1)
        edge=nearby[:,2]+np.sqrt(np.maximum(radius**2-d**2,0.))
        excess[i]=max(0.,target[i,2]-edge.max())
    # Avoid straightening individual bends or snapping an isolated tip.
    distance=gaussian_filter1d(excess,5.,mode='nearest')
    shift=np.minimum(excess,distance)*ramp(.01,.12,distance/span)
    shift=gaussian_filter1d(shift,3.8,mode='nearest')
    shift*=ramp(0.,.12,np.linspace(0.,1.,len(target)))
    result=target.copy()
    result[:,2]-=shift
    result[:,:2]*=((1550.-result[:,2])/(1550.-target[:,2]))[:,None]
    return result,float(shift.max())


def projected(s,view,side,mask,origin,scale):
    """Match a visible strip to the opposite cheek only with frontal support.

    In one profile the nose can occlude the middle of a lock. The camera
    looking back from the other side can see a wide mass behind that lock.
    Find a continuous vertical band of pigment separated from the skull,
    then calibrate its inner edge against the true brow of the mesh.
    """
    span=s.ipd
    y=np.linspace(1.02,-1.47,116)*span
    z=np.linspace(-.75,1.04,337)*span
    grid=np.zeros((len(y),len(z),3))
    grid[:,:,1]=y[:,None]
    grid[:,:,2]=z
    alpha=matte(view.color,float(view.scale.mean()))[0]
    profile=sample(alpha,view.xy(grid)[0])
    width=np.zeros(len(y))
    near=width.copy()
    lead=width.copy()
    cheek=np.zeros((2,len(y)))
    for i,level in enumerate(y):
        row=int(round(origin[1]-level*scale))
        if row<2 or row>=len(mask)-2:continue
        samples=(np.flatnonzero(mask[row])-origin[0])/scale
        for sign,index in [(-side,0),(side,1)]:
            hair=sign*samples[sign*samples>.3*span]
            if len(hair)>.23*scale*span:cheek[index,i]=np.percentile(hair,2)
        stroke=profile[i]>.18
        # The section must be separate, with clean sky behind it.
        if (stroke&(z<-.17*span)).mean()>.16:continue
        visible=z[stroke&(z>-.15*span)]
        if len(visible)<2:continue
        near[i],lead[i]=np.percentile(visible,[6,94])
        width[i]=np.maximum(profile[i]-.05,0.)[z>-.15*span].sum()*(z[1]-z[0])
    # Require the front obstruction to be one-sided and to agree with
    # the profile's visible temple. Abstain on symmetric cuts and bangs.
    both=(cheek.min(axis=0)>0)&(abs(y)<.53*span)&(width>0)
    if both.sum()<15:return
    inner,outer=np.median(cheek[:,both],axis=1)
    if outer-inner<.13*span or inner>.94*span or outer<.91*span:return
    valid=(width>.003*span)&(width<.39*span)&(cheek[0]>.41*span)&(cheek[0]<1.13*span)
    runs=np.flatnonzero(valid)
    runs=np.split(runs,np.flatnonzero(np.diff(runs)>8)+1)
    band=max(runs,key=len)
    if len(band)<44 or y[band[0]]<.35*span or y[band[-1]]>-.39*span:return
    anchor=band[(y[band]>.0)&(y[band]<.58*span)&(width[band]>.08*span)]
    if len(anchor)<10:return
    edge=np.array([s.v[abs(s.v[:,1]-level)<.04*span,2].max(initial=-np.inf) for level in y[anchor]])
    bias=edge-near[anchor]
    bias=bias[np.isfinite(bias)]
    if len(bias)<10 or np.std(bias)>.12*span or abs(np.median(bias))>.42*span:return
    shift=np.median(bias)
    rows=np.arange(max(0,band[0]-23),band[-1]+1)
    smooth=lambda a,w:gaussian_filter1d(np.interp(rows,band,a[band]),w,mode='nearest')
    radius=smooth(cheek[0],3.7)
    # A thin trace left in front of a nose is the outermost hair. Its
    # contour across the missing interval is a poor bundle centreline.
    # Bridge the hidden section between independent, well-supported arcs.
    bulk=band[width[band]>.065*span]
    c=.68*lead+.32*near
    mid=np.interp(rows,bulk,c[bulk])
    amount=ramp(.015*span,.087*span,smooth(width,1.3))
    depth=gaussian_filter1d(mid+(np.interp(rows,band,c[band])-mid)*amount,2.4)
    depth+=shift*(.52+.44*ramp(-.36,.27,y[rows]/span))
    back=ramp(-10,22,band[0]-rows)
    depth-=back*.30*span
    radius-=back*.14*span
    # The outer edge in profile may be a single fibre. Limit the dense
    # bundle to the integral of the measured opacity.
    section=smooth(width,2.6)
    return np.c_[-side*(radius+.057*span),y[rows],depth],section,shift


def attach(s,p,reserved,observed,fine,views,stats):
    from portrait_capture import photographic
    if not photographic(s.source) or not views:return
    _,mask,origin,scale,source=portrait(s,s.source)
    if source not in ('mask','cropped mask'):return
    rng=np.random.default_rng(s.cfg['seed']+517)
    for side,view in [(1,views[1]),(-1,views[3])]:
        solution=projected(s,view,side,mask,origin,scale)
        if solution is None:continue
        target,width,bias=solution
        span=s.ipd
        from scipy.spatial import cKDTree
        target,draw=support(target,p[~fine&~reserved],s.v,span)
        samples=cKDTree(p.reshape(-1,3)).query_ball_point(target,.082*span,return_length=True)
        if np.mean(samples>8)>.55:continue
        # Prefer descending sections already tangent to the new trajectory.
        active=(~reserved[:,None])&(p[:,:,0]*side<0)&(p[:,:,2]>-.27*span)&(np.arange(p.shape[1])>=2)
        active&=p[:,:,1]>target[0,1]-.11*span
        i,j=np.where(active)
        if len(i)<16:continue
        points=p[i,j]
        gap=np.linalg.norm(points-target[0],axis=1)
        tangent=unit(points-p[i,j-2])
        score=gap+span*.126*(1.-tangent@unit(target[6]-target[0]))
        order=np.argsort(score,kind='stable')
        budget=min(round(len(p)*.004),max(3,round(np.percentile(width,70)/(.018*span))))
        phase=np.linspace(0,1,len(target))
        rows=[]
        for k in order:
            guide,at=i[k],j[k]
            if reserved[guide]:continue
            if len(rows)>=budget or score[k]>.57*span:break
            if gap[k]>.49*span:continue
            line=target.copy()
            fraction=(len(rows)*.61803398875)%1.
            line[:,0]+=-side*width*(.63*fraction-.21)
            line[:,2]+=width*(rng.uniform(-.42,.39))+.054*span*np.sin(phase*11.+rng.uniform(0,6.3))
            if len(rows):
                line=line[:round(len(target)*rng.uniform(.62,1.))]
            # Preserve the measured bend as the section comes into view.
            raw=connect(p[guide],at,line)
            if np.mean(np.linalg.norm(s.clear(raw,.6)-raw,axis=1)>1.5)>.12:continue
            p[guide]=raw
            reserved[guide]=fine[guide]=True
            observed[guide]=int(np.clip(np.rint(np.percentile(width,73)/s.cfg['diameterUm']*420/budget),3,8))
            rows.append(int(guide))
        if rows:
            stats.setdefault('profileLocks',[]).append(dict(view=int(view.i),guides=rows,
                samples=int(len(target)),shiftMm=round(float(bias),3),supportMm=round(draw,3),
                strands=int(observed[rows].sum())))
