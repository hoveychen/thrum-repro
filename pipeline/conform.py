"""Conform the same HM08 edge loops to a landmarked sculpt. No target topology is retained."""
from register import *
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import gaussian_filter1d
from dataclasses import dataclass

# One seam on the inside rim. The other side is reflected by topology.
LID=np.array([6785,6784,6790,6793,6796,6799,6802,6805,6808,6811,11693,6814,6817,6820,6825,6828,6831,6834,11695,6837,6856,6853,6850,6847,6886,6844,6841,6838])
UPPER=[474,7229,7228,7227,7226,11964,7225,7179,7178,7193,10400,7191,7192]
LOWER=[493,7242,7236,7230,7197,7204,10375,7192]
# Posterior ear strips, running from the upper attachment to the lobe.
# These IDs belong to the canonical HM08 cage, never to the fitted target.
EAR_ROOT=[7579,11983,7581,7580,12007,12162,12008,12009,12006]
EAR_BACK=[12348,12363,12344,12346,12354,12367,12361,12359,12350]
EAR_RIM=[12327,12337,12320,12323,12341,12343,12334,12331,12330]
EAR_EDGE=[12016,12022,12018,12017,12029,12164,12030,12031,12028]

def fold_ear(v,age):
    # Turn the thin free margin back on itself. Pulling the root laterally
    # with the rim leaves a cylinder between the scalp and the pinna.
    for row,dx,dz in [
        (EAR_ROOT,[0,-3,-5,-5,-6,-5,-4,-1,0],[4,12,24,30,31,26,19,12,3]),
        (EAR_BACK,[-1,-1,-1,-2,-3,-4,-7,-13,-13],[-4,-13,-20,-22,-25,-29,-31,-23,-10]),
        (EAR_RIM,[-1,-1,0,-1,-3,-7,-8,-8,-4],[-3,-7,-12,-12,-12,-20,-20,-15,-6])
    ]:
        for ids,sign in [(row,1),(mirror()[row],-1)]:
            v[ids,0]+=sign*.001*np.array(dx)
            v[ids,2]+=.001*np.array(dz)*(.865+.175*age)

def alar_fold(v,W):
    # The frontal landmark sits on the attachment, which can collapse
    # the free rim into the cheek. Rotate the ala down around the fold.
    # Values in millimetres on HM08, then diffuse across adjacent loops.
    motion=np.zeros_like(v)
    for row,dx,dy,dz in [
        ([7056,7084,7083,7106,7142],.56,-1.34,.66),
        ([11710,11746],.66,-.42,.51),
        ([7086,7085,7107,7143,7154],.83,-.96,.29),
        ([7081,7098,11672],-.41,.11,-.23),
        ([7108,7115,7141,7144],.32,-.64,.11)
    ]:
        for ids,sign in [(row,1),(mirror()[row],-1)]:
            motion[ids]=[sign*dx,dy,dz]
    motion=.51*motion+.49*(W@motion)
    v+=.01*(.68*motion+.32*(W@motion))

def pinna(fit,W):
    """Open the auricle about the canal and soften the folded helix tips."""
    v=fit.v
    x,y,z=v.T
    h=fit.eye_y-y
    ax=abs(x)
    # Estimate the local width of the skull at the root rather than moving
    # a lateral band of the head. Lower landmarks follow the taper of the jaw.
    roots=v[EAR_ROOT]
    root=np.interp(h,fit.eye_y-roots[:,1],roots[:,0])
    out=ax-root
    reach=ramp(-.016,.057,out)
    reach*=ramp(.061,.208,z)*ramp(.593,.436,z)
    reach*=ramp(-.247,-.053,h)*ramp(.591,.367,h)
    # Rotate progressively through the pinna. Less at the canal and the
    # bottom of the lobe, more at the rolled free rim.
    tip=max(.012,fit.v[EAR_EDGE[1],0]-roots[1,0])
    angle=np.clip(.385-.91*tip,.235,.358)
    d=angle*reach*.80
    cx=np.cos(d)
    sx=np.sin(d)
    offset=.469-z
    dx=offset*sx+out*(cx-1)
    dz=out*sx+offset*(1-cx)
    lobe=ramp(.246,.428,h)*reach
    dx+=.019*lobe
    dz+=.012*lobe
    top=reach*ramp(.092,-.041,h)
    dy=.028*top+.012*lobe
    delta=np.c_[dx*np.sign(x),dy,dz]
    for _ in range(2):delta=.55*delta+.45*(W@delta)
    v+=delta
    # Round off the corners in the front silhouette without flattening
    # the cartilage folds in profile. The outer lobe turns toward the face.
    h=fit.eye_y-v[:,1]
    ext=abs(v[:,0])-root
    crown=reach*ramp(.092,-.008,h)
    bottom=reach*ramp(.265,.445,h)
    v[:,1]+=.008*bottom-.004*crown
    v[:,0]+=np.sign(x)*(bottom*(.004+.005*ramp(.061,.115,ext))
                       +.012*crown*ramp(.367,.292,z))
    for _ in range(3):
        soft=(.34*crown+.21*bottom)*ramp(.485,.35,z)
        v+=soft[:,None]*((W@v)-v)

def release_folds(v,W):
    # Guide the two tight returns behind the tragus and beneath the ala.
    # Diffuse the displacement for a fraction of a loop so that each crease
    # retains an inside and an outside surface after the landmark wrap.
    pins=[12086,12079,12316,12309,12270,12252,12077,12213,
          7082,7087,7108,7105,7115,7096,7144,7141,7114,7094]
    weight=np.zeros(len(v))
    weight[pins]=1
    weight[mirror()[pins]]=1
    for _ in range(2):weight=np.maximum(weight,.63*(W@weight))
    for _ in range(4):v+=.32*weight[:,None]*((W@v)-v)

def islands():
    _,uv,f,ft,g=obj(T/'base.obj')
    f,ft=f[g['body']],ft[g['body']]
    x=ft.ravel();y=np.roll(ft,-1,1).ravel()
    _,a=connected_components(sparse.coo_matrix((np.ones(len(x)),(x,y)),shape=(len(uv),len(uv))),directed=False)
    return f,ft,a[ft[:,0]]

@lru_cache()
def mirror():
    v=obj(T/'base.obj')[0][:13380]
    return cKDTree(v).query(v*[-1,1,1])[1]

def neighbor(n,f):
    a=f.ravel();b=np.roll(f,-1,1).ravel()
    W=sparse.csr_matrix((np.ones(len(a)),(a,b)),shape=(n,n))
    W=W+W.T
    return sparse.diags(1/np.maximum(np.asarray(W.sum(1)).reshape(-1),1))@W

def camera(p,ipd):
    return p[[468,473]].mean(0),(p[473,0]-p[468,0])/ipd

def box_contour(mask,pos):
    y,x=np.nonzero(mask)
    lo,hi=np.percentile(x,[.06,99.94])
    xs=np.arange(int(lo),int(hi)+1)
    mn=np.full(mask.shape[1],1e4)
    mx=np.zeros_like(mn)
    np.minimum.at(mn,x,y);np.maximum.at(mx,x,y)
    valid=(mn[xs]<mx[xs])
    xs=xs[valid]
    a=np.interp(pos,xs,gaussian_filter1d(mn[xs],1.7))
    b=np.interp(pos,xs,gaussian_filter1d(mx[xs],1.7))
    return lo,hi,a,b

def fit_margins(v,quads,W,corr,fixed,rims):
    """Keep the mask fit unless it folds a previously open eyelid.

    The image contour is extrapolated outside the last measured column.
    Near a canthus its whole aperture may be smaller than the two insets.
    Those columns cannot justify forcing the rim onto the depth ellipsoid.
    Reduce their influence first, then retest the actual neighbouring skin.
    """
    from swept import contacts
    def solve():
        dr=corr.copy()
        for _ in range(36):
            dr=np.where(fixed[:,None]>0,corr,.91*(W@dr))
        return dr
    dr=solve()
    report=[]
    smooth=None
    for lid,opening,inset in rims:
        # A local topological patch follows the lid through different
        # sizes, asymmetric eye positions and rotations of the fitted cage.
        near=np.zeros(len(v),bool)
        near[lid]=True
        for _ in range(7):near|=(W@near)>0
        region=near[quads].all(1)
        patch=triangles(quads[region])
        ids,rev=np.unique(patch,return_inverse=True)
        cells=rev.reshape(-1,3)
        def hits(step):
            return int(contacts([100.*(v[ids]+step[ids])],cells,[[0,0]]).sum())
        before=hits(dr)
        row=dict(proposed=before,remaining=before,scale=1.,reweighted=False)
        report.append(row)
        if not before or hits(np.zeros_like(v)):continue
        # A crossing of the control cage alone may disappear on the
        # actual Catmull–Clark surface. Keep that fit: redistributing a
        # safe rim changes the measured blink, especially at half closure.
        if smooth is None:
            from base import catmull
            smooth,children=catmull(len(v),quads)
        sub=triangles(children.reshape(-1,4,4)[region].reshape(-1,4))
        dst,rev=np.unique(sub,return_inverse=True)
        subcells=rev.reshape(-1,3)
        patch_map=smooth[dst]
        def refined(step):
            return int(contacts([100.*(patch_map@(v+step))],subcells,[[0,0]]).sum())
        row['refined']=refined(dr)
        if not row['refined'] or refined(np.zeros_like(v)):continue
        desired=corr[lid].copy()
        confidence=gaussian_filter1d(ramp(inset,2.*inset,opening),1.,mode='wrap')
        # Backtrack only the failing rim if depth alone also causes a fold.
        for scale in (1.,.5,.25,.125,0.):
            corr[lid]=desired*(scale*confidence[:,None])
            trial=solve()
            remaining=hits(trial)
            if not remaining and not refined(trial):
                dr=trial
                row.update(remaining=0,scale=scale,reweighted=True)
                break
        else:
            corr[lid]=desired
    return dr,report

@dataclass
class Fit:
    d:Path
    cfg:dict
    v:np.ndarray
    src:np.ndarray
    pts:np.ndarray
    center:np.ndarray
    scale:float
    eye_y:float
    eye_z:float
    eyes:list
    s0:np.ndarray
    ss:float
    zs:float
    cache:Path
    camera_cage:np.ndarray|None=None
    identity:dict|None=None
    studies:dict|None=None

    @property
    def dental_origin(self):
        """Fixed origin for rigid oral anatomy, independent of soft lip pressure."""
        frame=(self.identity or {}).get('oralOriginMm')
        if frame is None:return self.v[474].copy()
        return np.array([0.,self.eye_y,self.eye_z])+.01*np.asarray(frame)

    def pixels(self,p):
        return (p[...,:2]-[0,self.eye_y])*[self.scale,-self.scale]+self.center
    def project_target(self,p):
        return (p[...,:2]-[0,self.eye_y])*[self.ss,-self.ss]+self.s0
    def to_world(self,p):
        return (p-self.center)/[self.scale,-self.scale]+[0,self.eye_y]

def posterior_alignment(vertices,cloud,legacy,proposed):
    """Choose one coherent posterior warp using both sides of the sculpt.

    Compare to the actual sampled surface. The typical gap to the next
    sample sets the resolution of the comparison. A cropped side, a small
    improvement inside that gap, or a worse tail keeps the initial warp.
    """
    from scipy.spatial import cKDTree
    if not len(vertices) or not np.any(proposed!=legacy):return False
    if len(cloud)<3 or not np.isfinite(cloud).all():return False
    tree=cKDTree(cloud)
    old=vertices.copy()
    old[:,2]+=legacy
    new=vertices.copy()
    new[:,2]+=proposed
    d0=tree.query(old)[0]
    d1,near=tree.query(new)
    spacing=tree.query(cloud[near],k=2)[0][:,1]
    for sign in (-1,1):
        half=vertices[:,0]*sign>0
        if half.sum()<3 or (sign*cloud[near[half],0]<=0.).sum()>half.sum()//2:return False
        before,tail=np.percentile(d0[half],[50,90])
        after,worst=np.percentile(d1[half],[50,90])
        if after+np.median(spacing[half])>=before or worst>tail:return False
    return True


def fit_vault(v,cloud,head,eye_y):
    """Align the large posterior volume before the small-distance surface wrap.

    The back of a cranium can be far outside the closest-point rejection
    threshold. Match sagittal sections to the sculpt first, preserving the
    brow, cheeks, ears and jaw. Taper across both meshes at the neck.
    """
    y=np.linspace(-1.26,1.18,180)
    def profile(p):
        strip=p[(abs(p[:,0])<.31)&(p[:,2]<.59)]
        ys=strip[:,1]-eye_y
        ids=np.clip(np.searchsorted(y,ys),0,len(y)-1)
        z=np.full(len(y),2.)
        np.minimum.at(z,ids,strip[:,2])
        good=(z<1.)&(y>-.975)&(y<.856)
        if good.sum()<10:raise ValueError('Incomplete posterior sculpt profile')
        return np.interp(y,y[good],z[good])
    start=profile(v[head])
    target=profile(cloud)
    rear=gaussian_filter1d(start,5.)
    offset=gaussian_filter1d(np.clip(target-start,-.34,.34),4.)
    x,h,z=v.T
    h=h-eye_y
    depth=z-np.interp(h,y,rear)
    strength=ramp(-1.48,-.77,h)*ramp(1.055,.687,h)
    # Use depth and lateral falloff so the large displacements at the
    # centre do not fold the thin structures near the temples.
    strength*=ramp(.69,.055,depth)*ramp(.704,.392,abs(x))*ramp(.375,.065,z)
    shift=np.interp(h,y,offset)
    dz=strength*shift
    # A large axial correction applied only at the middle leaves two
    # posterior ridges. Each transverse section should shorten coherently.
    # Anchor at the ear, then open the warp towards the mid-vault above
    # the ears. Carry it over the apex instead of pinching it to zero.
    anchor=np.min(z[EAR_ROOT])
    apex=h[head].max()
    ear=max(h[EAR_ROOT].max(),0.)
    if apex>ear:
        pivot=anchor+.5*(v[[6785,6828],2].mean()-anchor)*ramp(ear,apex,h)
        # Smoothstep peaks at derivative 1.5. Reserve at least a quarter
        # of each axial interval even at maximum shortening.
        posterior=np.minimum(np.interp(h,y,rear),pivot-2.*np.abs(shift)-1.e-6)
        section=shift*ramp(pivot,posterior,z)
        fade=ramp(-.5*apex,0.,h)
        candidate=dz+fade*(section-dz)
        affected=head[(h[head]>ear)&(z[head]<pivot[head])]
        if posterior_alignment(v[affected],cloud,dz[affected],candidate[affected]):
            dz=candidate
    v[:,2]+=dz
    top=np.clip(np.percentile(cloud[:,1],99.993)-v[head,1].max(),-.051,.051)
    v[:,1]+=.93*top*ramp(.45,.98,h)

def frontal_span(fit,mask,W):
    """Reconcile the front scan with the sculpt without moving the apertures.

    Both data sets have already been put in pupil coordinates. Measure the
    ear flare separately from the temple and jaw. A single residual function
    across the whole outline would stamp the helix into the side of the skull.
    """
    f,ft,tag=islands()
    ids,_,quad,_=subset(f,ft,tag==0)
    stencil,q=catmull(len(ids),quad)
    tri=triangles(q)
    v=fit.v
    p=stencil@v[ids]
    px=fit.pixels(p)
    size=len(mask)
    observed=mask.max(2)>135
    outline=raster(np.c_[px,p[:,2]],tri,size)[0]>=0
    h=(np.arange(size)-fit.center[1])/fit.scale
    def widths(field):
        x1=field.argmax(axis=1)
        x2=size-1-field[:,::-1].argmax(axis=1)
        return (x2-x1)*.5/fit.scale
    ref=widths(observed)
    base=widths(outline)
    if np.median(ref[abs(h)<.165])<.45:return
    error=np.clip(ref-base,-.045,.049)
    # Bridge the two short intervals in which the silhouette switches
    # between ear and scalp. The ear is fitted on its own support below.
    bridge=((h<-.166)|(h>.543))&(h>-.782)&(h<.835)
    outer=(h>.012)&(h<.385)
    def curve(valid,spread):
        line=np.interp(h,h[valid],error[valid])
        return gaussian_filter1d(line,fit.scale*spread)
    skull=curve(bridge,.095)
    pinna=curve(outer,.067)
    x,y,z=v.T
    ax=abs(x)
    down=fit.eye_y-y
    lateral=ramp(.356,.665,ax)
    # Weight the jaw near its border without catching the collar or drawing
    # the masseter into the lips. Let the crown taper to the original vault.
    jaw=ramp(.248,.44,ax)*ramp(.33,.51,z)*ramp(.32,.59,down)
    body=np.maximum(lateral,jaw)*ramp(1.04,.773,down)*ramp(-.989,-.59,down)
    body*=ramp(-.43,.06,z)*ramp(1.19+.23*jaw,.86+.22*jaw,z)
    ear=ramp(.584,.716,ax)*ramp(.07,.224,z)*ramp(.694,.506,z)
    ear*=ramp(-.22,-.076,down)*ramp(.603,.371,down)
    def bounds(a):
        # Find the superior and inferior attachment levels where there is
        # a clear change of lateral span. Ignore weak or occluded edges.
        slopes=np.gradient(gaussian_filter1d(a,fit.scale*.014))*fit.scale
        limits=[]
        for start,end,sign in [(-.164,.036,1),(.296,.53,-1)]:
            i=np.argmax(np.where((h>start)&(h<end),slopes*sign,0))
            limits.append(h[i] if slopes[i]*sign>1.3 else np.nan)
        return np.array(limits)
    shift=np.nan_to_num(bounds(ref)-bounds(base)).clip(-.036,.058)
    dy=-ear*np.interp(down,[.027,.399],shift)
    side=np.interp(down,h,skull)*(.692+.487*jaw)
    flare=np.interp(down,h,pinna)*.97
    # Moving the inferior ear down moves its wider part onto the old
    # lower outline. Account for this before adding lateral displacement.
    taper=np.interp(down-dy,h,gaussian_filter1d(ref,fit.scale*.039))
    taper-=np.interp(down,h,gaussian_filter1d(ref,fit.scale*.039))
    flare+=taper.clip(-.016,.008)*ramp(-.02,.16,down)
    delta=np.c_[np.sign(x)*(body*side*(1-ear)+ear*flare),dy,np.zeros(len(v))]
    for _ in range(3):delta=.55*delta+.45*(W@delta)
    v+=delta

def sagittal_profile(fit,cloud,W):
    """Recover the labiomental fold and lip roll from the median plane.

    Compare leading contours only in a narrow strip through the chin.
    The mouth seam keeps a common displacement for both margins, with
    the dental arch and the tongue following its anchor.
    """
    f,ft,tag=islands()
    ids,_,quad,_=subset(f,ft,tag==0)
    stencil,_=catmull(len(ids),quad)
    v=fit.v
    y=np.linspace(.30,1.28,197)
    def profile(p):
        x,h,z=p.T
        h=fit.eye_y-h
        ok=(abs(x)<.071)&(h>.3)&(h<1.278)&(z>.85)
        i=np.minimum(len(y)-1,np.searchsorted(y,h[ok]))
        data=np.zeros(len(y))
        np.maximum.at(data,i,z[ok])
        present=data>0
        if present.sum()<13:return
        return np.interp(y,y[present],data[present])
    sculpt=profile(cloud)
    fitted=profile(stencil@v[ids])
    if sculpt is None or fitted is None:return
    error=gaussian_filter1d((sculpt-fitted).clip(-.026,.025),3.7)
    x,h,z=v.T
    down=fit.eye_y-h
    lip=fit.eye_y-v[474,1]
    d=np.interp(down,y,error)
    near=ramp(.079,.022,abs(down-lip))
    d+=near*(np.interp(lip,y,error)-d)
    nasal=ramp(lip-.30,lip-.19,down)
    low=ramp(lip+.384,lip+.239,down)
    width=.222+.088*ramp(lip+.036,lip+.183,down)
    weight=nasal*low*ramp(width,.042,abs(x))*ramp(.29,.079,np.interp(down,y,fitted)-z)
    delta=.87*weight*d
    for _ in range(2):delta=.67*delta+.33*(W@delta)
    v[:,2]+=delta

def conform(name,debug=False,prior=False):
    cfg=config(name)
    d=ROOT/'sources'/name
    cache=get_sculpt(d)
    ipd=cfg.get('pupilSpanMm',62.5)*.01
    v=human(cfg)
    v0=v.copy()
    p=landmarks(d);sc=landmarks(d,'sculpt')
    center,px=camera(p,ipd);s0,ss=camera(sc,ipd)
    zs=np.load(cache/'sculpt.npy')
    # Generated sculpts can paint the iris on a flat or sunken eyeball. The
    # optional offset moves the corneal plane forward from that surface.
    ez=sample(zs,sc[[468,473]]).mean()+cfg.get('eyeDepthMm',0.)*.01*ss/1860
    ey=v[[6785,6828],1].mean()
    front=v[[6785,6828],2].mean()-.002
    fit=Fit(d,cfg,v,v0,p,center,px,ey,front,[],s0,ss,ez,cache)
    mask=read(d/'mask.png')
    mirror_ix=mirror()
    f,ft,tag=islands()
    head=np.unique(f[tag==0])
    W=neighbor(len(v),f)
    # Anchor major features in the input camera. Use 3D RBF so similar motion
    # reaches the oral cavity, brow attachments and the dental helpers.
    sites=[];moves=[];smooth=[]
    def anchor(pt,goal,s=.001):
        sites.append(pt);moves.append(goal-pt);smooth.append(s)
    def landmark(i,l,stiff=.001,zz=True):
        pt=v[i]
        xy=fit.to_world(p[l])
        z=pt[2]
        if zz:
            tz=sample(zs,sc[[l]])[0]
            z+=np.clip(front+(tz-ez)*1860/ss-z,-.145,.145)*.8
        anchor(pt,np.r_[xy,z],stiff)
    for i,l in [(133,168),(135,6),(294,4),(317,2),(474,13),(493,14),(455,0),(496,17),(733,199),(747,152)]:
        landmark(i,l,.0014 if i not in (474,493) else .0003,i not in (747,317))
    for sign in [1,-1]:
        flip=lambda i: i if sign==1 else mirror_ix[i]
        for i,l,r in [(7191,291,61),(7086,327,98)]:
            landmark(flip(i),l if sign==1 else r,.0012)
        for i,l,r in [(11904,397,172),(11901,378,149),(7449,377,148),(11800,356,127),(11788,323,93)]:
            pt=v[flip(i)]
            aim=fit.to_world(p[l if sign==1 else r])
            anchor(pt,pt+np.r_[np.clip(aim-pt[:2],-.07,.07)*[.7,.32],0],.011)
        side=sign*(np.arange(mask.shape[1])-center[0])>0
        eye=(mask[:,:,2]>175)&(mask[:,:,0]<95)&side
        y,x=np.nonzero(eye)
        if len(x)<100: raise ValueError('Missing eye in mask')
        lid=flip(LID)
        pupil=fit.to_world(p[473 if sign>0 else 468])
        xs=v[lid,0]*sign
        xn=(xs-xs.min())/np.ptp(xs)
        lo,hi=x.min()-3,x.max()+3
        tx=(lo+xn*(hi-lo)) if sign>0 else (hi-xn*(hi-lo))
        _,_,top,bottom=box_contour(eye,tx)
        upper=(np.arange(28)<=7)|(np.arange(28)>=22)
        ty=np.where(upper,top+3.1,bottom-.5)
        target=fit.to_world(np.c_[tx,ty])
        # Eyeball optical centre, anatomical radius and a mildly oblate sclera.
        radii=np.array([.165,.143,.138])*(.94+.06*(hi-lo)/(.25*px))
        orb=np.r_[pupil,front-radii[2]+.002]
        fit.eyes.append((orb,radii,lid))
        for j in [0,2,4,7,12,15,18,22,25]:
            dest=np.r_[target[j],v[lid[j],2]]
            anchor(v[lid[j]],dest,.0007)
    for i in [881,962,11998,5399,791]:
        pt=v[i];goal=pt.copy()
        if i==881:goal[1]=ey+(center[1]-np.where(mask.max(-1)>140)[0].min())/px
        anchor(pt,goal,.002)
    for x in [-.45,0,.45]:
        for z in [-.35,.35,1.05]:
            pt=np.array([x,ey-1.42,z]);anchor(pt,pt,.003)
    transform=RBFInterpolator(np.array(sites),np.array(moves),smoothing=np.array(smooth))
    active=v[:,1]>ey-1.6
    v[active]+=transform(v[active])*ramp(ey-1.6,ey-1.12,v[active,1:2])
    # Register the dense target in physical units. A robust, smoothed point-to-plane
    # update preserves the template at creases, open edges and high curvature loops.
    raw=np.fromfile(cache/'v.bin','f').reshape(-1,3)
    cloud=raw[:,[2,1,0]]*[-1,1,1]
    cloud=(cloud-[(s0[0]-1024)/1860,(1954-s0[1])/1860,ez])*1860/ss+[0,ey,front]
    fit_vault(v,cloud,head,ey)
    tree=cKDTree(cloud)
    nr=normals(v,f)
    base=v.copy()
    x,y,z=v.T
    dx=abs(x)-ipd/2
    eyeDist=np.sqrt((dx/.225)**2+((y-ey)/.158)**2)
    lips=np.linalg.norm((v[:,:2]-fit.to_world(p[13]))/[.335,.16],axis=1)
    alpha=ramp(ey-1.25,ey-.89,y)*(.12+.88*ramp(.68,1.23,eyeDist))*(.16+.84*ramp(.6,1.15,lips))
    alpha*=np.where(z<front-.60,.48,1.)
    alpha*=np.where((z<front-.4)&(abs(x)>.64),.33,1.)
    for iteration in range(9):
        dist,ii=tree.query(v[head],k=5)
        vec=cloud[ii].mean(1)-v[head]
        dot=(vec*nr[head]).sum(1)
        weight=ramp(.165,.057,dist[:,0])*alpha[head]
        delta=np.zeros_like(v)
        delta[head]=(nr[head]*dot[:,None]*.78+vec*.22)*weight[:,None]
        for k in range(4 if iteration<5 else 2):
            delta=.35*delta+.65*(W@delta)
        v[head]+=.52*delta[head]
        v[head]+=.22*((W@(v-base))[head]-(v-base)[head])
        nr=normals(v,f)
    # Soft constraints place the eyelid margins over the sclera and seal lips.
    fixed=np.zeros(len(v));corr=np.zeros_like(v)
    rims=[]
    for orb,rad,lid in fit.eyes:
        sign=np.sign(orb[0]);side=sign*(np.arange(mask.shape[1])-center[0])>0
        eye=(mask[:,:,2]>175)&(mask[:,:,0]<95)&side
        pos=fit.pixels(v[lid])
        _,_,top,bottom=box_contour(eye,pos[:,0])
        upper=(np.arange(28)<=7)|(np.arange(28)>=22)
        high,low=4.3,.6
        pos[:,1]=np.where(upper,top+high,bottom-low)
        rims.append((lid,bottom-top,high+low))
        xy=fit.to_world(pos)
        z=orb[2]+rad[2]*np.sqrt(np.clip(1-(((xy-orb[:2])/rad[:2])**2).sum(1),0,1))
        corr[lid]=np.c_[xy,z+.006]-v[lid]
        fixed[lid]=1
    for ring in [UPPER,LOWER]:
        for side in [np.array(ring),mirror_ix[ring]]:
            x=abs(v[side,0])
            p0=fit.to_world(p[13]);corner=fit.to_world(p[291 if v[side[-1],0]>0 else 61])
            u=np.clip(x/abs(corner[0]),0,1)
            line=p0[1]*(1-u*u)+corner[1]*u*u
            corr[side,1]=line-v[side,1]+.3*(v0[side,1]-v0[ring[0],1])*(1-u)
            fixed[side]=1
    dr,fit.rim_report=fit_margins(v,f[tag==0],W,corr,fixed,rims)
    v+=dr
    # Fit the auricle toward the back in the side projection. Use a smooth
    # falloff to retain the antihelix relief and keep the lower lobe rounded.
    x,y,z=v.T
    lateral=abs(x)
    ear=ramp(.575,.72,lateral)*ramp(.865,.56,z)*ramp(.02,.23,z)*ramp(ey+.25,ey+.07,y)*ramp(ey-.72,ey-.48,y)
    low=ramp(ey-.23,ey-.52,y)
    v[:,2]-=ear*(.052+.034*low)
    v[:,0]-=np.sign(x)*ear*low*.018
    v[:,1]+=ear*low*.026
    # Resolve the groove behind each auricle before sampling the profile.
    # Increase the fold at the attachment while rounding the hanging lobe.
    x,y,z=v.T
    h=ey-y
    old=cfg['age']
    ax=abs(x)
    region=ramp(.055,.218,h)*ramp(.637,.524,h)*ramp(.87,.75,ax)*ramp(.514,.632,ax)
    under=ramp(.541,.38,z)*ramp(.11,.202,z)
    control=np.exp(-((ax-(.638+.042*old))/.056)**2)
    root=control*under*ramp(.231,.421,h)
    shoulder=ramp(-.117,.05,h)*ramp(.457,.224,h)*under
    dz=control*shoulder*.066+root*.051
    dy=root*(.032-.019*old)
    tip=region*ramp(.43,.285,z)*ramp(.65,.756,ax)*ramp(.212,.462,h)
    dz-=.016*tip
    dx=-(.006+.012*old)*tip
    lobe=region*ramp(.314,.465,h)*ramp(.65,.57,z)
    dy-=.021*(1-old)*lobe*ramp(.61,.71,ax)
    correction=np.c_[dx*np.sign(x),dy,dz]
    for _ in range(3):correction=.39*correction+.61*(W@correction)
    v+=correction
    for _ in range(3):
        v+=.48*lobe[:,None]*((W@v)-v)
    fold_ear(v,old)
    # Match the transverse ear span to the sculpt after the posterior
    # adjustment. Ignore ear-root overhangs in the sagittal silhouette.
    x,y,z=v.T
    edge=ramp(.564,.741,abs(x))*ramp(.683,.5,z)*ramp(.077,.151,z)
    edge*=ramp(ey+.288,ey+.119,y)*ramp(ey-.708,ey-.51,y)
    outer=np.abs(cloud[(cloud[:,1]>ey-.55)&(cloud[:,1]<ey+.16),0])
    width=np.percentile(outer,99.93)
    move=np.clip(width-abs(x[edge>.66]).max(),-.046,.021)
    v[:,0]+=np.sign(x)*edge*move
    v[:,1]+=edge*(.011+.012*(1-old))*ramp(ey-.198,ey+.048,y)
    frontal_span(fit,mask,W)
    sagittal_profile(fit,cloud,W)
    alar_fold(v,W)
    release_folds(v,W)
    from profile_fit import lip_contour
    measured=lip_contour(fit,(f,ft,tag))
    # Keep one-to-one UV correspondence with the ear position in the
    # side capture. Open the pinna only on the final deformation cage.
    fit.camera_cage=v.copy()
    pinna(fit,W)
    if debug:
        (cache/'profile-fit.json').write_text(json.dumps(measured,indent=2)+'\n')
        (cache/'rim-fit.json').write_text(json.dumps(fit.rim_report,indent=2)+'\n')
    # The initial ellipsoid is a scaffold for registering the scan.
    # A rotating eye must have a stable radius or it breaks the temple
    # surface during a horizontal saccade. Seat the cornea at the aperture.
    for i,(center,rad,ring) in enumerate(fit.eyes):
        radius=.1355-.0049*cfg['age']
        actual=center+[0,0,.020-.002*cfg['age']]
        fit.eyes[i]=(actual,np.full(3,radius),ring)
    if not prior and (d/'identity.json').is_file():
        from character_fit import apply
        apply(fit)
    elif not prior and (d/'compact-fit.json').is_file():
        from capture_set import compact
        from character_fit import apply
        if compact(d):apply(fit,compact=True)
    if debug:
        preview=read(d/'front.png')
        points=fit.pixels(v).round().astype('i')
        nn=normals(v,f)
        cv2.polylines(preview,[points[ix] for ix in f[(tag==0)&(nn[f,2].mean(1)>.05)]],True,(25,232,218),1,cv2.LINE_AA)
        save(cache/'fit.jpg',preview)
        print(name,'registration distances (mm)',np.percentile(tree.query(v[head])[0],[50,90,95])*100,'eyes',fit.eyes[0][0], 'mouth',v[474],v[493])
    return fit

if __name__=='__main__':
    import sys
    for c in sys.argv[1:]:conform(c,True)
