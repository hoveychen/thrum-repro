"""Lateral lip and incisor observations. +Z points forward in template space.

A mask gives visible boundaries. Camera normals constrain local tangent planes.
Depth predictions are per camera, accepted only when they agree with the
registered mesh. Unseen returns are defined by thickness and contact.
"""
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve
from functools import lru_cache
import cv2
from base import unit,ramp
from cameras import project
from fit_capture import calibration
from raster import read,sample,raster
from oral_fields import fields
from multifit import depth_scale

@lru_cache(maxsize=6)
def sheet(folder,mode):
    dest=folder/('rim-'+mode+'.json')
    mask=dest.with_name('rim-'+mode+'-mask.png')
    if not mask.is_file():return None,None
    m=cv2.resize(read(mask),(2048,2048),interpolation=cv2.INTER_NEAREST)
    table=json.loads(dest.read_text())
    labels=(m>128).astype('B')@np.uint8([1,2,4])
    photo=folder/('rim-'+mode+'.png')
    if mode in ('profile','oblique') and photo.is_file():
        from oral_labels import profile_enamel,oblique_enamel
        clean=profile_enamel if mode=='profile' else oblique_enamel
        rgb=None
        for row in table.values():
            if row.get('mirror'):continue
            x,y,r,b=row['cell']
            cell=labels[y:b,x:r]
            if not (cell[:,:3]==7).any() and not (cell[:,-3:]==7).any():continue
            if rgb is None:rgb=cv2.resize(read(photo),(2048,2048),interpolation=cv2.INTER_AREA)
            labels[y:b,x:r]=clean(cell,rgb[y:b,x:r])
    return table,labels

def get(fit,k,mode='profile',pose=None):
    info,labels=sheet(fit.d/'performance',mode)
    if not info or k not in info or k=='opposite':return
    if pose is None:pose=fit.studies[k]
    item=info[k]
    x,y,r,b=item['cell']
    X,Y,W,H=item['box']
    seg=labels[y:b,x:r]
    camera=calibration(fit,'west' if mode=='profile' else 'obliqueLeft')
    R,O,s=camera
    delta=([0,fit.eye_y,fit.eye_z]-O)@R.T*100
    A=np.diag([100/s,-100/s])
    t=-np.array([1023.5,1023.5])@A
    if mode=='oblique' and 'obliqueMatrix' in pose:
        m=np.asarray(pose['obliqueMatrix'])
        A,t=m[:2],m[2]
    region=np.diag([(W-X)/(r-x),(H-Y)/(b-y)])
    return seg,region@A,(np.array([X,Y])+.5*np.diag(region)-.5)@A+t-delta[:2],R,[x,y]

def interval(mask,M,b):
    # At a given height evaluate the silhouette facing the camera left.
    row=np.flatnonzero(mask.sum(1)>6)
    if len(row)<6:return
    near=mask.argmax(1)[row]
    far=mask.shape[1]-1-mask[:,::-1].argmax(1)[row]
    front=np.c_[near,row]@M+b
    back=np.c_[far,row]@M+b
    return np.c_[front[:,1],-front[:,0],-back[:,0]][::-1]

def features(fit,k,mode='profile',pose=None):
    study=get(fit,k,mode,pose)
    if not study:return
    seg,M,B,R,_=study
    home=(fit.v[474]-[0,fit.eye_y,fit.eye_z])*100
    home=R@home
    lam=seg.copy()
    # Ignore tiny isolated regions.
    for i in [1,2,3,7]:
        n,labels,st,_=cv2.connectedComponentsWithStats((seg==i).astype('B'))
        small=np.flatnonzero((st[:,4]<55)|((st[:,0]<3)&(i==7)))
        if len(small):lam[(labels>0)&np.isin(labels,small)]=0
    up,lo,en,dn=[interval(lam==j,M,B-home[:2]) for j in (1,2,7,3)]
    if up is None or lo is None:return
    pix=abs(M[0,0])
    def tip(a):
        if a is None:return
        return float(np.quantile(a[:,1],.965))
    def opening(a,upper):
        front=a[a[:,1]>tip(a)-2.35]
        return np.quantile(front[:,0],.025 if upper else .975)
    iy,ix=np.where((lam==1)|(lam==2))
    loc=np.c_[ix,iy]@M+B-home[:2]
    contact=loc[loc[:,0]>=np.percentile(loc[:,0],99.25)]
    mid=[np.percentile(loc[:,0],99.88),np.median(contact[:,1])]
    upper=opening(up,True)
    lower=opening(lo,False)
    return dict(upper=up,lower=lo,enamel=en,lowerTeeth=dn,upperPeak=tip(up),lowerPeak=tip(lo),
                upperTooth=tip(en),lowerTooth=tip(dn),corner=mid,edges=np.array([upper,lower]))

def envelope(fit):
    """Estimate depth in profile and oblique views. Reject lateral
    extrapolations inconsistent with the known dental width or corner.
    """
    estimates={}
    for k in ('neutral','closedSmile','parted','gentle','full','laugh','jaw','pucker'):
        candidates=[]
        for mode in ('profile','oblique'):
            data=features(fit,k,mode)
            if not data:continue
            u,v=data['corner']
            mouth=fit.studies[k]['mouth']
            if mode=='oblique':
                x=mouth['right']-fit.v[474,0]*100
                theta=np.deg2rad(47)
                # Angles are nominal. Limit depth sensitivity to camera drift.
                z=(np.cos(theta)*x-u)/np.sin(theta)
            else:z=-u
            fields=['upperPeak','lowerPeak','upperTooth','lowerTooth','edges']
            estimates.setdefault(k,{})[mode]={p:data[p] for p in fields}
            estimates[k][mode]['cornerDepth']=z
            if -46<z<-9.:candidates.append((z,1 if mode=='profile' else .43))
        if candidates:estimates[k]['cornerDepth']=float(np.average(np.array(candidates)[:,0],weights=np.array(candidates)[:,1]))
    return estimates

if __name__=='__main__':
    from conform import conform
    import sys
    for name in sys.argv[1:]:
        f=conform(name)
        for k,r in envelope(f).items():
            print(name,k.ljust(10),end='  ')
            for view in ('profile','oblique'):
                c=r.get(view)
                if c:print(view[0],np.round([*c['edges'],c['upperPeak'],c['lowerPeak'],c['upperTooth'] or 0,c['lowerTooth'] or 0,c['cornerDepth']],1),end=' ')
            print()

def raw_profile(fit,k):
    src=get(fit,k)
    if src is None:return
    q,M,B,R,_=src
    data=features(fit,k)
    if not data:return
    item=sheet(fit.d/'performance','profile')[0][k]
    folder=fit.d/'performance'
    x,y,r,b=item['cell']
    img=read(folder/'rim-profile.png')[y:b,x:r]
    # The outer border remains defined even below the lip pigment.
    from oral_labels import foreground
    inside=foreground(img)
    home=R@((fit.v[474]-[0,fit.eye_y,fit.eye_z])*100)
    contour=interval(inside,M,B-home[:2])
    if contour is None:return
    return data,contour

def contour_y(fit,k,reference):
    home=100*(fit.v[474,1]-fit.eye_y)
    m=fit.studies[k]['mouth']
    shift=reference['edges']-(np.array(m['lips'])[1:3,20]-home)
    n=features(fit,'neutral')
    baseline=np.mean(n['edges']) if n else 0
    return np.clip(.55*baseline+.45*np.mean(shift),-5.7,5.7)

def project_profile(parent,pose,k):
    fit=parent.fit
    direct=raw_profile(fit,k)
    if not direct:return pose
    data,curve=direct
    origin=parent.v[474]
    shift=contour_y(fit,k,data)
    x,y,z=(pose[parent.ids]-origin).T
    X,Y,Z=(parent.v[parent.ids]-origin).T
    a,u,l,b=np.array(fit.studies[k]['mouth']['lips'])[:,20]-origin[1]
    height=np.arange(-33.,23.01,.25)
    measured=gaussian_filter1d(np.interp(height+shift,curve[:,0],curve[:,1]),2.)
    valid=(height>curve[0,0]-shift+1)&(height<curve[-1,0]-shift-1)
    # Clear the opening. The silhouette within it is enamel or the
    # inside of a cheek, not the front lip surface.
    gate=ramp(-33.,-24.,height)*ramp(22.,15.,height)*valid
    if u-l>1.8:gate*=np.maximum(ramp(u-.2,u+2.,height),ramp(l+.5,l-1.42,height))
    else:gate*=.37+.63*ramp(.28,3.8,abs(height-.5*(u+l)))
    ids,S,t=parent.surface
    adjusted=pose.copy()
    front=ramp(-20.,-3.,Z)*ramp(27.,8.,abs(X))*ramp(-41.,-26.,Y)*ramp(28.,15.,Y)
    moved=pose[parent.ids]-parent.v[parent.ids]
    # Spread the pressure of protrusion into the attached chin pad.
    # This includes the return on the underside of the lower lip.
    if k=='pucker':
        w=front*ramp(7.,-4.,Y)*ramp(-31.,-19.,Y)
        for _ in range(10):
            moved+=(.67*w[:,None])*(parent.W@moved-moved)*[.34,.78,1.]
        adjusted[parent.ids]=parent.v[parent.ids]+moved
    changed=np.zeros(len(height))
    for it in range(3):
        v=S@adjusted[ids]-origin
        coords=v[:,[2,1,0]]*[-8.,-4.,1.]+[203.,92.,0.]
        tri=t[(v[t,0].min(axis=1)<17.)&(v[t,0].max(axis=1)>-17.)]
        q,bc,zbuf=raster(coords,tri,565,len(height))
        width=(203.-(q>=0).argmax(1)[::-1])/8.
        residual=gaussian_filter1d(np.clip(measured-width,-4.75,4.75)*gate,5.15)
        dx,dy,dz=(adjusted[parent.ids]-origin).T
        diff=np.interp(dy,height,residual)
        local=np.interp(dy,height,width)-dz
        factor=.46*front*(.30+.7*ramp(8.,1.,local))
        change=factor*diff
        for _ in range(3):change=.75*change+.25*(parent.W@change)
        adjusted[parent.ids,2]+=change
    parent.photometric.notes[k]['profile']={
        'medianErrorMm':np.median(abs(measured-width)[gate>.5]),'offsetYmm':float(shift)}
    return adjusted

def turn(parent,pose,k):
    """Fold the two surfaces around one rounded corner. The wider cheek
    support follows the measured change in depth, independently of width.
    """
    from character_fit import value
    from conform import mirror
    target=value(parent.fit,'lips.cornerDepth',{}).get(k)
    if target is None:return pose
    ids=parent.ids
    origin=parent.v[474]
    new=pose.copy()
    for sign,ix in [(1,7192),(-1,mirror()[7192])]:
        corner=pose[ix]-origin
        x,y,z=(parent.v[ids]-parent.v[ix]).T
        lateral=sign*x
        distance=np.sqrt((lateral/13.8)**2+(y/13.4)**2+(z/17.5)**2)
        weight=np.exp(-distance**2)
        move=target-corner[2]
        dz=np.clip(move,-8.,5.4)
        if parent.fit.identity.get('captureMode')=='compact':
            # Only the change in span was observed. Retain the free fit's
            # own profile support, especially on the far cheek as it turns
            # away from the viewer. The library constrains excess motion
            # without dictating the absolute depth of the commissure.
            dz*=.57
        new[ids,2]+=dz*.844*weight
        # The modiolus is a recess edged by cheek tissue, not a sharp
        # intersection of two straight wet lines.
        pad=np.exp(-((lateral-5.6)/4.3)**2-(y/6.4)**2-(z/12.8)**2)
        stretch=ramp(49.,64.,parent.fit.studies[k]['mouth']['width'])
        new[ids,2]+=.86*pad*stretch
        new[ids,1]+=.58*pad*stretch
        movement=new[ids]-parent.v[ids]
        w=np.exp(-((x/6.2)**2+(y/5.6)**2+(z/9.3)**2))
        for _ in range(6):
            movement+=w[:,None]*(parent.W@movement-movement)*[.42,.49,.59]
        new[ids]=parent.v[ids]+movement
    return new

def shape(parent,pose,k):
    pose=project_profile(parent,pose,k)
    return turn(parent,pose,k)


def measured_line(parent,k,mode,index):
    study=get(parent.fit,k,mode)
    if not study:return
    q,M,B,R,_=study
    other=index+1
    mask=(q==other).astype('B')
    kernel=np.ones((5,5),'B')
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    cols=np.flatnonzero(mask.sum(0)>6)
    if len(cols)<75:return
    line=mask.argmax(0)[cols] if index else len(mask)-1-mask[::-1].argmax(0)[cols]
    uv=np.c_[cols,line]@M+B-(R@parent.v[474])[:2]
    x,y=uv.T
    y=gaussian_filter1d(y,10.)
    data=parent.fit.studies[k]['mouth']
    target=data['lips'][index+1][20]-parent.v[474,1]
    near=x.min()+3.
    actual=np.median(y[(x>near)&(x<near+4.0)])
    if not np.isfinite(actual):return
    if mode=='profile':
        dry=features(parent.fit,k)
        shift=contour_y(parent.fit,k,dry)
        y-=.56*shift+.44*(actual-target)
    else:
        y-=actual-target
    return x,y,R

def fit_wetline(parent,pose,k):
    """Fit the profile and oblique wet boundaries as well as the front.
    For a 3D sample (x,y,z) on the contour, y=f(Rx). Linearize this
    constraint in y,z, with the frontal camera holding most of the y fit.
    """
    from articulation import both,ROWS
    m=parent.fit.studies[k]['mouth']
    if m['aperture']<1.6:return pose
    home=parent.v[474]
    prior=pose.copy()
    for j,layers in enumerate(ROWS):
        row=both(layers[0])
        arr=pose[row]-home
        x,y,z=arr.T
        spread=np.clip(abs(x)/(.5*m['width']),0,1.1)
        dz=np.zeros(len(y));dy=dz.copy()
        total=dz.copy()
        for mode,weight in [('profile',1.),('oblique',.53)]:
            data=measured_line(parent,k,mode,j)
            if data is None:continue
            u,v,R=data
            px=abs(x)*R[0,0]+z*R[0,2]
            expected=np.interp(px,u,v)
            slope=np.clip(np.gradient(v,u),-1.42,1.42)
            slope=np.interp(px,u,gaussian_filter1d(slope,7.))
            # The medial lip overlaps the other side's silhouette in profile.
            # Remove its ambiguous slope at the turning point.
            support=ramp(u.min()-.35,u.min()+2.,px)*ramp(u.max()+.5,u.max()-3.,px)
            support*=ramp(1.02,.92,spread)
            upper=.43 if not j else 1.
            trust=weight*support*upper
            derivative=-slope*R[0,2]
            residual=np.clip(expected-y,-5.,4.)
            # Near the lower premolar, pull the lip around the incisors.
            # The following contact solve caps depth at the rigid arch.
            dz+=trust*residual*derivative/(derivative**2+.32)
            dy+=trust*residual*.28/(derivative**2+.82)
            total+=trust
        dz=np.clip(dz/np.maximum(total,1.),-3.85,2.)
        dy=np.clip(dy/np.maximum(total,1.),-1.05,.82)
        if j:dz-=.66*ramp(1.,.6,spread)*ramp(3.,10.,m['aperture'])
        for r,amount in zip(layers,(1.,.9,.87,.41)):
            ix=both(r)
            xx=pose[ix,0]-home[0]
            prior[ix,2]+=amount*np.interp(xx,x,dz)
            prior[ix,1]+=amount*np.interp(xx,x,dy)
    return parent.carry(pose,prior)


@lru_cache(maxsize=1)
def tracks():
    """Trace the transverse loops from the midline through regular quads."""
    from conform import islands
    f=islands()[0]
    def neighbours(i):
        u=np.where(f==i)
        return set(f[np.repeat(u[0],2),(np.repeat(u[1],2)+np.tile([1,-1],len(u[1])))%4])
    result={}
    lines=([362,455,466,467,509,468,474,520,537],[540,523,493,494,513,495,496,492,5337,491,724,733])
    exclude=set(np.concatenate(lines))
    for j in exclude:
        indices=[j]
        for branch in sorted(neighbours(j)-exclude-{554,557}):
            prev=j;now=branch
            for _ in range(6):
                indices.append(now)
                quad=f[(f==now).any(1)]
                if len(quad)!=4:break
                step=neighbours(now)-set(quad[(quad==prev).any(1)].ravel())-exclude
                if len(step)!=1:break
                prev,now=now,step.pop()
        result[j]=np.array(indices)
    return result

def round_lips(parent,pose,k):
    """Preserve the cushion beneath a pursed lip. A single projected
    silhouette cannot tell which ring of the folded surface produced it.
    Fit ordered hoops with a wet line, pad, lip border and chin attachment.
    """
    if k not in ('pucker','U','O','M','closedSmile','anger','compress','full','jaw','laugh','stretch','gentle','surprise'):return pose
    home=parent.v[474]
    m=parent.fit.studies[k]['mouth']
    outer,u,l,base=np.array(m['lips'])[:,20]-home[1]
    h=np.clip(l-base,4.,14.)
    rest=(parent.v-home)
    current=pose-home
    closed=m['aperture']<.53
    folded=k in ('pucker','O','U')
    source=features(parent.fit,'pucker' if folded else 'full')
    # Evaluate caged ring spacing perpendicular to the lip opening.
    low=current[[493,494,513,495,496],2].max()
    peak=(source['lowerPeak'] if source else low)
    if k=='pucker':low=.14*low+.86*peak
    elif k=='U':low=.4*low+.6*peak
    elif k in ('full','laugh','stretch','gentle'):low+=np.clip(peak-low,-1.,.8)*.46
    bottomY=base
    if folded:bottomY=l-.93*h
    under=bottomY-6.55
    support=current[491,2]
    guide=raw_profile(parent.fit,k)
    if guide:
        data,curve=guide
        support=np.interp(under+contour_y(parent.fit,k,data),curve[:,0],curve[:,1])
    elif folded:support=rest[491,2]+1.25
    support=np.clip(support,low-13.,low-3.24)
    seam=current[493,2]
    if closed:
        seam=.5*(current[474,2]+seam)
        seam=min(seam,low-.46)
    gap=np.clip(low-support,3.8,14.)
    # Avoid a horizontal underside terminating in a projecting blade.
    # Ring 496 is the visible vermilion border and 492 already faces down.
    targets={
        540:(l-.21*h,seam-2.85),523:(l-.073*h,seam-1.42),493:(l+.13 if closed else l,seam),
        494:(l-.121*h,seam+.48*(low-seam)),513:(l-.313*h,low-.32),
        495:(l-.59*h,low+.24),496:(bottomY,low-.135*gap),
        492:(bottomY-1.95,low-.493*gap),5337:(bottomY-4.62,low-.873*gap),
        491:(under,support),724:(under-4.,.55*support+.45*rest[724,2])}
    if closed:
        targets.update({474:(u-.114,seam),520:(u+.36,seam-1.34),537:(u+1.27,seam-2.84),
                        468:(u+.36,.49*seam+.51*current[509,2])})
    change=np.zeros_like(pose)
    for vertex,(yy,zz) in targets.items():
        ids=tracks()[vertex]
        x=abs(rest[ids,0])
        gain=ramp(21.,3.,x)
        gain*=.96 if folded else .69 if closed else .72 if vertex in (492,496,5337,491) else .25
        if vertex in (540,523,493,474,520,537,468) and closed:gain=ramp(20.,4.,x)*.94
        if k in ('O','U'):gain*=.84
        delta=np.array([yy,zz])-current[vertex,1:]
        change[ids,1:]=gain[:,None]*np.clip(delta,[-6.3,-7.2],[4.,5.8])
    return pose+change


def wrap_lower(parent,pose,k):
    """Use the inverse lateral contour to fit the curl behind the lip.

    Horizontal displacements in the frontal image change lip width. In the
    profile the same axis is lip depth. Solve along the latter, starting at
    the mandibular incisor and ending at the shared corner. The gum/crown
    envelope will limit how far back the inner edge can go.
    """
    from articulation import both,ROWS
    measured=features(parent.fit,k)
    if not measured or measured.get('lowerTooth') is None:return pose
    home=parent.v[474]
    lower=measured['lower']
    m=parent.fit.studies[k]['mouth']
    shift=contour_y(parent.fit,k,measured)
    seg,M,B,R,_=get(parent.fit,k)
    # Include the bottom of the visible arch in the contour, then find
    # the rising part of the lip with the central return excluded.
    mask=cv2.morphologyEx(np.uint8(seg==2),cv2.MORPH_OPEN,np.ones((4,4),'B'))
    cols=np.flatnonzero(mask.sum(0)>6)
    if len(cols)<75:return pose
    path=np.c_[cols,mask.argmax(0)[cols]]@M+B-(R@home)[:2]
    xp,yp=path.T
    yp=gaussian_filter1d(yp,7.5)-shift
    possible=np.flatnonzero((xp>=-measured['lowerTooth']-.25)&(xp<=-measured['lowerTooth']+3.1))
    if len(possible)<3:return pose
    start=possible[np.argmin(yp[possible])]
    xp=xp[start:];yp=np.maximum.accumulate(yp[start:])
    if len(xp)<20:return pose
    margin,inner,roll,edge=ROWS[1]
    row=both(margin)
    X,Y,Z=(pose[row]-home).T
    # A nearly horizontal middle return is set by the central incisor.
    near=-measured['lowerTooth']
    blend=ramp(.12,.52,abs(X)/(.5*m['width']))
    goal=-np.interp(Y,yp,xp)
    goal=goal*blend+(1-blend)*(-near+1.54)
    authority=ramp(1.02,.68,abs(X)/(.5*m['width']))
    opened=ramp(9.,22.,m['aperture'])
    delta=np.clip(goal-Z,-3.45-3.85*opened,1.66)
    delta=gaussian_filter1d(delta*authority,.526)*(.8+.24*opened)
    dy=-.51*opened*ramp(.09,.49,abs(X)/(.5*m['width']))*authority
    target=pose.copy()
    for r,depth in zip((margin,inner,roll,edge),(1.0,1.01,.76,.14)):
        ids=both(r)
        x=pose[ids,0]-home[0]
        target[ids,2]+=depth*np.interp(x,X,delta)
        target[ids,1]+=depth*np.interp(x,X,dy)
    return parent.carry(pose,target)

