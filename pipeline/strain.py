"""Pose-specific crease relief on a moving, camera-registered skin chart.

Each texel belongs to one fixed point on the skin. Separate broad moving
form from local creases before comparing expressions. Static pigmentation
and the microstructure of facial hair are handled in the neutral bake.
"""
import cv2
import numpy as np
from PIL import Image
from base import unit,ramp
from raster import read,raster,interp,sample
from articulation import normalised,pose_weights
from observations import SAMPLES
from commissure import solve,distance

ACTIONS=('gentle','full','laugh','stretch')
RECT=(.26,.345,.48,.48)
SIZE=1536
# One extra strip shares a sampler with smile relief. UV height .30 at the
# same density as the lower chart. Store moving pressure, never portrait RGB.
UPPER=('compress','anger','surprise','stretch')
UPPER_RECT=(.26,.295,.48,.30)
ROWS=round(SIZE*UPPER_RECT[3]/RECT[3])
# This strip spans the lower face in the same UV chart, at the same
# texel density. It is cropped vertically to keep one sampler under 4K.
HOLD=('neutral','closedSmile','compress','anger')
HOLD_RECT=(.26,.49,.48,.335)
HOLD_START=round(SIZE*(HOLD_RECT[1]-RECT[1])/RECT[3])
HOLD_ROWS=SIZE-HOLD_START
TINT_START=SIZE+ROWS+HOLD_ROWS
TINT_ROWS=4096-TINT_START
TINT_SCALE=370.
TINT_RECT=(*UPPER_RECT[:3],TINT_ROWS*RECT[3]/SIZE)


def manifest():
    return dict(file='strain.png',actions=list(ACTIONS),rect=list(RECT),size=SIZE,neutral=128,
                width=SIZE,height=TINT_START+TINT_ROWS,logScale=216,
                tint=dict(actions=list(UPPER),rect=list(TINT_RECT),row=TINT_START,height=TINT_ROWS,
                          scale=TINT_SCALE,opponent=[.76,-.24,-.56],gain=2.18),
                hold=dict(actions=list(HOLD),rect=list(HOLD_RECT),row=SIZE+ROWS,height=HOLD_ROWS),
                filament=dict(map='wrinkles.png',channel='R',minV=.58,neutral=128),
                upper=dict(actions=list(UPPER),rect=list(UPPER_RECT),row=SIZE,height=ROWS))


def bands(fit,key,upper=False):
    """Signed crease response at three physical scales with normal support."""
    record=fit.studies[key]
    M=np.asarray(record['matrix'] if upper else record.get('mouthMatrix',record['matrix']))
    pitch=1./np.linalg.norm(M[0])
    image=read(fit.d/record['source'])
    L=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype('f')
    log=np.log(L+24.)
    blur=lambda v,s:cv2.GaussianBlur(v,(0,0),max(.44,pitch*s))
    a,b,c,d,e=[blur(log,s) for s in (.135,.31,.89,2.52,5.3)]
    # Look for repeated, elongated valleys near the primary fold, even
    # when several weaker creases share a cheek. Reject isolated pores.
    dx,dy=(cv2.Sobel(b-d,cv2.CV_32F,i,1-i,scale=.125*pitch) for i in (1,0))
    xx,yy,xy=(blur(val,.87) for val in (dx*dx,dy*dy,dx*dy))
    line=np.hypot(xx-yy,2*xy)/(xx+yy+.00076)
    # A convergent normal field is additional evidence of a depression.
    # Work in image coordinates, resolving the red and green sign once.
    file=fit.d/('normal.png' if key=='neutral' else key+'-normal.png' if key in ('stretch','compress')
                else 'performance/'+key+'-normal.png')
    if file.exists():
        field=read(file).astype('f')/127.5-1.
        if field.shape[:2]!=a.shape:raise ValueError('Misaligned normal field '+str(file))
        slopes=blur(-field[:,:,:2],.35)
        div=sum(cv2.Sobel(slopes[:,:,i],cv2.CV_32F,1-i,i,scale=.125*pitch) for i in (0,1))
        shape=np.clip(div-blur(div,1.67),-.42,.42)
    else:shape=np.zeros_like(log)
    feature=(.46*(a-b)+.96*(b-c)+.84*(c-d)+.27*(d-e))
    fit_score=np.clip(7.5*shape*np.sign(feature),0,1)
    support=np.maximum(line,fit_score)
    band=feature*(.55+.45*support)+.081*shape
    return np.dstack((band,feature,line)),M


def coverage(p,m):
    """Avoid the wet opening and all occluding structures in a posed view."""
    x,y,z=p.T
    half=m['width']*.5
    u=(x-.5*(m['left']+m['right']))/half
    upper=np.interp(u,SAMPLES,m['lips'][0])
    lower=np.interp(u,SAMPLES,m['lips'][3])
    away=np.maximum(np.maximum(y-upper,lower-y),(abs(u)-1.)*half)
    outside=ramp(1.6,4.1,away)
    upper_pad=ramp(-10.,-26.,y)*ramp(12.,24.,abs(x))
    # Keep the nasal sill, orbital margins, mouth opening and the underside
    # of the chin outside the chart. The skin may slide over these borders.
    side=ramp(12.,23.,abs(x))
    below=ramp(1.1,8.,lower-y)
    orbit=ramp(-5.3,-10.9,y)
    outer=ramp(41.,49.,abs(x))*ramp(7.1,-.8,y)
    extent=np.maximum(orbit,outer)*ramp(65.,51.,abs(x))*ramp(-51.,-23.,z)
    boundary=ramp(38.,22.,lower-y)
    return outside*extent*boundary*np.maximum(side,below)


def project_actions(fit,mesh,rest,vi,lower,hold,upper,tint):
    """Reuse only observed, registered changes in pressure.

    Estimate activation from the skin's actual motion in the relevant part
    of the shared mesh. Opposite or unrelated movement gets zero transfer.
    No face pixels, motion deltas or pore patterns from the donor cast.
    """
    x,y,z=rest.T
    cheek=(abs(x)>20.)&(abs(x)<54.)&(y<-6.)&(y>-40.)&(z>-24.)
    chin=(abs(x)<28.)&(y<-53.)&(y>-85.)&(z>-23.)
    brow=(y>7.)&(y<36.)&(abs(x)<42.)&(z>-25.)
    bank=pose_weights()
    def displacement(key,where):
        indices=vi[where]
        move=sum(mesh.shapes[k][indices]*a for k,a in bank[key].items() if a and k in mesh.shapes)
        return np.asarray(move).ravel()
    def ratio(src,target,region):
        a,b=displacement(src,region),displacement(target,region)
        dot=float(a@b)
        den=float(a@a)
        if den<1.e-10 or dot<=0.:return 0.
        return round(float(min(1.,dot/den)*min(1.,dot/np.sqrt(den*(b@b)))),4)
    record={}
    def apply(group,names,pages,src,target,region,base=None):
        i,j=names.index(src),names.index(target)
        w=ratio(src,target,region)
        for page in pages:
            neutral=page[:,:,names.index(base)].astype('f') if base else 128.
            page[:,:,j]=np.rint(neutral+w*(page[:,:,i].astype('f')-neutral)).astype('B')
        record.setdefault(group,{})[target]=dict(source=src,weight=w,rest=base)
    for key in ('gentle','full','laugh'):
        apply('smile',ACTIONS,[lower],'stretch',key,cheek)
    apply('hold',HOLD,[hold],'compress','anger',chin,'neutral')
    # A closed smile also draws on the gentle channel of the smile chart.
    hold[:,:,HOLD.index('closedSmile')]=hold[:,:,HOLD.index('neutral')]
    record['hold']['closedSmile']=dict(source='neutral',weight=1.,rest=None)
    for src,key in [('compress','anger'),('stretch','surprise')]:
        apply('upper',UPPER,[upper,tint],src,key,brow)
    return dict(observed=sorted(fit.studies),projected=record)


def atlas(fit,mesh,out):
    pos,uv,n,t,hand,f,vi=mesh.frame()
    offset=np.array(RECT[:2])
    scale=np.array(RECT[2:])
    loc=(np.c_[uv[:,0],1.-uv[:,1]]-offset)/scale*SIZE-.5
    q,b,_=raster(np.c_[loc,np.ones(len(loc))],f,SIZE)
    ok=q>=0
    hit,bar=q[ok],b[ok]
    rest=normalised(fit,pos).astype('f')
    sampled=lambda v:interp(v.astype('f'),f,hit,bar)
    neutral=sampled(rest)
    from orbital_landmarks import pigment as protected
    gate=coverage(neutral,fit.studies['neutral']['mouth'])*(1.-protected(fit,'neutral',neutral))
    edge=np.minimum.reduce(np.where(ok)+tuple(SIZE-1-a for a in np.where(ok)))
    gate*=ramp(3,38,edge)
    gate*=ramp(.03,.46,sampled(n)[:,2])
    valid=gate>.001
    hit=hit[valid]
    bar=bar[valid]
    gate=gate[valid]
    neutral=neutral[valid]
    dest=np.zeros_like(ok)
    dest[ok]=valid
    def observe(key,shape,point):
        from jaw_visibility import Jaw
        fields,M=bands(fit,key)
        inv=np.linalg.inv(M[:2]).astype('f')
        orbital=np.asarray(fit.studies[key]['matrix'],dtype='f')
        above=np.linalg.inv(orbital[:2])
        def to_px(p):
            # The oral registration follows the jaw. Applying its vertical
            # shift to the eye duplicates landmarks in wide-open poses.
            lid=(p[:,:2]-orbital[2])@above
            lip=(p[:,:2]-M[2].astype('f'))@inv
            return lid+(lip-lid)*ramp(-17.,-37.,p[:,1:2])
        _,_,depth=raster(np.c_[to_px(shape),shape[:,2]],f,fields.shape[1],fields.shape[0])
        coords=to_px(point)
        visible=ramp(2.2,.36,sample(depth,coords)-point[:,2])
        # A visible model point can sample the neck or the background
        # in a different pose. The last strong band in bands() is 2.52 mm.
        visible*=Jaw(fit.studies[key]).photographed(coords,2.52)
        return sample(fields,coords,cv2.INTER_CUBIC),visible
    from relief_fit import Pigment
    pigment=Pigment(out/'skin.jpg',uv,f)
    base,visible=observe('neutral',rest,neutral)
    gate*=visible
    result=np.full((SIZE,SIZE,4),128,'B')
    extra=np.full_like(result,128)
    from character_fit import value
    gain=value(fit,'softTissue.creaseGain',1.)
    from socket_material import Motion
    eyelids=Motion(mesh,out) if getattr(fit,'eyeTraces',None) else None
    compact=fit.identity.get('captureMode')=='compact'
    for j,key in enumerate(ACTIONS+HOLD):
        if compact and key not in fit.studies:continue
        w=pose_weights()[key]
        if key=='neutral':
            active,seen,p,current=base,visible,neutral,rest
        else:
            current=rest+sum(d[vi].astype('f')*float(100*w[k]) for k,d in mesh.shapes.items() if w.get(k))
            p=sampled(current)
            active,seen=observe(key,current,p)
        m=fit.studies[key]['mouth']
        weight=gate*seen*coverage(p,m)
        x,y,z=p.T
        signed,trace,contrast,spread=distance(solve(fit,key),p,details=True)
        arc=trace*np.exp(-(signed/2.57)**2)
        # Couple narrow valleys to their measured profiles without drawing
        # a constant-width stripe in a region with changing curvature.
        near=np.exp(-(signed/8.9)**2)
        mask=np.maximum(active[:,2],ramp(.05,.24,abs(active[:,1])))
        eye=ramp(-29.,-13.,y)
        broad=active[:,0]-.36*np.clip(base[:,0],-.124,.116)
        contrast_gain=.93+.32*mask+.21*eye
        shade=broad*contrast_gain
        # The primary sulcus is partly occluded by its own raised cheek.
        # Account for the existing soft-tissue deformation and its shadow.
        valley=np.exp(-(signed/(.51+spread*.91))**2)
        contact=trace*contrast*(.58*valley+.28*np.exp(-(signed/1.82)**2))
        shade=shade*(1.-.41*arc)-.51*contact
        shade*=.78+.22*np.maximum(near,mask)
        if key in HOLD:
            # Keep the second chart away from its upper border and the
            # moving lower lid which has its own expression observations.
            weight*=ramp(HOLD_START+4,HOLD_START+36,np.where(dest)[0])
            weight*=ramp(-16.,-27.,y)
            if key=='neutral':
                # Remaining contrast at rest. High coherence rejects
                # stubble and isolated pores. A resting crease can exist
                # without any smile. Release it when the skin stretches.
                support=ramp(.34,.81,active[:,2])*ramp(.027,.12,abs(active[:,1]))
                outer=ramp(20.,36.,abs(x))
                shade=active[:,0]*support*(.27+.54*outer)
            elif key in ('compress','anger'):
                # The chin visibly bunches between the mental crease
                # and the mandible even with no opening of the mouth.
                lower=np.interp((x-m['left'])*2/m['width']-1.,SAMPLES,m['lips'][3])
                chin=ramp(4.5,12.,lower-y)*ramp(27.,12.,abs(x))
                shade*=1.+.58*chin
        # Remove the part of the resting line already present in the
        # sampled albedo. A shifted valley and its bright shoulder may
        # otherwise cancel the relief as the cheek rolls over the groove.
        tone,reliable=pigment.project(current,p)
        focus=ramp(13.,24.,abs(x))*ramp(-12.,-28.,y)
        if key=='neutral':
            shade-=np.clip(tone*.83,-.33,.16)*reliable*focus
        else:
            main=np.exp(-(signed/6.92)**2)*trace
            recovery=.28*np.clip(base[:,0],-.124,.116)*(1.-.41*arc)
            shade+=(recovery-tone*.82)*reliable*focus*np.maximum(main,.74*mask)
        if key!='neutral':
            from relief_fit import correct_profile
            shade=correct_profile(fit,key,shade,pigment.log,p,solve(fit,key),weight)
        if eyelids and key in ACTIONS:
            profile,trust=eyelids.measure(fit,key,current,p)
            shade+=trust*(profile-shade)
        # Half code range spans a log unit. The sign of a depression is
        # negative. Positive shoulders contribute moving directional relief.
        output=result if key in ACTIONS else extra
        output[dest,j%4]=np.rint(128+216.*gain*weight*np.clip(shade,-.579,.29)).clip(1,254).astype('B')
    if eyelids:
        import orbital_folds,json
        notes=orbital_folds.fill(fit,mesh,result,np.asarray(RECT),ACTIONS,gain)
        if notes:(fit.cache/'orbital-folds.json').write_text(json.dumps(notes,indent=2)+'\n')
    import smile_turn,json
    turn={} if compact else smile_turn.apply(fit,mesh,result)
    (fit.cache/'smile-turn.json').write_text(json.dumps(turn,indent=2)+'\n')
    upper,tint=upper_atlas(fit,mesh,rest,uv,n,f,vi,gain,out)
    layout=manifest()
    if compact:
        layout['compact']=project_actions(fit,mesh,rest,vi,result,extra,upper,tint)
    Image.fromarray(np.vstack([result,upper,extra[HOLD_START:],tint])).save(out/'strain.png',compress_level=2)
    if turn:layout['turn']=smile_turn.TURN
    return layout


def orbital_mask(fit,key,p):
    """Use observed eye and brow contours to keep pigment off the crease map.

    Reject hairs, the aperture and adjacent pixels in *both* states.
    The pressure plate for a closed eye has a different boundary from
    the one for the same eye when smiling. All distances below are in mm.
    """
    from orbital import X
    from closure import lash_edge
    from brow import BROW,LOW
    x,y,z=p.T
    result=np.zeros(len(p),'f')
    pose=fit.studies[key]
    closed=key in ('blink','compress')
    photo=read(fit.d/pose['source']) if closed else None
    marks=np.asarray(pose['landmarks'])
    span=fit.cfg.get('pupilSpanMm',62.5)*.5
    for side,sign in [('Right',-1),('Left',1)]:
        use=x*sign>=0
        u=x[use]*sign
        v=y[use]
        if closed:
            sx=span+np.linspace(-16.,16.,145)
            edge,score=lash_edge(pose,photo,sx,sign)
            d=v-np.interp(u,sx,edge)
            safe=np.maximum(ramp(1.63,3.54,d),ramp(-2.51,-4.72,d))
        else:
            top,bot=(np.interp(u-span,X,a) for a in fit.eyeTraces[key,side][0])
            safe=np.maximum(ramp(1.85,3.86,v-top),ramp(1.27,3.13,bot-v))
        safe=1.-ramp(17.9,12.4,abs(u-span))*(1.-safe)
        # Brow bounds come from the particular pose, including its
        # asymmetric lift. Exclude the filament-bearing strip itself.
        ix=slice(0,5) if sign<0 else slice(5,10)
        pair=.5*(marks[BROW][ix]+marks[LOW][ix])
        samples=pair[:,0]*sign
        order=np.argsort(samples)
        near=np.interp(u,samples[order],pair[order,1])
        edge=np.maximum(samples.min()-u,u-samples.max())
        brow=ramp(1.8,-1.7,edge)*ramp(6.6,2.,abs(v-near))
        result[use]=safe*(1.-.94*brow)
    return result


def relief_evidence(fit,key):
    """Measure crease contrast in undistorted camera space before UV warping.

    Weak and strong folds can have equally good directional support.
    Use RMS log contrast in mm-sized regions to bound the maximum response.
    No demographic descriptors enter the calculation.
    """
    s=fit.studies[key]
    M=np.asarray(s['matrix'])
    pitch=6.
    transform=M.T*np.array([[pitch],[-pitch]])
    transform[:,2]+=[420.,330.]
    p=read(fit.d/s['source'])
    L=cv2.warpAffine(cv2.cvtColor(p,cv2.COLOR_RGB2GRAY),transform,(840,510),flags=cv2.INTER_CUBIC)
    gray=np.log(L.astype('f')+24.)
    z=cv2.GaussianBlur(gray,(0,0),pitch*.29)-cv2.GaussianBlur(gray,(0,0),pitch*1.63)
    y=(330.-np.arange(510)[:,None])/pitch
    x=(np.arange(840)-420.)/pitch
    a=abs(x)
    eyes=(a>21.)&(a<46.)&(y<-6.8)&(y>-23.)
    temple=(a>43.)&(a<56.)&(y>-19.)&(y<-4.3)
    areas=dict(bridge=(a<12.)&(y>4.)&(y<25.),
               lowerLeft=eyes&(x>0),lowerRight=eyes&(x<0),
               outerLeft=temple&(x>0),outerRight=temple&(x<0),
               forehead=(a<32.)&(y>24.)&(y<51.))
    return {k:round(float(np.sqrt(np.mean(np.minimum(z[where]**2,.34**2)))),5)
            for k,where in areas.items()}


def upper_atlas(fit,mesh,rest,uv,n,f,vi,gain,out):
    """Capture upper-face motion on a shared strip in the skin chart.

    The compress study is compared against a blink for the mobile lid,
    and against neutral elsewhere. This avoids reprinting open-eye
    shading on closed skin. Surprise can relax a resting glabellar line.
    """
    rect=np.asarray(UPPER_RECT)
    loc=(np.c_[uv[:,0],1.-uv[:,1]]-rect[:2])/rect[2:]*[SIZE,ROWS]-.5
    q,b,_=raster(np.c_[loc,np.ones(len(loc))],f,SIZE,ROWS)
    iy,ix=np.where(q>=0)
    hit,bar=q[iy,ix],b[iy,ix]
    sampled=lambda v:interp(v.astype('f'),f,hit,bar)
    neutral=sampled(rest)
    x,y,z=neutral.T
    edge=np.minimum.reduce((iy,ix,ROWS-1-iy,SIZE-1-ix))
    confidence=ramp(4,36,edge)*ramp(.06,.48,sampled(n)[:,2])
    confidence*=ramp(-46.,-20.,z)*ramp(64.,51.,abs(x))*ramp(-29.,-16.,y)*ramp(67.,53.,y)
    valid=confidence>.001
    iy,ix,hit,bar,confidence=[a[valid] for a in (iy,ix,hit,bar,confidence)]
    x,y,z=neutral[valid].T
    from orbital_landmarks import pigment as protected
    confidence*=1.-protected(fit,'neutral',neutral[valid])
    from brow_relief import Exposure
    meter=Exposure(mesh,out)
    tint=np.full((TINT_ROWS,SIZE,4),128,'B')
    def observe(key):
        weights=pose_weights()[key]
        shape=rest.copy()
        for k,w in weights.items():
            if w and k in mesh.shapes:shape+=mesh.shapes[k][vi]*(w*100)
        p=sampled(shape)
        fields,M=bands(fit,key,upper=True)
        to_px=lambda v:(v[:,:2]-M[2])@np.linalg.inv(M[:2])
        _,_,depth=raster(np.c_[to_px(shape),shape[:,2]],f,fields.shape[1],fields.shape[0])
        coords=to_px(p)
        seen=ramp(2.1,.38,sample(depth,coords)-p[:,2])
        colour=meter.measure(fit,key,shape,p) if key in UPPER else None
        return sample(fields,coords,cv2.INTER_CUBIC),seen*orbital_mask(fit,key,p),colour
    photo,seen,_=observe('neutral')
    shut,closed,_=observe('blink')
    result=np.full((ROWS,SIZE,4),128,'B')
    nose=ramp(20.,9.,abs(x))
    eyelid=ramp(13.,20.,abs(x))*ramp(12.,2.,y)*ramp(-20.,-12.,y)
    bridge=nose*ramp(-27.,-12.,y)*ramp(34.,16.,y)
    temple=ramp(33.,46.,abs(x))*ramp(17.,8.,y)
    under=ramp(-1.,-9.,y)*ramp(7.,23.,abs(x))
    orbital=np.maximum(temple,under)
    forehead=ramp(6.,21.,y)
    report={}
    for j,key in enumerate(UPPER):
        if fit.identity.get('captureMode')=='compact' and key not in fit.studies:continue
        evidence=report[key]=relief_evidence(fit,key)
        obs,visible,colour=observe(key)
        amount=eyelid if key=='compress' else 0.
        weight=confidence*visible*((1.-amount)*seen+amount*closed)
        base=photo[:,0]*(1.-amount)+amount*shut[:,0]
        if key in ('compress','anger'):
            area=np.maximum.reduce((orbital,bridge,.81*forehead))
            soft=.48 if key=='compress' else .5
            strength=lambda region:np.where(x>0,evidence[region+'Left'],evidence[region+'Right'])
            # A single isolated crease should have less relief than a
            # family of deeply folded rolls. Use separate temporal and
            # central estimates on each side.
            outer=ramp(34.,47.,abs(x))
            score=(1.-outer)*strength('lower')+outer*strength('outer')
            eye=(.81+.72*ramp(.047,.096,score)) if key=='compress' else (.31+1.29*ramp(.059,.088,score))
            center=(1.09+.18*ramp(.069,.114,evidence['bridge'])) if key=='compress' else 1.14
            lift=eye+(center-eye)*ramp(22.,11.,abs(x))
            lift=lift+(1.14-lift)*ramp(14.,27.,y)
        else:
            area=np.maximum(forehead,bridge)
            soft=1.16
            lift=1.23
        # Reconstruct a signed change of local contrast. Give coherent
        # short furrows more support than isolated highlights or pores.
        delta=obs[:,0]-soft*np.clip(base,-.216,.164)
        shade=delta*area*lift*(.91+.26*obs[:,2])
        # Do not let a single dark contour create a carved black line.
        limit=.43-.16*orbital
        if key in ('compress','anger'):limit+=.27*orbital*ramp(.064,.098,score)
        # At the brow use measured attenuation on the actual posing
        # material. Chroma has its own strip, with zero at code 128.
        blend=ramp(17.,27.,y)*ramp(5.,46.,TINT_ROWS-iy)
        shade=shade+(colour[:,0]-shade)*blend
        tone=TINT_SCALE*gain*weight*blend*np.clip(colour[:,1],-.317,.317)
        assign=iy<TINT_ROWS
        tint[iy[assign],ix[assign],j]=np.rint(128+tone[assign]).clip(1,254).astype('B')
        shade=limit*np.tanh(shade/limit)
        result[iy,ix,j]=np.rint(128+216.*gain*weight*np.clip(shade,-.565,.39)).clip(1,254).astype('B')
    import json
    (fit.cache/'upper-relief.json').write_text(json.dumps(report,indent=2))
    return result,tint

