"""Inverse-fit the two visible eyelid contours around a fixed spherical globe.
Axes are model mm, relative to each optical centre. The iris never follows a lid.
"""
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import dijkstra
from base import triangles,ramp
from raster import raster

# Ordered medial to lateral in each eye's own horizontal coordinate.
RINGS=(
    ([133,173,157,158,159,160,161,246,33],[133,155,154,153,145,144,163,7,33],468),
    ([362,398,384,385,386,387,388,466,263],[362,382,381,380,374,373,390,249,263],473))
X=np.linspace(-12.,12.,49)

def observed(fit,key,sign):
    upper,lower,pupil=RINGS[int(sign>0)]
    source=fit.studies[key]['landmarks']
    neutral=fit.studies['neutral']['landmarks']
    origin=neutral[pupil]
    def contour(ids):
        x,y=(source[ids]-origin).T
        ix=np.argsort(x*sign)
        return gaussian_filter1d(np.interp(X,x[ix]*sign,y[ix]),1.5)
    return np.array([contour(upper),contour(lower)])

def surface(p,t):
    pix=p*[12.,-12.,1]+[204.,154.,0.]
    return raster(pix,t,408,308)[2]

def visible(p,t,depth,sign):
    face=surface(p,t)
    mask=depth>face
    ix=(204+12*sign*X).round().astype(int)
    dom=mask[:,ix]
    use=dom.sum(0)>6
    if use.sum()<10:return
    top=154.-dom.argmax(0)
    bottom=dom[::-1].argmax(0)-153.
    return np.array([np.interp(X,X[use],y[use]/12) for y in (top,bottom)])

def fit_motion(fit,mesh,center,radius,inner,neighbors,lod):
    from anatomy import eye_geometry
    from articulation import pose_weights
    sign=1 if center[0]>0 else -1
    side='Left' if sign==1 else 'Right'
    eye=next(g for g in eye_geometry(fit,{'EyeLeft':None,'EyeRight':None},lod) if g.name=='Eye'+side)
    baseline=(mesh.v-center)*100.
    near=np.all(abs(baseline)<[34,31,38],axis=1)
    t=triangles(mesh.f)
    t=t[near[t].all(1)]
    depth=surface((eye.v-center)*100.,eye.f)
    rest=visible(baseline,t,depth,sign)
    if rest is None:return
    # The render tells us the visible boundary. Transport the thickness
    # immediately behind it to avoid an overtaking fold in a closed blink.
    layer=dijkstra(neighbors,directed=False,unweighted=True,indices=inner,min_only=True,limit=28)
    if lod:layer*=2
    ix=np.flatnonzero(near&(layer<28))
    x,y,z=baseline[ix].T
    local=x*sign
    mid=np.interp(local,X,rest.mean(0))
    gate=ramp(15.5,9.78,abs(local))*ramp(-1.5,6.6,z)*ramp(16.,6.,abs(y-mid))*ramp(26.,5.,layer[ix])
    half=np.interp(local,X,(rest[0]-rest[1])*.5)
    upper=ramp(-.67,.67,(y-mid)/np.clip(half,1.35,4.2))
    directions=[upper,1.-upper]
    def adjust(pos,desired,cap):
        v=pos.copy()
        for _ in range(3):
            current=visible(v,t,depth,sign)
            if current is None:break
            residual=gaussian_filter1d(desired-current,3.8,axis=1)
            shift=sum(np.interp(local,X,q)*w for q,w in zip(residual,directions))
            lift=np.clip(.77*shift*gate,-cap,cap)
            # Slide over the anterior cap. Retain the separation between
            # consecutive rings and the relative height of the lash roots.
            x0,y0,z0=v[ix].T
            dz=(y0**2-(y0+lift)**2)/np.maximum(2*z0,13.)
            v[ix,1]+=lift
            v[ix,2]+=np.clip(dz,-1.26,1.35)*ramp(2.,9.,z0)
        return v
    from canthus import contours
    evidence={}
    def trace(key):
        if not hasattr(fit,'eyeTraces'):fit.eyeTraces={}
        cache=(key,side)
        if cache not in fit.eyeTraces:
            fit.eyeTraces[cache]=contours(fit,key,sign,observed(fit,key,sign),X)
        contour,evidence[key]=fit.eyeTraces[cache]
        return contour
    raw=trace('neutral')
    # The landmark curve includes a little of the lash line. Blend it
    # with the skin mask and retain a narrow strip for the tear meniscus.
    bias=np.array([[-.23],[-.042]])
    target=rest+np.clip((raw+bias-rest)*.968,-2.26,2.14)
    v=adjust(baseline,target,1.22)
    delta=(v-baseline)*.01
    mesh.v+=delta
    blink=mesh.shapes['eyeBlink'+side]
    blink-=delta
    closed=observed(fit,'blink',sign) if 'blink' in fit.studies else None
    if closed is not None:
        midline=closed.mean(0)
        off=np.interp(local,X,midline)-(-3.2+1.4*np.minimum(1.47,(local/(100*radius[0]))**2))
        rise=gate*.47*np.clip(off,-1.1,1.1)
        blink[ix,1]+=.01*rise
        blink[ix,2]+=.0022*rise
    # Remove the common carry from cheek actions. A lower lid can ride
    # the malar pad without lifting the hood, brow, or the entire socket.
    for key in ('mouthSmile'+side,'cheekSquint'+side,'eyeSquint'+side):
        amount=.22 if key.startswith('eye') else .71
        mesh.shapes[key][ix,1]*=1.-amount*gate*(.64+.36*upper)
    basis=visible(v,t,depth,sign)
    if basis is None:return
    report={}
    for key in ('neutral','closedSmile','gentle','full','laugh','stretch','anger','surprise'):
        if key not in fit.studies:continue
        w=pose_weights()[key]
        rawshape=v+sum(100.*a*mesh.shapes[k] for k,a in w.items() if k in mesh.shapes)
        before=visible(rawshape,t,depth,sign)
        if before is None:continue
        ref=trace(key)
        aim=basis+np.clip(ref-raw+.54*(raw+bias-basis),-3.15,3.15)
        # At a smile, account for the narrow wet margin separating the
        # iris and lower roll, even when the lower arc is compressed.
        compression=np.clip(np.mean(ref[1,10:39]-raw[1,10:39]),0.,1.4)
        aim[1]+=.15*compression*ramp(12.5,6.8,abs(X))
        pose_name='__lid_'+key
        if key!='neutral':
            updated=adjust(rawshape,aim,1.48)
            if pose_name not in mesh.shapes:mesh.shapes[pose_name]=np.zeros_like(mesh.v)
            mesh.shapes[pose_name]+=(updated-rawshape)*.01
        else:updated=rawshape
        after=visible(updated,t,depth,sign)
        if after is None:continue
        report[key]={k:np.round(q[:,::4],3).tolist() for k,q in (
           ('reference',ref),('before',rest if key=='neutral' else before),('fitted',after))}
    if not lod:
        import json
        (fit.cache/('lid-'+side+'.json')).write_text(json.dumps(report,indent=2))
        (fit.cache/('lid-trace-'+side+'.json')).write_text(json.dumps(evidence,indent=2))
        if not hasattr(fit,'lid_report'):fit.lid_report={}
        fit.lid_report[side]=report


def measured(fit,mesh):
    """Balance each margin before the common pose keys are split."""
    from anatomy import eye_geometry
    eyes={g.name:g for g in eye_geometry(fit,{'EyeLeft':None,'EyeRight':None},0)}
    for center,_,_ in fit.eyes:
        sign=1 if center[0]>0 else -1
        side='Left' if sign==1 else 'Right'
        report=fit.lid_report.get(side,{})
        eye=eyes['Eye'+side]
        depth=surface((eye.v-center)*100.,eye.f)
        baseline=(mesh.v-center)*100.
        near=np.all(abs(baseline)<[34,31,38],axis=1)
        t=triangles(mesh.f)
        t=t[near[t].all(1)]
        from palpebral import chart
        lid=next(eye[2] for eye in fit.eyes if np.sign(eye[0][0])==sign)
        rings=chart(mesh,lid,center,0)
        refine_aperture(fit,mesh,center,side,rings,sign,baseline,t,depth)
        from canthus_fit import fit_side
        fit_side(fit,mesh,center,side,rings,sign,t,depth)
        from orbital_balance import balance
        adjusted=balance(fit,mesh,center,side,rings,sign,t,depth)
        if adjusted:report['neutral']['profileBalance']=adjusted
        from lid_return import release
        seating=release(mesh,center,side,rings)
        if seating:report['neutral']['lining']=seating


def drape(fit,mesh):
    """Fit the lid over the final cheek, then measure the finished contact."""
    import json
    from anatomy import eye_geometry
    from articulation import pose_weights
    from palpebral import chart
    from lid_slide import correct
    from lid_return import release
    eyes={g.name:g for g in eye_geometry(fit,{'EyeLeft':None,'EyeRight':None},0)}
    bank=pose_weights()
    for center,_,rim in fit.eyes:
        sign=1 if center[0]>0 else -1
        side='Left' if sign==1 else 'Right'
        report=fit.lid_report.get(side,{})
        if 'neutral' not in report:continue
        rings=chart(mesh,rim,center,0)
        data=correct(fit,mesh,center,side,rings)
        if data:
            report['neutral']['drape']=data
            seating=release(mesh,center,side,rings)
            if seating:report['neutral']['lining']=seating
        eye=eyes['Eye'+side]
        depth=surface((eye.v-center)*100.,eye.f)
        t=triangles(mesh.f)
        baseline=(mesh.v-center)*100.
        for label,record in report.items():
            w=bank[label]
            pos=baseline+sum(100.*a*mesh.shapes[k] for k,a in w.items() if k in mesh.shapes)
            after=visible(pos,t,depth,sign)
            if after is None:continue
            record['fitted']=np.round(after[:,::4],3).tolist()
        (fit.cache/('lid-'+side+'.json')).write_text(json.dumps(report,indent=2))



def fair_temple(fit,mesh):
    """Relax the shelf left in the skin beside the outer canthus.

    The aperture, profile and drape passes each seat the temporal lid deeper
    against the globe. Where the eye lies forward of the cheek their sum can
    end in a groove on the temple. Diffuse only the skin outside the lid
    margin, measured from the margin itself: the canthus of a wide eye can
    reach past any fixed abscissa, and moving either rim would open the
    closed lids. Every pose carries the same offset.
    """
    strength=float(np.clip(fit.cfg.get('temporalFairing',0.),0.,1.))
    if not strength:return
    from conform import neighbor
    from palpebral import chart
    from scipy.spatial import cKDTree
    W=neighbor(len(mesh.v),mesh.f)
    report={}
    for center,_,rim in fit.eyes:
        sign=1 if center[0]>0 else -1
        x,y,z=((mesh.v-center)*[100.*sign,100.,100.]).T
        # Row 0 seals the closed lids and the lashes root near row 6.
        rings=chart(mesh,rim,center,0)[:7]
        outside=ramp(.6,2.4,100.*cKDTree(mesh.v[rings[6]]).query(mesh.v)[0])
        outside[rings.ravel()]=0.
        where=ramp(12.6,16.6,x)*ramp(34.,24.,x)*ramp(15.5,7.,abs(y+.5))*ramp(-16.,-9.,z)*outside
        v=mesh.v.copy()
        for _ in range(90):
            v+=(.6*strength*where)[:,None]*(W@v-v)
        move=np.linalg.norm(v-mesh.v,axis=1)
        mesh.v[:]=v
        report['Left' if sign>0 else 'Right']=round(float(move.max()*100.),3)
    print(fit.d.name,'temporal fairing (mm)',report)


def separate_lids(mesh):
    """Split only after both sides have contributed their volume pass.

    A unilateral blink releases the store of compression on that side.
    In a bilateral pose the sum reproduces the fitted surface exactly.
    """
    left=ramp(-.032,.032,mesh.v[:,0])[:,None]
    for key in list(mesh.shapes):
        if not key.startswith('__lid_'):continue
        joint=mesh.shapes.pop(key)
        mesh.shapes[key+'Left']=joint*left
        mesh.shapes[key+'Right']=joint*(1.-left)


def refine_aperture(fit,mesh,center,side,rings,sign,baseline,t,depth):
    """Match the visible aperture after lid conditioning and hood volume.

    The blink solver attenuates isolated widening for stability. Re-project
    each pose after it has done so. Move both surfaces of the upper tarsus
    together and retain the same deformation at every point of the lower rim.
    A full blink releases this correction through the sided pose driver.
    """
    from articulation import pose_weights
    bank=pose_weights()
    n,m=rings.shape
    d=m/28.
    layer=2.*np.arange(n)[:,None]/d
    u=np.arange(m)[None,:]/d
    x=sign*baseline[rings,0]
    attach=ramp(.6,3.8,u)*ramp(12.45,9.7,u)*ramp(20.,7.,layer)
    attach*=ramp(8.35,4.35,abs(x))
    report=fit.lid_report.get(side,{})
    for key,record in report.items():
        channel='__lid_'+key
        if channel not in mesh.shapes:continue
        w=bank[key]
        weight=w.get(channel,0.)
        if weight<.65:continue
        pos=baseline+sum(100.*a*mesh.shapes[k] for k,a in w.items() if k in mesh.shapes)
        before=visible(pos,t,depth,sign)
        if before is None:continue
        source=fit.eyeTraces[key,side][0]
        # The lower tear line and lashes partly cover the geometric opening.
        # Fit opening height independently of drift of the source pupil.
        span=source[0]-source[1]
        record['afterSeal']=np.round(before[:,::4],3).tolist()
        for iteration in range(2):
            current=before if not iteration else visible(pos,t,depth,sign)
            if current is None:break
            residual=gaussian_filter1d(span-current[0]+current[1],4.)
            shift=np.interp(x,X,residual)
            rise=attach*np.clip(.78*shift,-.42,.84)
            local=pos[rings]
            z=local[:,:,2]
            # Follow the outer globe, fading the depth change into the brow.
            travel=-rise*(local[:,:,1]+.5*rise)/np.maximum(z,9.)*ramp(18.,4.,layer)
            delta=np.stack((rise*0,rise,travel),axis=-1)
            pos[rings]+=delta
            mesh.shapes[channel][rings]+=delta*(.01/weight)

