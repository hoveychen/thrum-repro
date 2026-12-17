"""Estimate the free edge of a close or medium beard from two exposures.

The face landmark is a prior for the jaw, not the end of the fibres. Use
texture extending *below* that prior only when the portrait and registered
front show a coherent transition to a smoother surface. No new roots are
created by these measurements. Coordinates are in the fitted eye frame.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import ramp,unit
from beard_signal import PITCH
from portrait_contour import JAW
from raster import read,sample

BORDER=[172,136,*JAW,365,397]
STEP=.25


def edge(rgb,points,origin,axes,x,span):
    """Trace the fall in fine contrast in a strip following the jaw.

    Use a local log signal. The change in tone is unsigned since the hair
    can be lighter or darker than skin. A shadow without a corresponding
    fall in fine texture provides no support.
    """
    marks=(points[BORDER]-origin)@np.linalg.inv(axes)
    if not (np.diff(marks[:,0])>0.).all():return
    jaw=np.interp(x,*marks.T)
    travel=np.arange(-span/3.,span/2.,STEP)
    query=np.stack(np.broadcast_arrays(x[:,None],jaw[:,None]+travel),2)@axes+origin
    photo=sample(rgb,query)
    gray=cv2.cvtColor(photo,cv2.COLOR_RGB2GRAY).astype('f')
    def blur(a,w,h):
        return cv2.GaussianBlur(a,(0,0),sigmaX=h/STEP,sigmaY=w/STEP)
    signal=np.log(20.+gray)
    # A single large step also produces a high-pass residual. Test both
    # flanks across the fall and keep only repeated light and dark ridges.
    # Axis 0 follows the curved jaw, axis 1 runs down from that curve.
    fine=signal-blur(signal,.65,.65)
    pad=np.pad(signal,((2,2),(0,0)),mode='edge')
    left,right=pad[:-4],pad[4:]
    dark=np.maximum(0.,np.minimum(left,right)-signal)
    light=np.maximum(0.,signal-np.maximum(left,right))
    repeated=np.minimum(blur(dark,1.6,1.8),blur(light,1.6,1.8))
    # Only the matched energy in the two polarities counts.
    noise=np.minimum(blur(abs(fine),1.6,1.8),2.*repeated)
    mean=blur(signal,1.2,1.6)
    # Integrate each side at a displacement of about one short hair.
    n=round(4./STEP)
    before=noise[:,:-2*n]
    after=noise[:,2*n:]
    drop=np.maximum(0.,before-after)
    tone=abs(mean[:,2*n:]-mean[:,:-2*n])
    search=travel[n:-n]
    prior=ramp(-3.,2.,search)*ramp(span*.40,span*.28,search)
    valid=np.all((query>1.)&(query<np.array(rgb.shape[1::-1])-2.),axis=2)
    valid=valid[:,:-2*n]&valid[:,2*n:]&(x[:,None]>=marks[0,0])&(x[:,None]<=marks[-1,0])
    score=drop*(1.+np.minimum(1.,tone))*prior*valid
    i,j=np.arange(len(x)),score.argmax(1)
    # Low, repeatable contrast is still meaningful for pale fibres.
    confidence=ramp(.015,.06,drop[i,j])*ramp(.15,.55,drop[i,j]/(.01+before[i,j]))
    confidence*=valid[i,j]*(score[i,j]>0)
    return jaw,search[j],confidence


def combine(x,observations,dense,span):
    """Reject unsupported, disjoint or contradictory edges before smoothing."""
    (jaw,a,ca),(_,b,cb)=observations
    if (len(x)<2 or not np.allclose(np.diff(x),STEP) or
            any(np.shape(v)!=x.shape or not np.isfinite(v).all() for v in (jaw,a,ca,b,cb,dense))):
        return
    delta=.5*(a+b)
    weight=np.minimum(ca,cb)*ramp(span*.11,span*.035,abs(a-b))
    weight*=ramp(.1,.55,dense)*ramp(2.,5.,delta)
    # A few isolated strong pixels must never pull out a tuft. Smooth only
    # inside continuous supported patches and taper the ends of each patch.
    width=3./STEP
    def blur(v):return gaussian_filter1d(v,width,mode='constant')
    cover=blur(weight)
    peak=blur(weight*delta)/np.maximum(1.e-6,cover)
    valid=ramp(.12,.55,cover)*ramp(.04,.4,dense)
    if not np.any(valid>.5):return
    return jaw,peak,valid


def contour(fit,data):
    from portrait_anchor import compare
    from portrait_pigment import measurements
    from beard_surface import length_support
    if length_support(data,data['zones']['chin'])<=0.:return
    if not (fit.d/'concept.points.json').is_file():return
    span=fit.cfg.get('pupilSpanMm',62.5)
    a,b=[measurements(fit.d,k) for k in ('concept','front')]
    if compare(a,b,span) is None:return
    x=np.arange(-span,span+STEP,STEP)
    v=(a[473]-a[468])/span
    cameras=[('front',b,fit.center,np.eye(2)*fit.scale*.01),
             ('concept',a,a[[473,468]].mean(0),np.stack([v,v[::-1]*[-1.,1.]]))]
    views=[]
    for stem,p,c,axes in cameras:
        observed=edge(read(fit.d/(stem+'.png')),p,c,axes,x,span)
        if observed is None:return
        views.append(observed)
    # Require positive dense-growth evidence independently of the outline.
    # Do not let a dark background, long scalp hair or a drawn neckline
    # change the length of a small patch of stubble.
    h=views[0][0][:,None]-np.arange(3.,16.)
    xy=np.stack(np.broadcast_arrays(x[:,None],h),2)*(fit.scale*.01)+fit.center
    screen=(xy-data['origin'])@np.linalg.inv(data['axes'])
    dense=sample(data['length']*data['weight'],screen).mean(1)
    result=combine(x,views,dense,span)
    if result is None:return
    return x,*result


def side_limits(fit,span):
    """Local profile bounds in the camera frame, before normal-flow warping.

    Where a column continues down the neck there is no silhouette constraint.
    Require a connected subject with a reliable *lower* edge in the frame.
    """
    from cameras import project
    from fit_capture import calibration
    from skincam import silhouette
    if not fit.identity:return {}
    z=np.arange(-span,span*.7,STEP)
    jaw=(fit.eye_y-fit.v[747,1])*100.
    y=np.arange(jaw-.5*span,jaw+.5*span,STEP)
    zz,yy=np.meshgrid(z,y)
    pos=np.stack([zz*0.,-yy,zz],2)*.01+[0.,fit.eye_y,fit.eye_z]
    limits={}
    for sign,stem in ((-1,'east'),(1,'west')):
        path=fit.d/'scan'/(stem+'.png')
        if not path.is_file():continue
        image=read(path)
        try:mask=silhouette(image)
        except ValueError:continue
        uv=project(pos,calibration(fit,stem))[:,:,:2]
        seen=((uv>0.)&(uv<np.array(mask.shape[::-1])-1.)).all(2)
        inside=(sample(mask,uv,cv2.INTER_NEAREST)>0)&seen
        end=len(y)-1-inside[::-1].argmax(0)
        boundary=y[end]
        # A cropped bottom row carries no evidence. Only require the
        # local edge and its background to be within the exposure.
        empty=((np.arange(len(y))[:,None]>end)&seen).sum(0)
        valid=(empty>2./STEP)&(inside.sum(0)>2./STEP)
        smooth=lambda a:gaussian_filter1d(a,1.8/STEP,mode='constant')
        count=smooth(valid.astype(float))
        if not (count>.7).any():continue
        limits[sign]=z,smooth(boundary*valid)/np.maximum(.001,count),ramp(.15,.83,count)
    return limits


def depth_limit(z,x,free,y,profiles,span):
    """Reconcile the frontal fall with any supported profile limits."""
    weight=np.zeros_like(free)
    distance=np.zeros_like(free)
    for sign,(grid,edge,trust) in profiles.items():
        w=np.interp(z,grid,trust,left=0.,right=0.)*ramp(-span*.25,span*.25,x*sign)
        weight+=w
        distance+=w*np.clip(np.interp(z,grid,edge)-y,0.,free)
    # Take the casting portrait and its neutral as one observation. At
    # a disputed silhouette keep the midpoint of the two projections.
    return free+.5*(distance-weight*free)


class Fringe:
    """Local direction and pigment around the observed lower outline."""
    def __init__(self,fit,span):
        from hair_orientation import gradients
        image=read(fit.d/'front.png')
        self.scale=fit.scale*.01
        self.center=fit.center
        self.origin=np.array([-span,.77*span])
        h,w=np.ceil([1.98*span*PITCH,2.*span*PITCH]).astype(int)
        grid=np.indices((h,w))[::-1].transpose(1,2,0)/PITCH+self.origin
        xy=grid*self.scale+self.center
        signal=cv2.cvtColor(sample(image,xy),cv2.COLOR_RGB2GRAY).astype('f')
        valid=((xy>=1.)&(xy<np.array(image.shape[1::-1])-2.)).all(2)
        self.field=gradients(signal,valid,noise=2.)
        self.image=image
        self.base=cv2.GaussianBlur(image,(0,0),.48*self.scale)

    def tilt(self,x,y):
        from hair_orientation import line
        vector=sample(self.field,(np.c_[x,y]-self.origin)*PITCH)
        direction=line(vector)
        # A horizontal ridge has no dependable sign of fall.
        reliability=ramp(.1,.48,np.linalg.norm(vector,axis=1))*ramp(.18,.58,abs(direction[:,1]))
        return direction[:,0]*np.sign(direction[:,1])*reliability

    def colour(self,xy,width):
        uv=xy*self.scale+self.center
        rgb=sample(self.image,uv).astype(float)
        base=sample(self.base,uv).astype(float)
        # Photographic contrast of a fine strand is diluted within the
        # source pixel. Compensate for the measured projected diameter
        # before the viewer integrates that width a second time.
        coverage=np.clip(width*self.scale*.72,.33,1.)
        high=np.maximum(0.,rgb-base)
        return np.clip(rgb+high*(1./coverage-1.)[:,None],0.,245.)


def grow(rows,vertices,tri,outline,span,lip,seed=42177,*,profiles=None,fringe=None):
    """Dress existing lower-jaw fibres towards an observed free edge.

    Keep the root, original comb and diameter. Extend
    along the observed fall, leaving a mixture of short and longer ends.
    Store the displacement in the strand's untwisted rest frame, so neither
    the camera nor gravity has to be projected onto a moving chin at runtime.
    """
    if outline is None or not len(rows):return rows
    grid,jaw,reach,support=outline
    a,b,c=vertices[tri[rows[:,0].astype(int)]].transpose(1,0,2)
    roots=a+(b-a)*rows[:,1:2]+(c-a)*rows[:,2:3]
    x,h,z=(roots*[1.,-1.,1.]).T
    normal=unit(np.cross(b-a,c-a))
    dx=unit(b-a)
    along=dx*rows[:,3:4]+np.cross(normal,dx)*rows[:,4:5]
    across=np.cross(normal,along)
    tip=roots+rows[:,5:6]*(along+rows[:,6:7]*across+.9*rows[:,7:8]*normal)
    y=np.interp(x,grid,jaw)
    extent=np.maximum(STEP,np.interp(x,grid,reach))
    weight=np.interp(x,grid,support,left=0.,right=0.)
    # Fade towards the bare cheek, the throat and the mouth. The support
    # comes from a column along the jaw, never a band across the lips.
    weight*=ramp(lip,lip+.25*span,h)*ramp(y-2.*extent,y-.55*extent,h)
    weight*=ramp(-span,-.35*span,z)
    free=np.clip(y+extent+tip[:,1],0.,span*.25)
    free=depth_limit(tip[:,2],x,free,-tip[:,1],profiles or {},span)
    rng=np.random.default_rng(seed)
    direction=np.tile([0.,-1.,0.],(len(rows),1))
    # Follow the observed strokes farther around the cheek. Tip direction
    # varies locally to avoid combing the entire underside into a fringe.
    fall=ramp(y-extent,y,h)
    direction+=normal*rng.uniform(.24,.76,(len(rows),1))
    direction+=along*rng.uniform(.18,.73,(len(rows),1))
    direction[:,0]-=.41*fall*x/span
    direction[:,2]-=.52*fall
    direction+=rng.normal(0.,.24,(len(rows),3))
    curl=0.
    if fringe:
        above=fringe.tilt(x,y-.56*extent)
        below=fringe.tilt(x,y+.38*extent)
        direction[:,0]+=.38*above+.74*below
        curl=.19*(above-below)*across[:,0]
    # The free end cannot turn back through its own tangent plane.
    direction+=normal*np.maximum(0.,.06-(normal*direction).sum(1,keepdims=True))
    direction=unit(direction)
    limit=np.minimum(.25*span,free/np.maximum(.3,-direction[:,1]))
    amount=weight*limit*rng.uniform(.26,1.24,len(rows))
    amount=np.minimum(amount,.25*span)
    amount[amount<.1]=0.
    if not amount.any():return rows
    local=np.stack([(direction*v).sum(1) for v in (along,across,normal)],1)
    wave=np.clip(curl+rng.uniform(-.15,.15,len(rows)),-.19,.19)*amount
    if fringe:
        # The observed fringe contains the pigment of the free ends. Root
        # colour from the underside can be in deep occlusion. Preserve the
        # variation of individual pale and dark fibres in the observation.
        xy=np.c_[x,y+extent*rng.uniform(-.26,.68,len(rows))]
        pigment=fringe.colour(xy,rows[:,8])
        blend=ramp(.1,5.,amount)[:,None]
        rows=rows.copy()
        rows[:,9:12]+=blend*(pigment-rows[:,9:12])
    stream=np.c_[rows,amount[:,None]*local,wave].astype('<f4')
    # Stable inside-out draw order for the transparent ribbons. The
    # exposed surface follows the XZ radius around the neck. Sorting
    # every frame by view depth would pop as fibres exchanged places.
    mouth_axis=np.array([0.,0.,-.5*span])
    middle=(roots+tip+amount[:,None]*direction)*.5
    radius=np.linalg.norm((middle-mouth_axis)[:,[0,2]],axis=1)
    return stream[np.argsort(radius,kind='stable')]


def measure(fit,data,rows,vertices,tri):
    from capture_set import digest
    span=fit.cfg.get('pupilSpanMm',62.5)
    outline=contour(fit,data)
    if outline is None:return rows
    lip=(fit.eye_y-fit.v[474,1])*100.
    bounds=side_limits(fit,span)
    extended=grow(rows,vertices,tri,outline,span,lip,profiles=bounds,fringe=Fringe(fit,span))
    if extended is rows:return rows
    report=data['report']
    _,_,height,support=outline
    cameras=['east' if k<0 else 'west' for k in bounds]
    report['outline']=dict(cameras=['front','concept',*cameras],widthMm=round(float((support>.5).sum()*STEP),3),
                           edgeMm=np.percentile(height[support>.5],[10,50,90]).round(3).tolist())
    report.setdefault('inputs',{}).update({k:digest(fit.d/k) for k in
                                           ('concept.png','concept.points.json','front.points.json',
                                            *('scan/'+name+'.png' for name in cameras))})
    return extended
