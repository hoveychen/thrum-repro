"""Couple the skin over the mandible to the same measured stroke as the teeth.

All distances in this module are model millimetres. A profile is evidence
for the exterior shell only. The hinge remains a fitted kinematic prior.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from base import ramp
from conform import islands,neighbor

# Support samples from the chin pad to the underside. These directions
# stay clear of both the lip and the point where the neck joins the jaw.
ANGLE=np.deg2rad(np.arange(35.,81.,5.))
AXIS=np.c_[-np.sin(ANGLE),np.cos(ANGLE)]


def lower_border(plate,labels):
    """Locate the vermilion in the original profile pixels, nose to the left."""
    if plate is None or labels is None or plate.get('mirror'):return
    l,t,r,b=plate['cell']
    x0,y0,x1,y1=plate['box']
    mask=labels[t:b,l:r]==2
    if mask.size==0:return
    n,comp,stats,_=cv2.connectedComponentsWithStats(mask.astype('B'))
    if n<2 or stats[1:,4].max()<max(55,.0009*mask.size):return
    y,x=np.nonzero(comp==1+stats[1:,4].argmax())
    front=(np.quantile(x,.005)+.5)*(x1-x0)/(r-l)+x0-.5
    bottom=(np.quantile(y,.998)+.5)*(y1-y0)/(b-t)+y0-.5
    return front,bottom


def chin_arc(mask,lip,px,half_width):
    """Trace the anterior pad between the lower lip and the local menton.

    A row maximum in a fixed rest window can select the lip during
    opening. Use the actual lower lip boundary and the first prominent
    support in the profile instead. Reject missing, clipped or flat arcs.
    """
    if lip is None or not 1.<px or half_width<8.:return
    front,bottom=lip
    h,w=mask.shape
    yy=np.arange(h)
    xx=np.arange(w)
    edge=gaussian_filter1d(mask.argmax(1).astype(float),px*.4)
    floor=gaussian_filter1d(h-1-mask[::-1].argmax(0).astype(float),px*.6)
    d=(xx-front)/px
    zone=(d>-.13*half_width)&(d<.70*half_width)
    # Tilt the support axis to favour the jaw ahead of the neck.
    merit=floor-.31*(xx-front)
    candidates=find_peaks(merit,prominence=.045*half_width*px)[0]
    valid=zone&(floor>bottom+.19*half_width*px)&(floor<bottom+.98*half_width*px)&(floor<h-2)
    peaks=candidates[valid[candidates]]
    if not len(peaks):return
    tip=peaks[0]
    low=floor[tip]
    depth=low-bottom
    arc=(yy>bottom+.20*depth)&(yy<bottom+.76*depth)&(edge>0)
    if arc.sum()<max(6,px*3):return
    peak=np.quantile(edge[arc],.1)
    point=np.flatnonzero(arc)[np.argmin(abs(edge[arc]-peak))]
    # Limit the support search to actual skin. Extending it into the
    # submental region lets the neck take over during a wide opening.
    take=(yy>bottom+.12*depth)&(yy<low)&(edge>peak-.25*depth)&(edge<tip+px*2)
    if take.sum()<6:return
    curve=np.vstack([np.c_[yy[take],edge[take]],[low,tip]])
    support=(-curve@AXIS.T).max(0)/px
    height=np.arange(.75,min(.93*depth/px,31.),.5)
    contour=(peak-np.interp(low-height*px,yy,edge))/px
    from submental import trace
    under=trace(floor,px,peak,tip,half_width,h)
    return dict(lipBottomPx=bottom,mentonPx=[tip,low],padPx=[peak,point],
                padHeightMm=depth/px,support=support,arcZmm=contour,underside=under)


def motion_evidence(folder,half_width,px,images):
    """Map all available masks to their source before comparing arcs."""
    from returns import sheet
    table,labels=sheet(folder/'performance','profile')
    if not table:return {}
    result={}
    for key,mask in images.items():
        rec=chin_arc(mask,lower_border(table.get(key),labels),px,half_width)
        if rec is not None:result[key]=rec
    return result


def compare_arc(home,current,shift_y,shift_z):
    dz=(home['padPx'][0]-current['padPx'][0])
    shift=np.array([shift_y,shift_z])
    delta=current['support']-home['support']-AXIS@shift
    return dz,delta


def cushion(fit):
    """Build a smooth attachment from jaw proportions on the neutral cage."""
    from character_fit import value
    from lip_rings import BOOTH
    f,_,tag=islands()
    ids=np.unique(f[tag==0])
    x,y,z=((fit.v-fit.v[474])*100.).T
    center=ids[(abs(x[ids])<10.)&(z[ids]>-35.)]
    height=np.clip(-np.percentile(y[center],1),22.,62.)
    width=.5*value(fit,'jaw.width')
    ax=abs(x)/max(width,1.)
    a=-y/height+.35*ax**2
    gate=ramp(.34,.7,a)*ramp(1.34,.66,ax)*ramp(-2.2,-1.05,z/height)
    gate*=ramp(1.78,1.15,a)*ramp(.28,.65,-y/height)
    free=np.zeros(len(y),bool)
    free[ids]=True
    free[f[tag!=0]]=False
    free[np.asarray(BOOTH)[:,:9]]=False
    W=neighbor(len(y),f[tag==0])
    gate*=free
    for _ in range(3):gate=(.58*gate+.42*(W@gate))*free
    return gate,height,width


def condyle_motion(fit,points):
    """Express motion in exactly the same basis as Teeth and Gingiva."""
    from dentition import jaw_delta,jaw_samples
    opened=jaw_delta(fit,points)
    arc=jaw_delta(fit,points,.5)-.5*opened
    controls={'jawOpen':opened,'__jawArc':arc}
    for key,(t,u) in jaw_samples(fit).items():
        controls[key]=jaw_delta(fit,points,u)-t*opened-4*t*(1-t)*arc
    for k,d in [('jawForward',[0,-4.22,5.86]),('jawLeft',[4.53,-3.22,.42]),('jawRight',[-4.53,-3.22,.42])]:
        controls[k]=np.broadcast_to(d,points.shape)
    return controls


def couple(fit,shapes):
    """Retain the soft-tissue response while removing excess template travel.

    A supported expression can use a different incisal excursion than
    jawOpen alone. Solve each named pose in the original basis first,
    then rebase its private corrective after changing the isolated jaw.
    """
    from articulation import pose_weights,sample_mesh
    gate,height,width=cushion(fit)
    active=gate>1.e-6
    base=(fit.v[active]-fit.v[474])*100.
    support=(abs(base[:,0])<.63*width)&(base[:,1]<-.44*height)&(base[:,2]>-.76*height)
    weight=gate[active,None]
    controls=condyle_motion(fit,base)
    def contour(v):
        return (v[support,1:]@AXIS.T).max(0)
    rest=contour(base)
    output=dict(halfWidthMm=width,heightMm=height,poses={})
    # The loose muscle around the mouth needs more freedom for
    # small enunciations. Full hinge turns need stronger attachment.
    solo=.70
    target={}
    for k,w in pose_weights().items():
        key='__'+k
        if key not in shapes or w.get(key,0.)<.98:continue
        move=(sample_mesh(fit,w,shapes)[active]-fit.v[active])*100.
        rigid=sum((u*controls[j] for j,u in w.items() if j in controls),np.zeros_like(base))
        change=(rigid-move)*weight
        excursion=np.quantile(np.linalg.norm(rigid,axis=1),.85)
        shear=np.quantile(np.linalg.norm(change,axis=1),.85)
        scale=max(excursion,shear)
        prior=.14+.54*ramp(.043,.26,scale/height)
        evidence=fit.identity['profiles'].get(k,{}).get('chin',{})
        data=dict(strokeMm=excursion,excessMm=shear)
        alpha=prior
        if 'supportDeltaMm' in evidence and np.any(support):
            # One scalar for the entire pose avoids pulling individual
            # vertices toward a slightly inconsistent side photograph.
            ref=rest+np.asarray(evidence['supportDeltaMm'])
            grid=np.linspace(0.,.86,44)
            resid=np.array([contour(base+move+t*change)-ref for t in grid])
            cost=np.mean(np.hypot(resid,.72)-.72,axis=1)
            alpha=grid[np.argmin(cost+.55*(grid-prior)**2)]
            data.update(rawMm=np.mean(abs(resid[0])),fittedMm=np.mean(abs(resid[np.argmin(abs(grid-alpha))])))
        data.update(attachment=alpha)
        output['poses'][k]=data
        target[key]=(w,(move+alpha*change)*.01)
    for k in ('jawOpen','__jawArc','jawForward','jawLeft','jawRight'):
        if k not in shapes:continue
        amount=solo if k in ('jawOpen','__jawArc') else .47
        shapes[k][active]+=amount*weight*(controls[k]*.01-shapes[k][active])
    # Only adjust the jaw boundary. Carry this change into named poses
    # where their stroke agrees with the jaw and retain measured poses
    # elsewhere by back-substituting the original skin displacement.
    output['clearance']=release(fit,shapes['jawOpen'],height,width)
    # The study poses are independent cardinal anchors. Solve together
    # so future combinations which activate another anchor remain valid.
    if target:
        C=np.array([[w.get(j,0.) for j in target] for w,_ in target.values()])
        D=np.array([goal-(sample_mesh(fit,w,shapes)-fit.v)[active] for w,goal in target.values()])
        delta=np.linalg.lstsq(C,D.reshape(len(C),-1),rcond=1e-6)[0].reshape(D.shape)
        for k,r in zip(target,delta):shapes[k][active]+=r
    return output

def release(fit,opened,height,width):
    """Preserve signed area where the moving mandible meets the neck.

    A BVH alone can miss an inside-out patch with no disjoint crossings.
    Limit compression on the cage, the subdivided limit and distance mesh
    together. Keep the lips and collar seams fixed throughout this solve.
    """
    from scipy import sparse
    from base import catmull,subset,triangles
    from lip_rings import BOOTH
    f,ft,tag=islands()
    ids,_,quad,_=subset(f,ft,tag==0)
    S,faces=catmull(len(ids),quad)
    v=(fit.v[ids]-fit.v[474])*100.
    x,y,z=v.T
    region=(y<-.29*height)&(z>-2.25*height)&(abs(x)<1.32*width)
    locked=np.isin(ids,f[tag!=0])|np.isin(ids,np.asarray(BOOTH)[:,:9])
    move=region&~locked
    if not move.any():return {}
    # Reconstruct the reduced skin's seam at the actual cage position.
    C=sparse.eye(len(v),format='csr')
    L=S[:len(v)]+sparse.diags(locked.astype(float))@(C-S[:len(v)])
    full=sparse.vstack([C,L,S],format='csr')
    t=np.vstack([triangles(quad),triangles(quad)+len(v),triangles(faces)+len(v)*2])
    from deformation_quality import relax
    change,report=relax(v,opened[ids]*100.,move,neighbor(len(ids),quad),full,t)
    opened[ids[move]]+=change[move]*.01
    return report
