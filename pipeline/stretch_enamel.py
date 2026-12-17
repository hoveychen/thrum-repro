"""Cross-check a macro tooth mask against the original open-mouth photograph.

The macro view is generated from a crop. It can shift or invent a tooth, so
we need boundaries in the original stretch as well as a labelled photograph.
Measure exposed central heights and front edges. The hidden jaw uses the
existing hinge. All distances on the fit are model millimetres.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from crown_study import face_patch


def crop(points):
    """Pixel-edge rectangle recorded by dentition_refs.study on the parent."""
    mid=points[[13,14],:2].mean(0)
    half=np.linalg.norm(points[468,:2]-points[473,:2])*.74*np.array([1.,.5625])
    return np.rint(mid-half),np.rint(mid+half)


def borders(labels):
    """Measure exposed central heights and limits in original macro pixels."""
    if labels.ndim!=2 or min(labels.shape)<100:return
    h,w=labels.shape
    x=np.arange(w)
    central=abs(x-w*.5)<w*.061
    upper=labels==1
    lower=labels==6
    keep=central&(lower.sum(0)>h*.012)&(upper.sum(0)>h*.045)
    if keep.sum()<.70*central.sum():return
    rows=np.stack([upper.argmax(0),h-1-upper[::-1].argmax(0),
                   lower.argmax(0),h-1-lower[::-1].argmax(0)])[:,keep]
    gap=rows[2]-rows[1]
    if np.percentile(gap,10)<.026*h:return
    return np.flatnonzero(keep),rows


def transition(rgb,y,expected,sign):
    """Find a bright enamel boundary at the predicted position in the source."""
    # The green channel separates pink tongue and lips from most tooth
    # shades. Use a colour contrast too where the tongue is brightly lit.
    z=rgb.astype(float)
    white=z[...,1]-.5*(z[...,0]-z[...,1])
    profile=gaussian_filter1d(np.median(white,axis=1),1.25)
    # Compare two small strips across about 0.6 mm. A one-pixel
    # derivative can disappear along the softer inner lip margin.
    span=7
    score=sign*(profile[span:]-profile[:-span])
    center=(y[span:]+y[:-span])*.5
    error=abs(center-expected)
    select=error<=1.55
    if not select.any():return
    i=int(np.argmax(np.where(select,score/(1.+(.52*error)**2),-np.inf)))
    # Require two spatially independent halves to show an actual boundary.
    left,right=np.array_split(white,2,axis=1)
    if score[i]<18 or min(sign*np.median(hw[i+span]-hw[i]) for hw in [left,right])<11:return
    return float(center[i])


def light_bands(fit,record,labels,x,rows,axis,observed,center):
    """Measure exposed colour in the original, not the enlarged dental crop.

    The space between the arches can be a dark cavity. Require the separate
    magenta label and a distinct red surface before using a tongue estimate.
    """
    edge,tip,bottom=observed
    top=np.median(axis[0])
    coords=np.arange(len(labels))[:,None]
    gap=(coords>rows[1])&(coords<rows[2])
    blade=(labels[:,x]==5)&gap
    bands={'maxilla':[top,edge],'mandible':[tip,bottom]}
    if blade.sum()>.49*gap.sum() and (blade.sum(0)>0).mean()>.8:
        fraction=(coords-rows[1])/np.maximum(1,rows[2]-rows[1])
        a,b=np.quantile(fraction[blade],[.06,.94])
        bands['tongue']=[edge+a*(tip-edge),edge+b*(tip-edge)]
    xx=np.linspace(-4.9,4.9,65)+center
    yy=np.arange(top,bottom,-.085)
    if len(yy)<60:return {}
    rgb=face_patch(fit,record,xx,yy)
    out={}
    for key,(a,b) in bands.items():
        if a-b<1.1:continue
        trim=max(.29,.215*(a-b))
        patch=rgb[(yy<a-trim)&(yy>b+trim)]
        if len(patch)<5:continue
        luma=patch@np.array([.213,.715,.072])
        lo,mid,hi=np.percentile(luma,[16,50,88])
        color=np.median(patch[(luma>=lo)&(luma<=hi)],0)
        if key=='tongue':
            if not (31.<mid<157. and 17.<color[0]-color[1]<114.):continue
        elif mid<(105 if key=='maxilla' else 56):continue
        out[key]=dict(rgb=color.tolist(),yMm=np.round([a,b],4).tolist(),
                      centerMm=round(float(center),4))
    return out if 'maxilla' in out else {}


def response(pair):
    """Only calibrate the tone and the open-mouth component of each ratio."""
    bands=pair.get('bands',{}) if pair else {}
    if 'maxilla' not in bands:return {}
    y=np.array([.213,.715,.072])
    upper=np.array(bands['maxilla']['rgb'])
    result={'enamelTone':np.clip(upper,[153,120,87],[243,236,227])}
    for field,key,limits in [('lowerOpen','mandible',(.59,1.08)),('relativeLight','tongue',(.21,.56))]:
        if key in bands:
            ratio=(bands[key]['rgb']@y)/max(1.,upper@y)
            result[field]=float(np.clip(ratio,*limits))
    return result


def curve_estimate(pair,prior):
    """Constrain the turn behind the canines using two visible cheek sides.

    The distal end of a labelled row can be shortened by shadow or the lip.
    Treat this row as a lower bound with an allowance for two unseen edges.
    Fall back on the multi-view template for incomplete or uneven coverage.
    """
    from occlusal import path
    if not pair or pair.get('confidence',0)<.62:return {}
    rows=pair.get('edges',{}).get('maxilla',[])
    if len(rows)<50:return {}
    x,top,bottom=np.asarray(rows).T
    if not np.all(np.isfinite(rows)) or np.any(np.diff(x)<=0):return {}
    good=top-bottom>1.8
    ends=[]
    for sign in (-1,1):
        flank=np.sort(sign*x[good&(sign*x>12.)])
        if len(flank)<10 or flank[-1]<19.5 or np.max(np.diff(flank))>2.65:return {}
        ends.append(flank[-1])
    if abs(ends[1]-ends[0])>4.:return {}
    width=np.clip(sum(ends)+2.45,44.,55.)
    # Integrate the upper arch at the first molar. Stay within a small
    # angle of the template and carry the change into the opposing row.
    # No movement at the incisor block or change to individual crown size.
    s=np.linspace(0,39.,391)
    k0,k1,turn=prior['upperCurve']['value']
    def extent(q):return path(s,k0,k1*q,turn)[-1,0]
    target=.5*width+1.54
    delta=extent(1.)-target
    if delta<=.35:return {}
    gain=(extent(1.)-extent(1.25))/.25
    if gain<2.:return {}
    weight=pair['confidence']*np.clip((len(rows)-43)/23.,0.,1.)
    step=np.clip(.88*weight*delta/gain,0.,.28)
    def steer(row,ratio):
        a,b,c=prior[row]['value']
        return [a,b*(1.+ratio*step),c]
    return dict(upperCurve=steer('upperCurve',1.),lowerCurve=steer('lowerCurve',.28),
                visibleArchWidth=float(width))


def upper_margin(fit,record,labels,start,end,matrix):
    """Track the open upper lip using the crown and exposed gum combined.

    An enlarged study can disagree with the actual photo. Only use a long
    coherent line that has a corresponding valley or bright transition in
    the parent image on both sides. Never extend to the outer corners.
    """
    from base import ramp
    h,w=labels.shape
    exposed=((labels>0)&(labels<5))|(labels==7)
    col=np.flatnonzero(exposed.sum(0)>.067*h)
    if len(col)<.25*w:return
    row=exposed.argmax(0)[col]
    coord=(np.stack([col,row],1)+.5)*((end-start)/[w,h])+start-.5
    u,v=(coord@matrix[:2]+matrix[2]).T
    if not np.all(np.isfinite(u+v)) or np.any(np.diff(u)<-.36):return
    mouth=record['mouth']
    if mouth['confidence']>.4 or mouth['aperture']<8.5:return
    axis=np.linspace(mouth['left'],mouth['right'],41)
    upper=np.asarray(mouth['lips'])[1]
    trace=np.interp(axis,u,v)
    near=(np.abs(axis[:,None]-u)<.44)
    good=(near.sum(1)>=3)&(abs(axis-axis[20])<.405*mouth['width'])
    delta=trace-upper
    good&=(delta>-.65)&(delta<2.6)
    if good.sum()<20:return
    y=np.arange(np.max(upper)+4.,np.min(upper)-4.,-.08)
    raw=face_patch(fit,record,(axis[:,None]+np.linspace(-.37,.37,9)).ravel(),y)
    field=np.median(raw.reshape(len(y),41,9,3)[:,:,:,1],axis=2)
    def at(offset):
        i=np.rint((y[0]-trace-offset)/.08).astype(int).clip(0,len(y)-1)
        return field[i,np.arange(41)]
    floor=np.minimum.reduce([at(a) for a in (-.22,0.,.22)])
    good&=(np.mean([at(a) for a in (-.55,-.85,-1.15)],axis=0)-floor)>12.
    if min(good[:20].sum(),good[21:].sum())<7:return
    med=np.median(delta[good])
    valid=good&(abs(delta-med)<.81)
    if valid.sum()<15 or min(valid[:20].sum(),valid[21:].sum())<6:return
    # A mouth label falling inside the opening can mask a missing tooth.
    # Correct only when the landmarks consistently cover visible enamel.
    if med<.37 or abs(np.median(delta[valid&(axis<axis[20])])-
                      np.median(delta[valid&(axis>axis[20])]))>.87:return
    smooth=gaussian_filter1d(delta*valid,1.48)/np.maximum(.09,gaussian_filter1d(valid.astype(float),1.48))
    support=ramp(.49,.31,abs(np.linspace(-.5,.5,41)))
    lift=np.clip((.83*smooth+.17*med)*.91,0.,1.62)*support
    return dict(liftMm=lift.round(4).tolist(),samples=int(valid.sum()),medianMm=round(float(med),4))


def lower_margin(mouth,rows):
    """Observe the inner lower lip below the central incisor band.

    Only trust measured thickness where both edges are visible. A tilted
    lower row can bias the raw landmarks at either end. Require a smooth
    bilateral depression and leave both corners and the outer contour alone.
    """
    from base import ramp
    data=np.asarray(rows)
    if (mouth.get('confidence',1)>.4 or data.ndim!=2 or len(data)<21
            or data.shape[1]!=3 or not np.isfinite(data).all()):return
    x,top,base=data.T
    if np.any(np.diff(x)<.4):return
    axis=np.linspace(mouth['left'],mouth['right'],41)
    margin=np.asarray(mouth['lips'])[2]
    delta=np.interp(x,axis,margin)-base
    near=abs(x-axis[20])
    good=(abs(delta)<2.78)&(top-base>1.16)&(top-base<6.45)&(near<.34*mouth['width'])
    central=good&(near<6.4)
    if min((central&(sign*(x-axis[20])>0)).sum() for sign in (-1,1))<5:return
    med=float(np.median(delta[central]))
    if med<.23 or np.median(abs(delta[central]-med))>.40:return
    weight=np.exp(-.5*((axis[:,None]-x)/2.75)**2)*good
    def smooth(w):return (w@delta)/np.maximum(.05,w.sum(1))
    valid=good&(abs(delta-np.interp(x,axis,smooth(weight)))<.74)
    if min((valid&(sign*(x-axis[20])>0)).sum() for sign in (-1,1))<8:return
    if np.sum(valid&central)<10:return
    weight*=valid
    taper=ramp(1.7,6.,weight.sum(1))*ramp(.38,.20,abs(np.linspace(-.5,.5,41)))
    drop=np.clip(.89*smooth(weight),0.,1.66)*taper
    if drop[20]<.18:return
    return dict(dropMm=drop.round(4).tolist(),samples=int(valid.sum()),medianMm=round(med,4))


def lift_margin(mouth,pair):
    if not pair or 'marginLiftMm' in mouth or 'marginDropMm' in mouth:return
    a,b,c,e=np.array(mouth['lips'],float)
    if pair.get('upperMargin'):
        lift=np.asarray(pair['upperMargin']['liftMm'])
        lift=np.minimum(lift,np.maximum(0.,a-b-1.6))
        if lift[20]>=.15:
            a+=.29*lift
            b+=lift
            mouth['marginLiftMm']=float(lift[20])
    if pair.get('lowerMargin'):
        drop=np.asarray(pair['lowerMargin']['dropMm'])
        drop=np.minimum(drop,np.maximum(0.,c-e-2.45))
        if drop[20]>=.18:
            c-=drop
            mouth['marginDropMm']=float(drop[20])
    if 'marginLiftMm' not in mouth and 'marginDropMm' not in mouth:return
    mouth.update(lips=np.array([a,b,c,e]).round(4).tolist(),
                 aperture=float(np.round(b[20]-c[20],4)))


def blade(labels,start,end,matrix,bands,mouth):
    """Observe the visible roll, keeping the tongue root and depth inferred."""
    if 'tongue' not in bands:return
    h,w=labels.shape
    tongue=labels==5
    x=np.arange(w)
    picked=np.flatnonzero((tongue.sum(0)>.033*h)&(abs(x-.5*w)<.26*w))
    if len(picked)<max(2,w*.104) or np.max(np.diff(picked))>.036*w:return
    ys=np.stack([tongue.argmax(0),h-1-tongue[::-1].argmax(0)])[:,picked]
    coord=np.stack([np.broadcast_to(picked,ys.shape),ys],axis=2)
    xyz=((coord+.5)*((end-start)/[w,h])+start-.5)@matrix[:2]+matrix[2]
    xx=np.mean(xyz[:,:,0],0)
    if np.any(np.diff(xx)<=0) or not 11.<np.ptp(xx)<46.:return
    edge=xyz[:,:,1]
    if xx.min()>-5. or xx.max()<5. or not (abs(xx)<4.).any():return
    if np.any(edge[0]<edge[1]) or abs(np.median(edge[0,abs(xx)<4.])-bands['tongue']['yMm'][0])>1.92:return
    xxq=np.linspace(*np.percentile(xx,[1,99]),53)
    hi,lo=[np.interp(xxq,xx,gaussian_filter1d(t,max(1.,w*.003))) for t in edge]
    frac=float(np.mean(hi-lo)*np.ptp(xxq)/(mouth['width']*mouth['aperture']*.66))
    if not .07<frac<.8:return
    return dict(rows=np.c_[xxq,hi,lo].round(4).tolist(),fraction=round(frac,4))


def margins(fit,record,labels,start,end,matrix):
    """Keep only edges supported independently by the original RGB.

    The label map groups the posterior uppers and the entire lower arch.
    We do not infer divisions between teeth from these groups. Sample
    along the curved row, cross-checking each local edge against the
    original colour transition. Leave unsupported intervals empty.
    """
    h,w=labels.shape
    paths={}
    crowns=[]
    lower_rows=[]
    for lower,region in enumerate(('maxilla','mandible')):
        use=(labels==6) if lower else ((labels>=1)&(labels<=4))
        keep=np.flatnonzero(use.sum(0)>h*(.012 if lower else .044))
        if keep.size<.1*w:continue
        peaks=np.stack([use.argmax(0),h-1-use[::-1].argmax(0)])[:,keep]
        coords=np.stack([np.broadcast_to(keep,peaks.shape),peaks],axis=2)
        p=((coords+.5)*((end-start)/[w,h])+start-.5)@matrix[:2]+matrix[2]
        x=np.mean(p[:,:,0],0)
        if np.any(np.diff(x)<-.45) or not np.isfinite(p).all():continue
        # Downsample in physical units. A single high-resolution mask
        # should not get more votes in the solver than a full study.
        grid=np.arange(-25.,25.1,.625)
        y=np.arange(np.max(p[:,:,1])+2.,np.min(p[:,:,1])-2.,-.085)
        samples=face_patch(fit,record,(grid[:,None]+np.linspace(-.46,.46,9)).ravel(),y)
        samples=samples.reshape(len(y),len(grid),9,3)
        row=[]
        for i,col in enumerate(grid):
            ids=abs(x-col)<.36
            if ids.sum()<3:continue
            hi,lo=np.median(p[:,ids,1],1)
            if not (1. if lower else 2.)<hi-lo<(7. if lower else 12.5):continue
            # Only the biting edge is necessary for the occlusal solve.
            ref=hi if lower else lo
            value=transition(samples[:,i],y,ref,1. if lower else -1.)
            if value is None or abs(value-ref)>1.:continue
            q=.36*ref+.64*value
            row.append([col,q if lower else hi,lo if lower else q])
            if lower:
                # The bottom of a labelled tooth can be hidden behind
                # a wet glint. Require the opposite RGB transition too.
                base=transition(samples[:,i],y,lo,-1.)
                if base is not None and abs(base-lo)<=.95 and 1.16<q-base<6.45:
                    lower_rows.append([col,q,.36*lo+.64*base])
            if not lower and abs(col)<15.:
                # The same RGB strip must show both transitions. A lip
                # can hide an unknown amount of the top of a crown.
                edge=transition(samples[:,i],y,hi,1.)
                if edge is None or abs(edge-hi)>.95:continue
                top=.39*hi+.61*edge
                if 4.1<top-q<11.6:crowns.append([col,top,q])
        a=np.array(row)
        if len(a)<20 or min((a[:,0]*s>4.).sum() for s in (-1.,1.))<5:continue
        paths[region]=a.round(4).tolist()
    return (paths,np.round(crowns,4).tolist() if 'maxilla' in paths else [],
            np.round(lower_rows,4).tolist() if 'mandible' in paths else [])


def contact_agreement(bounds,study):
    """Keep three dark vertical contacts only if they agree with the labelled pair."""
    if not study or study.get('confidence',0)<.58:return
    x=np.asarray(study['x'][2:5])
    strength=np.asarray(study['strength'][2:5])
    if x.shape!=(3,) or strength.shape!=(3,) or not np.isfinite(x+strength).all():return
    if min(strength)<.055 or strength[1]<.074:return
    pitch=np.diff(x)
    if min(pitch)<6.65 or max(pitch)>10.25 or abs(pitch[1]-pitch[0])>1.16:return
    if not np.isfinite(bounds).all() or abs(np.mean(bounds)-x[1])>.61:return
    if np.max(abs(bounds-x[[0,-1]]))>.94:return
    return dict(xMm=x.tolist(),contrast=strength.tolist(),labelMm=np.round(bounds,4).tolist())


def central_pair(fit,record,labels,start,end,matrix,edges):
    """Check the central span against the actual parent image along the fitted arch."""
    from crown_study import contacts
    rows=edges.get('maxilla',[])
    if len(rows)<34:return
    x,top,bottom=np.asarray(rows).T
    inside=abs(x)<6.
    if inside.sum()<12 or np.max(np.diff(x[inside]))>2.65:return
    y,x=(labels==1).nonzero()
    if len(x)<100:return
    h,w=labels.shape
    uv=(np.stack([x,y],1)+.5)*((end-start)/[w,h])+start-.5
    bounds=np.percentile((uv@matrix[:2]+matrix[2])[:,0],[1.,99.])
    mouth=dict(record['mouth'],upperEdge=float(np.median(bottom[inside])),
               exposure=float(np.median((top-bottom)[inside])),regions={'maxilla':rows})
    # This score concerns only contact contrast. The sparse lip limit
    # stays unchanged on the original observation.
    mouth['confidence']=1.
    study=contacts(fit,dict(stretch=dict(record,mouth=mouth))).get('stretch')
    return contact_agreement(bounds,study)


def paired(fit,record,points):
    """Trust a lower row only when both visible boundaries survive projection."""
    path=fit.d/'mouth-mask.png'
    if not path.is_file() or record['mouth']['aperture']<7.:return
    with Image.open(path) as mask:
        image=np.asarray(mask.convert('RGB'))
    h,w=image.shape[:2]
    if abs(w/h-16./9.)>.045:return
    labels=(image>128)@np.uint8([1,2,4])
    extent=borders(labels)
    if extent is None:return
    x,rows=extent
    matrix=np.asarray(record.get('mouthMatrix',record['matrix']))
    # Reconstruct the unresized crop in dentition_refs.study.
    start,end=crop(points)
    xy=np.stack([np.broadcast_to(x,rows.shape),rows],axis=-1)
    positions=((xy+.5)*((end-start)/[w,h])+start-.5)@matrix[:2]+matrix[2]
    # The gum and lip meet above the incisors. Their visual boundary can
    # be ambiguous, so keep the upper crown height as a reference only.
    axis=positions[:,:,1]
    up,edge,tip,base=np.median(axis,axis=1)
    if not (3.<up-edge<13. and .65<tip-base<7. and 1.5<edge-tip<22.):return
    if max(np.median(abs(a-np.median(a))) for a in axis[1:])>.6:return
    mouth=record['mouth']
    xx=np.linspace(-5.,5.,79)+positions[2,:,0].mean()
    yy=np.arange(edge+2.6,base-2.6,-.085)
    raw=face_patch(fit,record,xx,yy)
    result=[transition(raw,yy,v,sign) for v,sign in [(edge,-1.),(tip,1.),(base,-1.)]]
    if any(v is None for v in result):return
    observed=np.array(result)
    errors=abs(observed-[edge,tip,base])
    if max(errors)>1.3 or abs((observed[1]-observed[2])-(tip-base))>1.1:return
    # Track thickness at the lip, not absolute image position. An aperture
    # from landmarks can differ slightly from the actual edge in the crop.
    if abs(observed[2]-mouth['lips'][2][20])>2.65:return
    height=(observed[1]-observed[2])*.65+(tip-base)*.35
    if not .65<height<7.:return
    bands=light_bands(fit,record,labels,x,rows,axis,observed,positions[2,:,0].mean())
    edges,crowns,lower=margins(fit,record,labels,start,end,matrix)
    return dict(method='mouth-mask + stretch',sources=['mouth-mask.png','mouth-study.png','stretch.png'],
                upperMm=round(float(up-edge),4),lowerMm=round(float(height),4),
                bands=bands,blade=blade(labels,start,end,matrix,bands,mouth),
                upperMargin=upper_margin(fit,record,labels,start,end,matrix),
                lowerMargin=lower_margin(mouth,lower),lowerBorders=lower,
                edges=edges,crowns=crowns,centralPair=central_pair(fit,record,labels,start,end,matrix,edges),
                observedYmm=observed.round(4).tolist(),macroYmm=np.round([edge,tip,base],4).tolist(),
                confidence=round(float(.94/(1.+(.5*np.median(errors))**2)),4))
