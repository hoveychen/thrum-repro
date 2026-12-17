"""Calibrate seven cameras and four photographed poses. Other poses are priors.

Motion is transferred in rest-relative millimetres. An inferred target only
exists inside the geometry solver. It can never become a camera or texture.
"""
import json
from pathlib import Path
from copy import copy
import numpy as np
from base import ROOT,ramp
from capture_set import digest

TEMPLATE=ROOT/'templates/motion-prior.json'
REAL=('neutral','stretch','compress','blink')


def regularize_skull(fit,base,training_views,ear_extent=None):
    """Keep more of the registered sculpt where orbit coverage is sparse.

    The frontal portrait observes the face independently. The top and temples
    of the hairless skull are inferred. Avoid giving an invented silhouette
    full authority when several yaw or elevation cameras are absent.
    """
    from capture_set import CAMERAS
    from multifit import HELD
    cameras=set(CAMERAS)-set(HELD)
    available=cameras.intersection(training_views)
    missing=1.-len(available)/len(cameras)
    span=fit.cfg.get('pupilSpanMm',62.5)
    _,y,z=((base-[0.,fit.eye_y,fit.eye_z])*100./span).T
    temple=ramp(-.18,-.86,z)*ramp(-.87,-.37,y)
    crown=ramp(.43,1.3,y)
    # Keep frontal soft tissue fixed. The back view still constrains
    # the occiput. Use a smooth return to the sculpt between them.
    support=np.maximum(temple,crown)*(1.-.53*ramp(-.38,-1.23,z))*ramp(-.2,.73,y)
    if ear_extent is not None:
        # A camera missing from the cranial solve says nothing about a
        # rim traced in the frontal photograph. Keep its silhouette band
        # intact, then return to the skull prior along the skin surface.
        # The distance is frozen before fitting so a moving helix cannot
        # increase its own influence across the temple.
        ids,_,distance=ear_extent
        from pinna_outline import RIM_MM
        support[ids]*=ramp(RIM_MM,RIM_MM+span/3.,distance)
    correction=(fit.v-base)*(missing*support[:,None])
    fit.v-=correction
    return dict(cameras=sorted(available),missingFraction=round(missing,4),
                peakMm=round(float(np.max(np.linalg.norm(correction,axis=1))*100.),4))


def read_prior():
    data=json.loads(TEMPLATE.read_text())
    if data['version']!=1:raise ValueError('Unknown motion template version')
    return data


def estimated_turns(fit,library):
    """Scale the side travel by the subject's own relative smile span.

    A frontal mask constrains width. Its change from rest also limits
    the inferred depth response. Avoid transfer on unreliable smiles,
    and keep any estimate separate from the observed lateral profiles.
    """
    from conform import mirror
    neutral=fit.studies['neutral']['mouth']
    opened=fit.studies['stretch']['mouth']
    width=opened['width']-neutral['width']
    if width<=2. or opened['aperture']<5.:return {}
    rests=100*(fit.v[[7192,mirror()[7192]],2]-fit.v[474,2])
    if not np.all((rests<-7.)&(rests>-33.)):return {}
    base=float(np.mean(rests))
    data={}
    for key,r in library.items():
        if r['count']<2 or r['spreadMm']>.58*abs(r['deltaMm']):continue
        scale=np.clip(width/r['stretchMm'],.53,1.14) if key!='jaw' else 1.
        data[key]=base+float(r['deltaMm'])*(.46+.54*scale)
    if 'laugh' in data:data['stretch']=data['laugh']
    return data


def register_incisors(spec):
    """Transfer supported position and spacing after the rigid mouth origin is known."""
    pair=spec.get('pairedEnamel')
    if not pair or pair.get('confidence',0)<.62 or not pair.get('centralPair'):return
    x=np.array(pair['centralPair']['xMm'])
    teeth=spec['regions']['teeth']
    if any(teeth[k].get('override') is not None for k in ('midline','upperSize')):return
    old=teeth['midline']['value']
    delta=x[1]-spec['oralOriginMm'][0]-old
    if abs(delta)>1.65:return
    weight=pair['confidence']
    # Use the same projected-contact pitch as the full multi-view fit,
    # with a smaller bound and weaker observation for a single stretch.
    prior=np.array(teeth['upperSize']['value'],float)
    target=.21+np.mean(np.diff(x))/.975
    change=.83*weight*np.clip(target-prior[0,0],-.46,.69)
    prior[0,0]+=change
    prior[0,3:6]-=change*np.array([.43,.32,.12])
    # A contact between upper incisors cannot relocate the lower arch.
    teeth['upperMidline']=dict(teeth['midline'])
    for k,val in [('upperMidline',old+.84*weight*np.clip(delta,-1.15,1.15)),('upperSize',prior.tolist())]:
        r=teeth[k]
        r.update(value=val,confidence=min(.41,.44*weight),
                 sources=list(dict.fromkeys(r['sources']+['mouth-mask','mouth-study','stretch'])))


def complete(fit,regions,add):
    """Keep measured features, estimate unseen oral anatomy and label its origin."""
    prior=read_prior()
    if set(fit.studies)!=set(REAL):
        raise ValueError('A compact fit needs a neutral, stretch, compress and blink study')
    cfg=fit.cfg['dentition']
    from enamel import measure
    samples=measure(fit)
    from stretch_enamel import response,curve_estimate
    pair=fit.studies['stretch']['mouth'].get('pairedEnamel')
    tones=response(pair)
    curves=curve_estimate(pair,prior['regions']['teeth'])
    for group,fields in prior['regions'].items():
        for key,entry in fields.items():
            val=entry['value']
            sources='templates/motion-prior.json'
            if key=='glide':val=[0.,cfg['jawGlide'],val[2]]
            if key=='upperSize':
                # The available macro has reliable width ratios. Use the actual
                # stretch span for scale and retain a weak weight on its crop.
                sizes=np.array(val)
                stretch=fit.studies['stretch']['mouth']['width']
                central=[s['width'] for (_,i),s in samples.items() if i==0]
                if central:
                    scale=np.clip(stretch*.129/np.mean(central),.886,.987)
                    for i in range(3):
                        tooth=[s for (_,j),s in samples.items() if j==i]
                        if not tooth:continue
                        observed=np.mean([[s['width'],s['height']] for s in tooth],axis=0)
                        ratio=np.clip(observed*[scale,1.]/sizes[:,i],.9,1.1)
                        sizes[:,i]*=.5+.5*ratio
                    sources+=' mouth-study mouth-mask stretch'
                val=sizes.tolist()
            confidence=.18
            if group=='teeth' and key in curves:
                val=curves[key]
                sources+=' mouth-mask mouth-study stretch'
                confidence=min(.41,pair['confidence']*.45)
            if key in tones or (key=='lowerLight' and 'lowerOpen' in tones):
                # The second value in the tongue pair describes a separate
                # jaw study. The first lower-tooth value is a small smile.
                # Only update the components seen in the wide stretch.
                if key=='relativeLight':val=[tones[key],val[1]]
                elif key=='lowerLight':val=[val[0],np.clip(tones['lowerOpen'],.46,.99)]
                else:val=tones[key]
                sources+=' mouth-mask stretch'
                confidence=min(.51,pair['confidence']*.56)
            add(group+'.'+key,val,entry['unit'],confidence,sources)
    add('jaw.trajectory',[],'fraction, mm down, mm forward',.18,'jaw.hinge jaw.angle jaw.glide')
    if turns:=estimated_turns(fit,prior.get('cornerTravel',{})):
        add('lips.cornerDepth',turns,'mm',.18,'front stretch templates/motion-prior.json')
    add('teeth.recess',cfg['recess'],'mm',.5,'recipe.dentition')
    crowns=(pair or {}).get('crowns')
    add('teeth.crownExtension',[0.]*14,'mm',.36 if crowns else .18,
        'mouth-mask mouth-study stretch templates/motion-prior.json' if crowns else 'templates/motion-prior.json')
    edges=(pair or {}).get('edges')
    add('teeth.edgeRefinement',[0.]*28,'mm',.36 if edges else .18,
        'mouth-mask mouth-study stretch templates/motion-prior.json' if edges else 'templates/motion-prior.json')
    for key in ('cheekGain','lipGain','creaseGain'):
        add('softTissue.'+key,1.,'ratio',.18,'template')
    # Never advertise a derived estimate as a measurement from absent studies.
    for group,fields in regions.items():
        for key,r in fields.items():
            r['editable']=False
            existing=[]
            for src in r['sources']:
                if src.startswith(('performance/','scan/')) and not (fit.d/(src+'.png')).exists():continue
                existing.append(src)
            if group=='lips':r['confidence']=min(.38,r['confidence'])
            if key in ('profileOpening','apexShift'):r['confidence']=0.
            r['sources']=existing or ['template']
    profiles={k:{'prior':True,**q['profile']} for k,q in prior['motion'].items() if q['profile']}
    return dict(profiles=profiles,captureMode='compact',priorSha256=digest(TEMPLATE),
                jawPrior={k:q['jaw'] for k,q in prior['motion'].items() if q.get('jaw')},
                pairedEnamel=pair,
                observed=list(REAL),inferred=list(prior['motion']))


def jaw_targets(records,poses):
    """Use a shared rigid transform where an inferred lip pose needs one.

    Limit transport for contacts which only some of the cameras observed.
    Keep the default driver if disagreement approaches a fifth of a stroke.
    The supported stretch pose has its own independent inverse projection.
    """
    for key,row in records.items():
        if key in REAL or key not in poses or row['count']<2:continue
        requested=poses[key].get('jawOpen',0.)
        if not requested:continue
        weight=ramp(.21,.036,row['spread'])*min(1.,row['count']/row['subjects'])
        if weight<.05:continue
        amount=np.clip(requested+weight*np.clip(row['delta'],-.335,.24),0.,1.)
        yield '__'+key,(requested,amount)


def tongue_targets(fit):
    """Keep projected and inferred tongue traces local to the oral solve."""
    if fit.identity.get('captureMode')!='compact':return fit
    result=targets(fit)
    study=result.studies['stretch'].copy()
    m=study['mouth']=study['mouth'].copy()
    if trace:=m.get('pairedEnamel',{}).get('blade'):
        m.update(regions={'tongue':trace['rows']},tongueFraction=trace['fraction'])
        result.studies['stretch']=study
    for key,motion in read_prior()['motion'].items():
        if not (trace:=motion.get('tongue')):continue
        m=result.studies[key]['mouth']
        top,base=np.asarray(m['lips'])[1:3,20]
        rows=np.array(trace['rows'])
        if top-base<8.5 or len(rows)<8:continue
        rows[:,1:]=base+np.clip(rows[:,1:],-.09,1.08)*(top-base)
        m.update(regions={'tongue':rows},tongueFraction=trace['fraction'])
    return result


def support_arc(b,c,record):
    """Do not compound the subject's smile at rest with an open smile.

    Only limit the symmetric rise exceeding the available distribution.
    Preserve the gap at the centre, turn both margins into a single corner
    and keep the lower cushion free near the teeth.
    """
    if not record:return b,c
    upper=.5*(b+b[::-1])-b[20]
    bound=np.asarray(record['median'])+.63*np.asarray(record['spread'])+.12
    delta=np.clip(upper-bound,0.,2.15)*.85
    b=b-delta
    c=c-delta*ramp(.36,.92,abs(np.linspace(-1.,1.,len(b))))
    return b,np.minimum(c,b)


def targets(fit):
    """Augment only a shallow solver copy. The render and reports see real data."""
    if fit.identity.get('captureMode')!='compact':return fit
    if fit.identity['priorSha256']!=digest(TEMPLATE):
        raise ValueError('The motion template changed. Rebuild the compact fit.')
    fit=copy(fit)
    fit.studies=fit.studies.copy()
    neutral=fit.studies['neutral']
    m=neutral['mouth']
    A,B,C,E=np.asarray(m['lips'])
    center=.5*(m['left']+m['right'])
    rim=.5*(B+C)
    fade=ramp(1.,.82,np.abs(np.linspace(-1.,1.,len(B))))
    stretch=fit.studies.get('stretch',{}).get('mouth',{})
    import smile_transfer
    library=read_prior()['motion']
    bounds=smile_transfer.support(fit.studies,library)
    for key,motion in library.items():
        if key in fit.studies:raise ValueError('Motion prior tried to replace observation '+key)
        shift,scale=motion['position']
        width=m['width']*scale
        if key in ('gentle','full','laugh') and 'cornerInsetMm' in stretch:
            # The smile and the stretch share corner travel. Blend personal
            # travel with the median ratio and keep every smile wider than
            # neutral. Pursed lips and speech own separate trajectories.
            travel=max(0.,stretch['width']-m['width'])
            proposal=m['width']+travel*min(1.05,max(0.,(scale-1.)/.25))
            width+=.72*np.clip(proposal-width,-5.,4.)
        ua,b,c,le=np.array(motion['lips'])
        # Bound the inner and outer margins, including the shared corner.
        gap=np.maximum(b-c,0.)
        mid=rim+.5*(b+c)
        b,c=mid+.5*gap,mid-.5*gap
        b,c=support_arc(b,c,motion.get('upperArc'))
        aperture=float(gap[20])
        if key in ('gentle','full','laugh') and bounds is not None:
            previous=b[20]
            width,b,c=smile_transfer.limit(bounds,width,b,c,rim)
            if b[20]!=previous:aperture=float(b[20]-c[20])
        a=b+np.maximum(ua+A-B,.24*fade)
        e=c-np.maximum(le+C-E,.24*fade)
        mouth=dict(width=width,left=center+shift-width*.5,right=center+shift+width*.5,
                   aperture=aperture,lips=np.array([a,b,c,e]).tolist(),confidence=0.)
        fit.studies[key]=dict(prior=True,mouth=mouth,landmarks=neutral['landmarks']+np.array(motion['deltas']))
    return fit
