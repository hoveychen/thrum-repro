"""Distill relative expression motion from completed full captures, offline.

This produces a shared template, never a set of substitute reference images.
Only neutral-relative changes and a robust aggregate of the hidden anatomy
are retained. Production builds do not need the training capture directories.
"""
from pathlib import Path
import argparse, sys, json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from character_fit import clean
from observations import load
from conform import conform
from capture_set import roster,digest
from review import fingerprint

REGIONS={
    'jaw': 'angle glide',
    'teeth': 'enamelTone coveredLight lowerOpen lowerLight midline biteRise visibleArchWidth upperSize upperCurve lowerSize lowerCurve upperEdge lowerEdge overjet spacing anteriorAdvance inclination',
    'tongue':'relativeLight dorsalLine crossSection visibleEnvelope setback sulcus',
    'gums':'pigment scallop thickness',
}
BASE=('neutral','stretch','compress','blink')


def jaw_prior(samples,key):
    """Keep the typical excursion of the rigid lower arch and its spread.

    The control is the same for every subject. Store the excursion relative
    to that control. Missing teeth in an image are not evidence of contact.
    """
    rows=[spec['jawSamples'][key] for _,spec in samples if key in spec['jawSamples']]
    if len(rows)<2:return {}
    delta=np.array([row['excursion']-row['control'] for row in rows])
    center=np.median(delta)
    return dict(delta=float(center),count=len(rows),subjects=len(samples),
                spread=float(np.percentile(abs(delta-center),75)))


def corner_travel(samples):
    """Distil travel relative to each sitter's own resting mouth."""
    data={}
    for key in ('full','gentle','laugh','jaw'):
        values=[]
        for poses,spec in samples:
            depth=spec['regions']['lips'].get('cornerDepth',{}).get('value',{})
            if not all(k in depth for k in ('neutral',key)):continue
            width=poses['stretch']['mouth']['width']-poses['neutral']['mouth']['width']
            if width<2.:continue
            values.append([depth[key]-depth['neutral'],width])
        if len(values)<max(2,.6*len(samples)):continue
        travel,width=np.asarray(values).T
        center=np.median(travel)
        data[key]=dict(deltaMm=float(center),spreadMm=float(np.median(abs(travel-center))),
                       stretchMm=float(np.median(width)),count=len(values))
    return data


def smile_arc(samples,key):
    """Keep the typical slope of an exposed upper lip independent of rest."""
    if key not in ('full','gentle','laugh'):return {}
    rows=[d[key]['mouth'] for d,_ in samples]
    arcs=np.asarray([m['lips'][1] for m in rows if m['confidence']>.62 and m['aperture']>3.])
    if len(arcs)<2:return {}
    arcs-=arcs[:,20:21]
    # The paired arc protects a minor asymmetry in the subject's own
    # resting seam. Only the common curvature is constrained.
    arcs=.5*(arcs+arcs[:,::-1])
    med=np.median(arcs,0)
    return dict(median=med.round(4),spread=np.median(abs(arcs-med),0).round(4))


def tongue_prior(samples,key):
    """Pool only visible dorsal contours relative to the moving lip aperture."""
    data=[]
    for poses,_ in samples:
        m=poses[key]['mouth']
        strip=np.array(m.get('regions',{}).get('tongue',[]))
        if len(strip)<8 or m.get('tongueFraction',0.)<.08 or m['aperture']<8.5:continue
        hi,lo=np.asarray(m['lips'])[1:3,20]
        if hi-lo<7. or np.ptp(strip[:,0])<8.:continue
        x=np.linspace(*np.percentile(strip[:,0],[3,97]),45)
        edge=np.stack([(np.interp(x,strip[:,0],h)-lo)/(hi-lo) for h in strip[:,1:].T],1)
        data.append((np.c_[x,edge],m['tongueFraction']))
    if len(data)<max(2,len(samples)*.6):return {}
    return dict(rows=np.median([a for a,_ in data],0).round(5),
                fraction=float(np.median([b for _,b in data])),count=len(data))


def fit_template(names):
    from corner_profile import KEYS,observed,shared,lining_observation,lining_prior
    import jaw_return
    corners=[]
    linings=[]
    lower=[]
    samples=[]
    training={}
    for name in roster(names):
        fit=conform(name,prior=True)
        poses=load(fit)
        spec=json.loads((fit.d/'identity.json').read_text())
        if set(poses)!=set(spec['expressions']) or len(poses)!=19:
            raise ValueError(f'{name} needs a complete fit')
        print(name,len(poses),'registered expressions',flush=True)
        training[name]=dict(capture=fingerprint(fit.d)[0],identity=digest(fit.d/'identity.json'))
        samples.append((poses,spec))
        fit.studies=poses
        corners.append({key:observed(fit,key) for key in KEYS})
        linings.append(lining_observation(fit))
        lower.append(jaw_return.observation(fit))
    if len(samples)<3:raise ValueError('Use at least three completed captures')
    def aggregate(func):return np.median([func(*s) for s in samples],axis=0)
    regions={}
    for group,names in REGIONS.items():
        fields=regions[group]={}
        for name in names.split():
            field=samples[0][1]['regions'][group][name]
            val=aggregate(lambda _,s:s['regions'][group][name]['value'])
            fields[name]=dict(unit=field['unit'],value=val)
    def relative(d,k):
        n=d['neutral']['mouth']
        m=d[k]['mouth']
        a,b,c,e=np.array(m['lips'])
        A,B,C,E=np.array(n['lips'])
        # Preserve the individual resting contact and scale of each lip.
        base=.5*(B+C)
        return np.stack((a-b-(A-B), b-base, c-base, c-e-(C-E)))
    def position(d,k):
        a,b=[d[v]['mouth'] for v in ('neutral',k)]
        return [(b['right']+b['left']-a['right']-a['left'])*.5,b['width']/a['width']]
    motion={}
    for k in samples[0][0]:
        if k in BASE:continue
        landmarks=aggregate(lambda d,_:d[k]['landmarks']-d['neutral']['landmarks'])
        curves=aggregate(lambda d,_:relative(d,k))
        profile={}
        if all('projectionDeltaMm' in s['profiles'].get(k,{}) for _,s in samples):
            profile['projectionDeltaMm']=aggregate(lambda d,s:s['profiles'][k]['projectionDeltaMm'])
        motion[k]=dict(deltas=landmarks.round(4),lips=curves.round(4),
                       position=aggregate(lambda d,_:position(d,k)),profile=profile,
                       jaw=jaw_prior(samples,k),tongue=tongue_prior(samples,k),
                       upperArc=smile_arc(samples,k))
    return clean(dict(version=1,coordinateSystem='pupil-centred mm',statistic='median',training=training,
                      regions=regions,motion=motion,corners=shared(corners),cornerTravel=corner_travel(samples),
                      lining=lining_prior(linings),lowerProfile=jaw_return.aggregate(lower)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('subjects',nargs='+')
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    prior=fit_template(opt.subjects)
    opt.out.write_text(json.dumps(prior,separators=(',',':'),allow_nan=False)+'\n')
    print(opt.out,digest(opt.out))
