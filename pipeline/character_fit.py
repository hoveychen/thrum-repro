"""Calibrate cameras, author an editable anatomical specification, fit the neutral cage.
Run once per capture, and again after any changes to overrides.json.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy import sparse
import cv2,json,sys
from base import unit,ramp
from conform import conform,islands,neighbor,EAR_ROOT,mirror,UPPER,LOWER
from observations import load,SAMPLES
from multifit import solve,mask_rgb,calibration
from cameras import project
from raster import read
from occlusal import infer

def value(fit,key,default=None):
    if not fit.identity:return default
    group,item=key.split('.')
    rec=fit.identity['regions'].get(group,{}).get(item)
    return (rec['override'] if rec.get('override') is not None else rec['value']) if rec else default

def angle(p):
    return float(np.degrees(np.arctan2(p[1],abs(p[0]))))

def clean(t):
    if isinstance(t,dict):return {k:clean(v) for k,v in t.items()}
    if isinstance(t,(np.ndarray,list,tuple)):return [clean(i) for i in t]
    if isinstance(t,(float,np.floating)):return round(float(t),7)
    if isinstance(t,np.integer):return int(t)
    return t

def side_profiles(fit,poses):
    cam=calibration(fit,'west')
    px=cam[2]/100
    cy=project(fit.v[[474]],cam)[0,1]
    from mandible import motion_evidence,compare_arc
    y=np.linspace(-89,82,685)
    files={'neutral':fit.d/'scan/west.png'}
    for label in ('parted','pucker','jaw','full'):
        file=fit.d/'performance'/(label+'-profile.png')
        if file.is_file() and label in poses:files[label]=file
    masks={key:mask_rgb(read(file)) for key,file in files.items()}
    landmarks=poses['neutral']['landmarks']
    arcs=motion_evidence(fit.d,.5*(landmarks[397,0]-landmarks[172,0]),px,masks)
    def outline(m):
        front=(1023.5-m.argmax(1))/px
        return np.interp(cy-px*y,np.arange(len(front)),gaussian_filter1d(front,2.4))
    neutral=outline(masks['neutral'])
    out={}
    if 'neutral' in arcs:
        out['neutral']={'chin':{k:v for k,v in arcs['neutral'].items() if k!='support'}}
    for label in files:
        if label=='neutral':continue
        ref=outline(masks[label])
        fixed=y>38
        samples=np.linspace(-3,3,49)
        cost=[]
        for dy in samples:
            d=np.interp(y[fixed]+dy,y,ref)-neutral[fixed]
            cost.append(np.median(abs(d-np.median(d))))
        shift=samples[np.argmin(cost)]
        z=np.interp(y+shift,y,ref)
        shiftZ=np.median((z-neutral)[fixed])
        z-=shiftZ
        m=poses[label]['mouth']
        upper,lower=np.array(m['lips'])[1:3,20]-poses['neutral']['mouth']['lips'][1][20]
        def tip(arr,start,end):
            return arr[(y>start)&(y<end)].max()
        evidence={'method':'prior'}
        chin_z=-8. if label=='jaw' else 0.
        if label in arcs and 'neutral' in arcs:
            cur=arcs[label]
            dz,support=compare_arc(arcs['neutral'],cur,shift,shiftZ)
            chin_z=dz/px-shiftZ
            evidence=dict(method='lip-masked arc',supportDeltaMm=support,
                          **{k:v for k,v in cur.items() if k!='support'})
        delta=[tip(z,upper-.8,min(upper+8.,15.))-tip(neutral,0,9),
               tip(z,lower-10,lower+.8)-tip(neutral,-10,0),chin_z]
        out[label]={'projectionDeltaMm':delta,'alignmentMm':min(cost),'shiftYmm':shift,'shiftZmm':shiftZ,'chin':evidence}
    return out

def dimensions(fit,poses,report,overrides,compact=False):
    v=fit.v
    rel=100*(v-[0,fit.eye_y,fit.eye_z])
    head=np.unique(islands()[0][islands()[2]==0])
    x,y,z=rel[head].T
    p=poses['neutral']['landmarks']
    mouth=poses['neutral']['mouth']
    regions={}
    def add(key,val,units,confidence,sources,control=False,limits=None):
        group,name=key.split('.')
        override=overrides.get(key)
        if override is not None:
            if not control:raise ValueError('Measured field is read-only. Choose an editable control: '+key)
            q=np.asarray(override,float)
            if np.shape(val)!=q.shape or not np.isfinite(q).all():raise ValueError('Invalid override for '+key)
            if limits is not None and (np.any(q<limits[0]) or np.any(q>limits[1])):raise ValueError('Override out of range for '+key)
        regions.setdefault(group,{})[name]=dict(value=val,unit=units,confidence=confidence,sources=sources.split(),
                 editable=control,override=override,**({'range':limits} if limits else {}))
    front='front mask front.points'
    scan='target.glb scan/face scan/left30 scan/right30 scan/left60 scan/right60'
    sagittal='scan/west scan/east target.glb'
    teeth='mouth-study mouth-mask performance/arches performance/arches-mask'
    lip='performance/lips-0-mask front.points'
    cranium=(y>14)&(abs(x)<75)
    add('cranium.width',np.ptp(x[cranium]),'mm',.81,scan+' scan/back scan/above')
    add('cranium.length',np.ptp(z[cranium]),'mm',.77,sagittal+' scan/above')
    add('cranium.height',y.max()-p[152,1],'mm',.82,front+' scan/above')
    def limit(a,b):return np.percentile(z[(abs(x)<23)&(y>a)&(y<b)],97)
    add('cranium.foreheadSlope',np.degrees(np.arctan2(limit(12,30)-limit(45,64),34)),'deg',.66,sagittal)
    add('eyes.spacing',fit.cfg.get('pupilSpanMm',62.5),'mm',.42,'recipe.pupilSpanMm')
    from pupil import metrics,gaze_studies
    optics=metrics(fit)
    from portrait_anchor import direct
    casting=direct(fit,optics)
    eye_source=front
    if casting:
        report['eyeAnchor']=casting
        eye_source+=' concept concept.points'
    qa,qb=optics['support']
    add('eyes.irisRadius',optics['irisRadius'],'mm',qa,front,True,[4.96,6.61])
    add('eyes.pupilRadius',optics['pupilRadius'],'mm',qb,eye_source,True,[1.15,3.18])
    add('eyes.irisColor',optics['irisColor'],'sRGB',qa,front+' stroma')
    add('eyes.pupilShift',optics['pupilShift'],'mm',min(qa,qb),front,True,[-.54,.54])
    add('eyes.focus',optics['focus'],'deg',min(qa,qb),eye_source,True,[-4.,4.])
    turns=gaze_studies(fit,poses,optics['irisRadius'])
    add('eyes.expressionPitch',turns,'deg',min(.78,qa),' '.join(['front']+['performance/'+k for k in turns]))
    add('eyes.fill',optics['fill'],'ratio',qa*.76,front,True,[0.,1.])
    widths=np.array([p[133,0]-p[33,0],p[263,0]-p[362,0]])
    add('eyes.openingWidth',widths,'mm',.89,front)
    add('eyes.tilt',[angle(p[33]-p[133]),angle(p[263]-p[362])],'deg',.8,front)
    aperture=np.array([p[145,1]-p[159,1],p[374,1]-p[386,1]])
    # Keep corneal apex fixed when changing sphere radius.
    radii=np.clip(100*fit.eyes[0][1][0]+.098*(widths-25.6),12.8,13.85)
    add('eyes.radius',radii,'mm',.48,front+' scan/left30 scan/right30',True,[12.55,14.05])
    from orbital_profile import profile_fit
    shift,apertures=profile_fit(fit)
    add('eyes.apexShift',shift,'mm',.59 if min(apertures) else .24,'scan/east-mask scan/west-mask',True,[-2.2,1.25])
    add('eyes.profileOpening',apertures,'mm²',.61 if min(apertures) else .16,'scan/east-mask scan/west-mask')
    chosen_r=overrides.get('eyes.radius',radii)
    chosen_s=overrides.get('eyes.apexShift',shift)
    centres=[(center-[0,fit.eye_y,fit.eye_z])*100+[0.,0.,r[0]*100.-chosen_r[i]+chosen_s[i]]
             for i,(center,r,l) in enumerate(fit.eyes[::-1])]
    add('eyes.centres',centres,'mm',.64,front+' '+scan)
    add('eyes.lidThickness',np.clip(.95+(.045*(10+aperture)),.77,1.14),'mm',.43,'closed mask',True,[.66,1.4])
    add('cheeks.zygomatic',[rel[mirror()[11788]],rel[11788]],'mm',.72,scan)
    add('cheeks.projection',np.percentile(z[(abs(x)>31)&(abs(x)<49)&(y<-15)&(y>-32)],93),'mm',.70,scan)
    add('cheeks.padOffset',0.,'mm',.52,scan,True,[-3,3])
    add('nose.tip',rel[294],'mm',.88,front+' '+sagittal)
    add('nose.bridge',rel[135],'mm',.80,front+' '+sagittal)
    if len(report.get('nostrils',[]))==2:
        for label in ('width','height'):
            add('nose.aperture'+label.title(),[r[label] for r in report['nostrils']],'mm',
                .72,'front front-normal scan/below scan/below-normal')
    add('nose.wingWidth',p[327,0]-p[98,0],'mm',.76,'front.points scan/below')
    add('nose.projectionOffset',0.,'mm',.75,sagittal,True,[-2.,2.])
    add('nose.tipLift',0.,'mm',.75,sagittal,True,[-4.,4.])
    add('chin.width',p[378,0]-p[149,0],'mm',.67,front+' scan/below')
    add('chin.offsetFromLip',rel[733]-rel[493],'mm',.74,sagittal)
    add('chin.projectionOffset',0.,'mm',.71,sagittal,True,[-3.,3.])
    a,b,c,e=np.asarray(mouth['lips'])[:,20]
    add('lips.width',mouth['width'],'mm',mouth['confidence'],lip,True,[37,75])
    add('lips.upperHeight',a-b,'mm',.85,lip,True,[2.8,16])
    add('lips.lowerHeight',c-e,'mm',.85,lip,True,[4,19])
    add('lips.curvature',mouth['lips'][1][::4],'mm',.83,lip)
    add('lips.projection',rel[[455,496],2],'mm',.74,sagittal)
    add('lips.separation',mouth['aperture'],'mm',.96,lip)
    if 'seam' in mouth:
        add('lips.centralNotch',mouth['seam']['notch'],'mm',.78,'front performance/lips-0-mask')
    add('lips.contactOffset',0.,'mm',.7,lip,True,[-.55,.55])
    pivot=100*(np.mean(v[np.array(EAR_ROOT[2:6])],axis=0)-v[474])
    pivot=np.array([0,pivot[1]-14.6,pivot[2]+22.9])
    cheek_width=p[397,0]-p[172,0]
    add('jaw.hinge',pivot,'mm',.42,sagittal+' performance/jaw-profile',True)
    add('jaw.width',cheek_width,'mm',.71,'front.points scan/below')
    add('jaw.gonialAngle',90+abs(angle(p[378]-p[397])),'deg',.47,'front.points scan/below')
    if compact:
        from compact_fit import complete
        return dict(version=1,subject=fit.d.name,regions=regions,registration=report,
                    coordinates='Model mm relative to the pupil midpoint. +Y up, +Z forward.',
                    scale='Assumed pupil span. Hidden anatomy and unobserved motion use the motion template.',
                    **complete(fit,regions,add))
    profiles=side_profiles(fit,poses)
    from returns import envelope
    rim=envelope(fit)
    lateral='performance/rim-profile-mask performance/rim-oblique-mask'
    for k,data in rim.items():
        profiles.setdefault(k,{})['rim']=data
    corner={k:data['cornerDepth'] for k,data in rim.items() if 'cornerDepth' in data}
    for k,x0 in (('closedSmile','gentle'),('stretch','laugh'),('E','gentle'),('U','pucker'),('O','pucker')):
        if k not in corner and x0 in corner:
            corner[k]=.65*corner[x0]+.35*corner.get('neutral',corner[x0]) if k in ('closedSmile','O') else corner[x0]
    if corner:add('lips.cornerDepth',corner,'mm',.71,lateral)
    if 'jaw' in rim and 'profile' in rim['jaw']:
        behind=rim['jaw']['profile'].get('lowerTooth')
        if behind is not None:add('jaw.openIncisor',behind,'mm',.49,lateral)
    # Estimate hinge travel from jaw aperture and the projection of the chin.
    jaw=poses['jaw']['mouth']
    opening=np.clip(.52*jaw['aperture']+.48*poses['stretch']['mouth']['aperture'],20,30)
    rot=np.clip(np.arcsin((opening*.9+1.9)/(-pivot[2]-14)),.243,.354)
    deg=np.degrees(.66*rot+.34*fit.cfg['dentition']['jawAngle'])
    chinZ=profiles.get('jaw',{}).get('projectionDeltaMm',[0,0,-8])[2]
    add('jaw.angle',deg,'deg',.52,'performance/jaw performance/jaw-profile stretch',True,[12,25])
    add('jaw.glide',[0,fit.cfg['dentition']['jawGlide'],np.clip(3.3+.29*(chinZ+8),1.2,5.1)],'mm',.44,'performance/jaw-profile performance/rim-profile-mask scan/west',True)
    add('jaw.trajectory',[],'fraction, mm down, mm forward',.49,'performance/jaw-profile '+lateral)
    dental=infer(fit,poses)
    from oral_fields import priors
    evidence=priors(fit,poses,dental)
    sources='performance/lips-0-mask performance/lips-1-mask performance/lips-2-mask'
    from crown_study import enamel_light,reflectance
    tone=reflectance(fit)
    oral_refs='performance/full performance/laugh performance/jaw stretch performance/lips-0-mask'
    add('teeth.enamelTone',tone['enamel'],'sRGB',.75,oral_refs,True,[68,252])
    add('teeth.coveredLight',tone['upperJaw'],'ratio',.64,oral_refs,True,[.42,1.])
    add('teeth.lowerOpen',tone['lower'],'ratio',.63,oral_refs,True,[.48,1.13])
    add('tongue.relativeLight',tone['tongue'],'ratio',.54,oral_refs,True,[.12,.78])
    from tongue import cleft,roll_evidence
    groove=cleft(fit)
    field_refs=oral_refs+' performance/A performance/lips-0-normal performance/lips-1-normal performance/lips-2-normal performance/lips-0-depth performance/lips-1-depth performance/lips-2-depth'
    add('tongue.dorsalLine',groove['shape'],'midpoint mm, width mm, contrast',.48 if len(groove['observations'])>=2 else .12,field_refs)
    add('tongue.dorsalSamples',groove['observations'],'model mm, slope and relative contrast',.44,field_refs)
    roll=roll_evidence(fit)
    add('tongue.crossSection',roll['shape'],'fraction of half width, outward slope',
        min(.76,.205*len(roll['observations'])),field_refs)
    add('tongue.crossSamples',roll['observations'],'paired normal slopes and support',.5,field_refs)
    add('teeth.lowerLight',enamel_light(fit),'ratio',.66,'performance/full performance/laugh performance/gentle stretch',True,[.36,1.])
    add('teeth.contacts',dental['contacts'],'mm in front view',.81,sources+' performance/full performance/gentle stretch performance/laugh')
    good=[s['x'][3] for s in dental['contacts'].values() if s['confidence']>.62]
    old=fit.cfg['dentition'].get('midline',0.)
    offset=np.median(good)-.5*(mouth['left']+mouth['right']) if len(good)>=2 else old
    midline=old+.9*np.clip(offset-old,-1.15,1.15)
    add('teeth.midline',midline,'mm from lip origin',.84 if len(good)>=2 else .32,
        'performance/full performance/laugh performance/gentle stretch',True,[-2.8,2.8])
    add('teeth.biteRise',evidence['rise'],'mm',.59,sources+' performance/rim-oblique performance/rim-oblique-mask',True,[0.,3.4])
    add('teeth.crownRelief',evidence['enamel'],'mm',.51,teeth+' performance/arches-depth performance/arches-normal performance/mouth-study-depth performance/mouth-study-normal')
    add('teeth.visibleArchWidth',evidence['width'],'mm',.65,sources,True,[41.,56.])
    add('tongue.visibleEnvelope',evidence['tongue'],'mm',.56,sources+' mouth-study mouth-mask',True,[3,44])
    from lingual import evidence as tongue_evidence
    guide=tongue_evidence(fit)
    add('tongue.setback',guide['setback'],'mm behind lower incisor',guide['confidence'],'performance/rim-profile-mask performance/jaw-profile',True,[3.5,17.])
    add('tongue.sulcus',1.0,'ratio',.42,'performance/mouth-study-normal performance/mouth-study-depth',True,[.4,1.8])
    for k in ('upper','lower'):
        add('teeth.'+k+'Size',dental[k],'mm',.81 if k=='upper' else .65,teeth+(' performance/full performance/gentle stretch performance/laugh' if k=='upper' else ''),True,[3.2,13])
        add('teeth.'+k+'Curve',dental[k+'Curve'],'rad/mm, rad/mm, mm',dental['curveConfidence'][int(k=='lower')],teeth,True)
    add('teeth.curveResidual',dental['curveErrors'],'mm',.54,teeth)
    for key,limits in [('upperEdge',[-6,0]),('lowerEdge',[-3,3]),('overjet',[2,5]),('spacing',[0,.75])]:
        add('teeth.'+key,dental[key],'mm',.68,teeth+' performance/lips-0-mask',True,limits)
    add('teeth.recess',fit.cfg['dentition']['recess'],'mm',.5,'recipe.dentition performance/parted-profile',True,[6,13])
    recess=fit.cfg['dentition']['recess']
    roll=profiles.get('full',{}).get('projectionDeltaMm',[-2.,-3.,0])[0]
    prior=np.clip(.45*recess+.65+.22*(roll+2),2.65,4.8)
    observed=[item['profile']['upperTooth'] for item in rim.values() if item.get('profile',{}).get('upperTooth') is not None]
    observed=[i for i in observed if -9.<i<1.]
    if observed:
        # Projected anterior enamel relative to the seal. Compensate for
        # arch curvature, the fitted enamel sag and incisor inclination.
        edge_z=np.median(observed)
        add('teeth.profileDepth',edge_z,'mm',.64,lateral)
        requested=edge_z+recess+.34+1.44*(1.-fit.cfg['age'])+.91
        prior+=np.clip(.83*(requested-prior),-2.1,3.61)
    add('teeth.anteriorAdvance',prior,'mm',.61,'performance/full-profile performance/parted-profile performance/arches '+lateral,True,[0,10])
    add('teeth.crownExtension',[0.]*14,'mm',.71,'performance/lips-0-mask performance/lips-1-mask performance/lips-2-mask',True,[-.6,1.4])
    add('teeth.edgeRefinement',[0.]*28,'mm',.62,sources+' performance/rim-oblique performance/rim-oblique-mask',True,[-1.6,1.6])
    add('teeth.inclination',dental['angle'],'deg',.42,'performance/arches',True,[-5,15])
    add('gums.pigment',dental['gum'],'linear RGB',.77,teeth,True,[0,1])
    add('gums.scallop',dental['gingivalScallop'],'fraction',.51,teeth,True,[.09,.32])
    add('gums.thickness',dental['thickness'],'mm',.42,teeth,True,[.55,1.45])
    add('gums.exposure',poses['full']['mouth'].get('gumFraction',0),'fraction',.7,'performance/lips-0-mask')
    for key,k in [('closed','closedSmile'),('gentle','gentle'),('smile','full'),('laugh','laugh'),('pucker','pucker')]:
        study=poses[k]
        m=study['mouth']
        l=study['landmarks']-p
        add('softTissue.'+key,[m['width'],m['aperture'],*l[[50,280],1]],'mm',m['confidence'],'performance/'+k+' performance/'+k+'-oblique')
    from follicles import estimate
    fibre=estimate(fit)
    add('softTissue.fibres',fibre,'relative support',fibre['confidence'],'performance/lips-0 performance/lip-detail front.points')
    add('softTissue.cheekGain',1,'ratio',.68,'performance/full performance/laugh',True,[.5,1.5])
    add('softTissue.lipGain',1,'ratio',.77,'performance/lips-0-mask',True,[.7,1.3])
    add('softTissue.creaseGain',1,'ratio',.57,'compress-normal stretch-normal',True,[.2,1.65])
    extra=set(overrides)-{k+'.'+name for k,fields in regions.items() for name in fields}
    if extra:raise ValueError('Unknown anatomical controls '+str(extra))
    return {'version':1,'subject':fit.d.name,'regions':regions,'profiles':profiles,'registration':report,
        'coordinates':'Model mm. Origin at eye midpoint on first corneal plane, +Y up, +Z forward. Jaw and teeth relative to upper lip 474. Paired values in image order.',
        'scale':'Assumed pupil span. Measurements and confidence are estimates for artistic use. Hidden tissue is inferred.'}


def neutral(fit):
    v=fit.v
    rel=100*(v-[0,fit.eye_y,fit.eye_z])
    x,y,z=rel.T
    get=lambda k:value(fit,k)
    face=ramp(-34,-8,z)
    v[:,2]+=.01*face*(get('cheeks.padOffset')*np.exp(-((abs(x)-36)/20)**2-((y+26)/16)**2)
          +get('nose.projectionOffset')*np.exp(-(x/13)**2-((y-rel[294,1])/15)**2)
          +get('chin.projectionOffset')*np.exp(-(x/20)**2-((y-rel[733,1])/14)**2))
    # Rotate the tip and columella about the dorsum. The wings follow less.
    above=y>rel[294,1]
    v[:,1]+=.01*get('nose.tipLift')*ramp(rel[294,2]-24,rel[294,2]-6,z)*np.exp(
        -.5*(x/11)**2-.5*((y-rel[294,1])/np.where(above,15,9))**2)
    m=fit.studies['neutral']['mouth']
    outer,upper,lower,base=np.array(m['lips'])
    seam=(upper+lower)*.5
    middle=(m['right']+m['left'])*.5
    half=get('lips.width')*.5
    W=neighbor(len(v),islands()[0])
    fixed=np.zeros(len(v),bool);change=np.zeros_like(v)
    # Use the actual wet line in the reference instead of a parabola
    # through only the corners and centre. Join both sides at one seam.
    for sign in (-1,1):
        for ring in (UPPER,LOWER):
            idx=np.array(ring) if sign>0 else mirror()[ring]
            s=(rel[idx,0]-rel[idx[0],0])/max(1.,abs(rel[idx[-1],0]-rel[idx[0],0]))
            ty=np.interp(s,SAMPLES,seam)+get('lips.contactOffset')
            tx=middle+s*(half+.34)
            cross=(.112 if ring==LOWER else -.112)*ramp(1,.73,abs(s))
            change[idx,0]=(tx-rel[idx,0])*.008
            change[idx,1]=(ty+cross-rel[idx,1])*.01
            fixed[idx]=True
        # The vermilion peak and lower pad are independent of the contact.
        for points,contour,k in (([455,7214],outer,'upperHeight'),([496,7245],base,'lowerHeight')):
            idx=np.array(points) if sign>0 else mirror()[points]
            s=(rel[idx,0]-middle)/half
            h=np.interp(s,SAMPLES,contour-seam)*get('lips.'+k)/max(.1,abs((contour-seam)[20]))
            ty=h+np.interp(s,SAMPLES,seam)+get('lips.contactOffset')
            change[idx,1]=.0076*(ty-rel[idx,1])
            fixed[idx]=True
    correction=change.copy()
    for _ in range(34):
        correction=.943*(W@correction)
        correction[fixed]=change[fixed]
    v+=correction

def apply(fit,compact=False):
    file=fit.d/('compact-fit.json' if compact else 'identity.json')
    spec=fit.identity=json.loads(file.read_text())
    fit.studies=load(fit)
    adjust=json.loads((fit.d/('compact-neutral.json' if compact else 'neutral-fit.json')).read_text())
    if spec['version']!=1 or adjust['topology']!='HM08':raise ValueError('Unknown identity format')
    v=fit.v
    idx=np.array(adjust['vertices'],int)
    offset=np.array(adjust['deltaMm'])*.01
    v[idx]+=offset
    fit.camera_cage[idx]+=offset
    from articulation import vestibule
    lip,weight,delta=vestibule(fit)
    fit.v[lip]+=.01*delta
    fit.camera_cage[lip]+=.01*delta
    for i,(center,rad,lid) in enumerate(fit.eyes):
        radius=value(fit,'eyes.radius')[1-i]*.01
        from orbital_profile import move_socket
        offset=value(fit,'eyes.apexShift')[1-i]
        move_socket(fit,center,offset)
        shift=rad[0]-radius+offset*.01
        fit.eyes[i]=(center+[0,0,shift],np.full(3,radius),lid)
    configure_bite(fit)

def configure_bite(fit):
    cfg=fit.cfg['dentition']
    cfg['crownExtension']=value(fit,'teeth.crownExtension',[0.]*14)
    cfg['edgeRefinement']=value(fit,'teeth.edgeRefinement',[0.]*28)
    cfg['midline']=value(fit,'teeth.midline',cfg.get('midline',0.))
    if 'upperMidline' in fit.identity['regions']['teeth']:
        cfg['upperMidline']=value(fit,'teeth.upperMidline')
    cfg['advance']=value(fit,'teeth.anteriorAdvance',0.)
    cfg['relief']=value(fit,'teeth.crownRelief',{})
    cfg['biteRise']=value(fit,'teeth.biteRise',1.25)
    cfg['visibleArchWidth']=value(fit,'teeth.visibleArchWidth',50.)
    for k,target in [('jaw.hinge','hinge'),('jaw.glide','glide'),('teeth.recess','recess'),
            ('teeth.spacing','gap'),('teeth.upperEdge','upperEdge'),('teeth.lowerEdge','lowerEdge'),
            ('teeth.inclination','inclination'),('teeth.overjet','overjet'),('gums.pigment','gum'),
            ('gums.thickness','gumThickness'),('gums.scallop','scallop'),('teeth.upperSize','upperSize'),
            ('teeth.lowerSize','lowerSize'),('teeth.upperCurve','upperCurve'),('teeth.lowerCurve','lowerCurve')]:
        cfg[target]=value(fit,k)
    cfg['jawAngle']=float(np.deg2rad(value(fit,'jaw.angle')))

def calibrate_hinge(fit):
    """Tie jaw glide to the projected incisal edge, in lip-seam coordinates.
    Use the *difference* between upper and lower teeth in the same camera
    to cancel camera translation. The jaw stays a single rigid transform.
    """
    from dentition import dentition,jaw_delta,jaw_samples
    cfg=fit.cfg['dentition']
    spec=fit.identity
    data=spec['regions']['jaw']
    from occlusal import crown_fit,crown_exposure
    from profile_bite import observations,refine
    contact=spec['sideContact']=observations(fit)
    correction=spec['regions']['teeth']['edgeRefinement']
    arcade=dentition(fit,{'Head':None},None,0)
    correction['value']=crown_fit(fit,arcade[0]).tolist()
    if correction['override'] is None:
        cfg['edgeRefinement']=correction['value']
        arcade=dentition(fit,{'Head':None},None,0)
    from posterior import calibrate
    plane=spec['bitePlane']=calibrate(fit,arcade[0])
    rise=spec['regions']['teeth']['biteRise']
    if rise['override'] is None:
        cfg['biteRise']=rise['value']=plane['riseMm']
    arches=arcade[0]
    extension=spec['regions']['teeth']['crownExtension']
    if extension['override'] is None and spec['regions']['teeth']['upperSize']['override'] is None:
        change,samples=crown_exposure(fit,arcade)
        cfg['crownExtension']=extension['value']=change.tolist()
        spec['crownExposure']=samples
    # Refit the entire bite after both the cervical line and the posterior
    # slope have changed. The central incisors remain tied to front studies.
    if 'crownExposure' in spec or plane['observations']:
        cfg['edgeRefinement']=[0.]*28 if correction['override'] is None else cfg['edgeRefinement']
        arches=dentition(fit,{'Head':None},None,0)[0]
        if correction['override'] is None:
            cfg['edgeRefinement']=correction['value']=crown_fit(fit,arches,lateral=True).tolist()
            arches=dentition(fit,{'Head':None},None,0)[0]
    plane['final']=calibrate(fit,arches)['observations']
    points=(arches.v-fit.dental_origin)*100
    lower=np.linalg.norm(arches.shapes['jawOpen'],axis=1)>1.e-6
    central=abs(points[:,0])<4.
    high=points[central&~lower]
    low=points[central&lower]
    top=high[high[:,1]<high[:,1].min()+1.8,2].max()
    low=low[low[:,1]>low[:,1].max()-1.8]
    poses=jaw_samples(fit,(points,lower))
    glide=np.array(cfg['glide'],float)
    def incisor(t):
        v=low+jaw_delta(fit,low,t)
        return v[:,2].max()-top
    evidence={}
    for key in ('full','jaw'):
        ref=spec['profiles'].get(key,{}).get('rim',{}).get('profile',{})
        u,l=ref.get('upperTooth'),ref.get('lowerTooth')
        if u is None or l is None or '__'+key not in poses:continue
        fraction=poses['__'+key][1]
        z=incisor(fraction)
        evidence[key]={'relativeToUpperMm':l-u,'beforeMm':z,'fraction':fraction}
        if key=='jaw' and fraction>.22 and data['glide']['override'] is None:
            err=l-u-z
            # At low confidence, keep the chin silhouette as the prior.
            gain=.83/(1+(err/5.)**2)
            correction=gain*err/fraction
            glide[2]=np.clip(glide[2]+np.clip(correction,-3.15,3.54),1.1,8.85)
            cfg['glide']=data['glide']['value']=glide.tolist()
            data['glide']['sources'].append('performance/arches')
    poses=refine(fit,arches,jaw_samples(fit,(points,lower)),contact)
    from front_bite import refine as oral_contact
    poses,spec['frontContact']=oral_contact(fit,arches,poses,contact)
    for key,item in evidence.items():
        item['fraction']=poses['__'+key][1]
        item['afterMm']=incisor(item['fraction'])
    spec['incisorFit']=evidence
    point=low[np.argmax(low[:,1])]
    data['trajectory']['value']=[[t,*list(jaw_delta(fit,point,t)[1:]*[-1.,1.])] for t in np.linspace(0,1,21)]
    spec['incisorOrigin']=point
    # Inferred poses belong only to the final driver. The contact solve
    # above compares photos and must never receive a template as evidence.
    if spec.get('captureMode')=='compact':
        from compact_fit import jaw_targets
        from articulation import pose_weights
        for key,pair in jaw_targets(spec.get('jawPrior',{}),pose_weights()):
            if key[2:] not in fit.studies:poses[key]=pair
    spec['jawSamples']={key[2:]:dict(control=t,excursion=u) for key,(t,u) in poses.items()}

def refit(name,compact=False):
    fit=conform(name,prior=True)
    file=fit.d/'overrides.json'
    overrides=json.loads(file.read_text()) if file.is_file() else {}
    base=fit.v.copy()
    training_views={}
    report=solve(fit,training_views=training_views)
    studies=fit.studies=load(fit)
    if compact and overrides:raise ValueError('Anatomical overrides need a full fitted capture.')
    spec=fit.identity=dimensions(fit,studies,report,overrides,compact)
    neutral(fit)
    # The wet edge is the initial dental landmark. Save it before any
    # refinement of soft tissue. Skin vertices move during expression
    # fitting, whereas the upper arch stays registered to the cranium.
    spec['oralOriginMm']=((fit.v[474]-[0,fit.eye_y,fit.eye_z])*100).round(7).tolist()
    if compact:
        from compact_fit import register_incisors
        register_incisors(spec)
    configure_bite(fit)
    calibrate_hinge(fit)
    from portrait_contour import refine
    spec['registration']['portrait']=refine(fit)
    from chin_pad import neutral as pad
    spec['registration']['chinPad']=pad(fit)
    from submental import neutral as throat
    spec['registration']['submental']=throat(fit)
    from auricle import fit_ears,ear_extent,contain
    extent=ear_extent(fit)
    before_ears=fit.v.copy()
    spec['registration']['auricle']=fit_ears(fit)
    ear_shift=fit.v-before_ears
    # The connected-patch solver already fixes its own external boundary.
    # A second taper would re-compress the row beneath a displaced lobe.
    for sign,view in ((-1,'east'),(1,'west')):
        if 'transport' in spec['registration']['auricle'].get(view,{}):
            ear_shift[sign*before_ears[:,0]>0.]=0.
    from cranial_shell import fit_shell
    spec['registration']['vault']=fit_shell(fit,training_views)
    from portrait_contour import temple
    spec['registration']['temple']=temple(fit)
    from pinna_outline import fit_outline
    spec['registration']['earOutline']=fit_outline(fit)
    from pinna_relief import fit_cartilage
    spec['registration']['cartilage']=fit_cartilage(fit)
    spec['registration']['earFalloff']=contain(fit,extent,ear_shift)
    if compact:
        from compact_fit import regularize_skull
        spec['registration']['skullSupport']=regularize_skull(fit,base,training_views,extent)
    from portrait_anchor import refine as anchor
    spec['registration']['castingContour']=anchor(fit)
    idx=np.flatnonzero(np.linalg.norm(base-fit.v,axis=1)>1.e-8)
    adjustment={'topology':'HM08','vertices':idx.tolist(),'deltaMm':np.round((fit.v-base)[idx]*100,6).tolist()}
    spec['expressions']={k:{'source':v['source'],'alignmentMm':v['alignmentMm'],'obliqueMm':v.get('obliqueMm'),
                          'mouth':{a:b for a,b in v['mouth'].items() if a not in ('lips','regions')}} for k,v in studies.items()}
    files=('compact-neutral','compact-fit') if compact else ('neutral-fit','identity')
    for key,out in zip(files,(adjustment,clean(spec))):
        file=fit.d/(key+'.json')
        text=json.dumps(out,indent=2 if key==files[1] else None,allow_nan=False)+'\n'
        file.with_suffix('.tmp').write_text(text)
        file.with_suffix('.tmp').replace(file)
    print(name,len(idx),'vertices calibrated,',len(studies),'expressions')
    return spec

if __name__=='__main__':
    for name in sys.argv[1:]:refit(name)
