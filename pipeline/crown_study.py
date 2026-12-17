"""Calibrated enamel contacts in registered front studies, at model scale."""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d
from raster import read

def face_patch(fit,record,x,y):
    # Return the original high-resolution RGB, evaluated on the fitting grid.
    src=read(fit.d/record['source'])
    mat=np.array(record.get('mouthMatrix',record['matrix']))
    ij=(np.stack(np.meshgrid(x,y),axis=2)-mat[2])@np.linalg.inv(mat[:2])
    return cv2.remap(src,ij.astype('f'),None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)

def contacts(fit,poses):
    observations={}
    for key in ('gentle','full','laugh','stretch','jaw','E','A'):
        if key not in poses:continue
        shot=poses[key]
        m=shot['mouth']
        e=m.get('upperEdge')
        if not e or m.get('exposure',0.)<3.6:continue
        records=np.asarray(m.get('regions',{}).get('maxilla',[]))
        if len(records)<5:continue
        xs=np.linspace(-22.,22.,529)
        ys=np.linspace(e-.5,e+8.5,109)
        top=np.interp(xs,records[:,0],records[:,1])
        bottom=np.interp(xs,records[:,0],records[:,2])
        band=(ys[:,None]>bottom+.44)&(ys[:,None]<top-.68)
        rgb=face_patch(fit,shot,xs,ys)
        lum=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
        # A contact persists through several rows. Compare a narrow ridge
        # of shadow to enamel either side, to discount staining or a glint.
        diffuse=gaussian_filter1d(lum,12,axis=1)
        local=gaussian_filter1d(lum,1.9,axis=1)
        response=(diffuse-local)/np.maximum(72,diffuse)
        count=band.sum(0)
        val=(response.clip(-.24,.4)*band).sum(0)/np.maximum(27,count)
        center=np.argmax(val-.022*(xs/1.48)**2)
        def peaks(sign):
            x=(xs-xs[center])*sign
            index=np.argmax(val-.045*((x-8.5)/1.8)**2)
            side=np.argmax(val-.045*((x-x[index]-5.96)/1.62)**2)
            tip=np.argmax(val-.032*((x-x[side]-4.66)/1.2)**2)
            return [center,index,side,tip]
        i,j=peaks(-1),peaks(1)
        confidence=float(m['confidence']*np.clip(np.mean(val[[i[0],i[1],j[1]]])/.13,.18,1.))
        observations[key]=dict(x=xs[i[:0:-1]+j].round(3).tolist(),
                               strength=val[i[:0:-1]+j].round(4).tolist(),confidence=round(confidence,3))
    return observations

def dimensions(fit,poses,sizes):
    """From projected proximal contacts back to widths along the curved arch.
    Weak evidence in a side tooth falls back to the separate dental study.
    """
    scans=contacts(fit,poses)
    samples=[x for x in scans.values() if x['confidence']>.45]
    if len(samples)<2:return scans
    x=np.array([item['x'] for item in samples])
    # Median across poses suppresses occasional colour variation in a crown.
    gap=np.diff(x,axis=1)
    pitch=.5*(gap[:,:3][:,::-1]+gap[:,3:])
    projected=np.median(pitch,axis=0)
    old=np.array(sizes[0][:3])
    prior=np.array([.21,.26,.4])+projected/np.array([.975,.953,.803])
    gain=np.array([.961,.76,.226])
    size=old+gain*np.clip(prior-old,[-.62,-.54,-.58],[1.14,.42,.53])
    sizes[0][:3]=np.round(size,4).tolist()
    # Do not widen the posterior row to accommodate the larger central
    # pair. Recover length over the first premolars.
    shift=np.sum(size-old)
    for i,w in ((3,.43),(4,.32),(5,.12)):
        sizes[0][i]-=np.clip(shift,-.69,1.34)*w
    return scans

def lower_only(m):
    """Can the lower cutting edge alone locate the bite in this exposure?"""
    if m.get('upperEdge') is not None or m.get('lowerTip') is None:return False
    if m.get('confidence',0)<.72 or not 1.6<m['aperture']<9.:return False
    if m.get('upperFraction',0)>.02:return False
    band=np.asarray(m.get('regions',{}).get('mandible',[]))
    if band.ndim!=2 or band.shape[1]!=3:return False
    x,y,b=band[abs(band[:,0])<5.4].T
    if len(x)<5 or min(-x.min(),x.max())<2.1:return False
    return bool(np.median(y-b)>.55 and np.median(abs(y-np.median(y)))<.34)


def shift_mouth(shot,shift):
    m=shot['mouth']
    shift=round(float(shift),4)
    M=np.array(shot['matrix'],float)
    M[2,1]+=shift
    shot['mouthMatrix']=M.round(8).tolist()
    m['registrationY']=shift
    m['lips']=(np.array(m['lips'])+shift).round(4).tolist()
    for k,r in m.get('regions',{}).items():
        data=np.array(r,float)
        data[:,1:3]+=shift
        m['regions'][k]=data.round(4).tolist()
    for k in ('lowerTip','upperEdge'):
        if m.get(k) is not None:m[k]=round(m[k]+shift,4)


def register(poses):
    """Separate labial image drift from an actual movement of the maxilla.

    Neutral alignment uses the upper face. Expression generation can still
    displace the teeth vertically. Account for it with one local translation
    of the ENTIRE mouth in that study. Preserve its projection, shape and
    aperture, and leave the whole-face camera for evaluation unchanged.
    """
    stable=[poses[k]['mouth'].get('upperEdge') for k in ('full','gentle','stretch','parted','E') if k in poses]
    stable=[v for v in stable if v is not None]
    if len(stable)<3:return
    center=np.median(stable)
    for shot in poses.values():
        m=shot['mouth']
        if lower_only(m):
            # The upper row is hidden. That sets an upper bound on the
            # wet line's height, not a target for moving the maxilla.
            upper=np.median(np.array(m['lips'])[1,17:24])
            if upper>center+.06:
                shift_mouth(shot,np.clip((center-.21-upper)*m['confidence'],-1.62,0.))
                m['upperOccluded']=True
            continue
        if m.get('upperEdge') is None or m.get('exposure',0)<1.17:continue
        diff=center-m['upperEdge']
        w=np.clip(m['confidence'],.25,.975)
        # Balance rigid enamel against the upper-face registration.
        # A local adjustment should not drag the entire cheek or philtrum.
        w*=np.clip((abs(diff)-.18)/.78,0,1)
        # A long, continuous row has much higher vertical precision
        # than a single partly shown tooth. Accept more of the shift
        # when both incisors supply a consistent visible cutting edge.
        band=np.array(m.get('regions',{}).get('maxilla',[]))
        central=band[abs(band[:,0])<7.8] if len(band) else []
        reliable=0.
        partial=m['exposure']<2.6
        if partial and len(central)<7:continue
        if len(central)>=5:
            h=central[:,1]-central[:,2]
            spread=np.median(abs(central[:,2]-np.median(central[:,2])))
            # A small opening may still reveal a long, precise incisal
            # edge across two teeth. Require two-sided support, even
            # height and low scatter before using a partial band.
            if partial and (spread>.26 or np.median(h)<1.18 or
                    central[:,0].min()>-4.1 or central[:,0].max()<4.1):continue
            reliable=np.clip((np.median(h)-4.5)/2.4,0.,1.)*np.clip((.94-spread)/.47,0.,1.)
        if partial:reliable=.74*np.clip((.31-spread)/.23,0.,1.)
        w*=1.-.41*(1.-reliable)*np.clip((abs(diff)-1.44)/1.07,0.,1.)
        w+=reliable*.59*(1.-w)*np.clip((abs(diff)-.73)/.87,0.,1.)
        # When both central incisors trace a coherent line, the rigid
        # edge is more stable than the moving lip corners. Bound residual
        # drift for a high-confidence, clearly exposed rim.
        if len(central)>=7 and spread<.21 and np.ptp(central[:,0])>=9.:
            w=max(w,.92*np.clip(m['confidence']/.94,0.,1.))
        shift_mouth(shot,np.clip(diff*w,-3.18,3.18))


def annotated(fit,record,observation,width=690,height=319):
    """Overlay contacts, the observed enamel boundary and lip aperture."""
    from PIL import Image,ImageDraw
    m=record['mouth'];s=width/67.
    x0=np.mean([m['left'],m['right']])
    y0=m['upperEdge']+.39*m['exposure']
    x=(np.arange(width)-width*.5)/s+x0
    y=y0-(np.arange(height)-height*.5)/s
    def xy(x,y):return float((x-x0)*s+width*.5),float((y0-y)*s+height*.5)
    patch=Image.fromarray(face_patch(fit,record,x,y))
    layer=Image.new('RGBA',patch.size)
    draw=ImageDraw.Draw(layer)
    xx=np.linspace(m['left'],m['right'],41)
    for line in m['lips'][1:3]:
        draw.line([xy(x,y) for x,y in zip(xx,line)],fill='#9BFFDEBF',width=2)
    region=np.array(m['regions']['maxilla'])
    for j in (1,2):
        draw.line([xy(x,y) for x,y in region[:,[0,j]]],fill='#FECD83CA',width=2)
    for x,confidence in zip(observation['x'],observation['strength']):
        t,b=[np.interp(x,region[:,0],region[:,j]) for j in [1,2]]
        c='#FDF9EFDD' if confidence>.042 else '#FDF9EF80'
        a,d=xy(x,t+.07)
        e,f=xy(x,b-.18)
        draw.line([(a,d),(e,f)],fill=c,width=1)
        for u,v in [(a,d),(e,f)]:
            draw.ellipse((u-3,v-3,u+3,v+3),outline=c,width=2)
    patch.paste(layer,mask=layer)
    return patch

def enamel_light(fit):
    """Estimate lower-to-upper enamel attenuation in the same capture.
    Infer two scalar responses. No illumination is painted into albedo.
    """
    response=[]
    for group,prior in [(('full','gentle','E'),.62),(('laugh','stretch','jaw'),.83)]:
        ratios=[]
        for key in group:
            data=fit.studies.get(key)
            if not data:continue
            m=data['mouth']
            if m.get('lowerTip') is None or m.get('upperEdge') is None:continue
            values=[]
            for region in ('maxilla','mandible'):
                area=np.array(m.get('regions',{}).get(region,[]))
                if len(area)<3:continue
                center=area[(abs(area[:,0])<6.7)&(area[:,1]-area[:,2]>.85)]
                if len(center)<3:continue
                top,bottom=np.median(center[:,1:3],0)
                x=np.linspace(-5.3,5.3,53);y=np.linspace(top*.76+bottom*.24,top*.27+bottom*.73,15)
                rgb=face_patch(fit,data,x,y)
                values.append(np.percentile(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),56))
            if len(values)==2 and values[0]>116 and values[1]>45:
                ratios.append(values[1]/values[0])
        value=.14*prior+.86*np.median(ratios) if ratios else prior
        response.append(round(float(np.clip(value,.46,.99)),4))
    return response

def reflectance(fit):
    """Sample pigments and relative intraoral light from moving visible regions.

    Work from the interior of each measured band. The tongue and upper teeth
    can be obscured by moving lips. Measure the ratios in the same frame and
    expose them to the artist independently of the unlit texture.
    """
    readings={}
    for key in ('full','laugh','stretch','jaw','gentle','A'):
        record=fit.studies.get(key)
        if not record:continue
        regions=record['mouth'].get('regions',{})
        img=read(fit.d/record['source'])
        mat=np.array(record.get('mouthMatrix',record['matrix']))
        samples={}
        for tag in ('maxilla','mandible','tongue'):
            rows=np.array(regions.get(tag,[]))
            if len(rows)<5:continue
            u=np.linspace(-6.25,6.25,59)
            top,base=(np.interp(u,rows[:,0],h) for h in rows[:,1:3].T)
            good=(u>=rows[0,0])&(u<=rows[-1,0])&(top-base>1.3)
            if np.sum(good)<24:continue
            y=base+(top-base)*np.linspace(.23,.75,24)[:,None]
            xy=np.stack(np.broadcast_arrays(u,y),axis=-1)
            ij=(xy-mat[2])@np.linalg.inv(mat[:2])
            rgb=cv2.remap(img,ij.astype('f'),None,cv2.INTER_CUBIC)
            patch=rgb[:,good].reshape(-1,3)
            # Ignore narrow white saliva glints and the mouth interior.
            bright=patch@np.array([.213,.715,.072])
            lo,hi=np.percentile(bright,[16,88])
            if hi<24:continue
            samples[tag]=np.median(patch[(bright>=lo)&(bright<=hi)],0)
        readings[key]=samples

    def central(tags,keys,default):
        colors=[readings[k][tags] for k in keys if tags in readings.get(k,{})]
        return np.median(colors,axis=0) if colors else np.array(default)
    spread=('full','laugh','stretch')
    white=central('maxilla',spread,[218,203,183])
    y=np.array([.213,.715,.072])
    upper=white@y
    open_mouth=readings.get('jaw',{})
    jaw=float(np.clip((open_mouth.get('maxilla',white*.76)@y)/max(upper,1),.47,.96))
    blade=central('tongue',('laugh','stretch'),[127,71,68])
    smile_tone=float(np.clip((blade@y)/max(upper,1.),.21,.56))
    jaw_tone=float(np.clip((open_mouth.get('tongue',blade)@y)/max(upper,1.),.24,.57))
    # Normalise the lower row to the same exposed upper incisor. The upper
    # row recedes into shadow at large gape and is no longer a useful white.
    lower=central('mandible',('jaw','stretch','laugh'),white*.82)
    light=np.clip((lower@y)/max(upper,1.),.59,1.08)
    return dict(enamel=np.clip(white,[153,120,87],[243,236,227]),upperJaw=jaw,
                tongue=[smile_tone,jaw_tone],lower=light)

