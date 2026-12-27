"""Measure the visible haircut boundary on a close-clipped study of the fitted head."""
import argparse
import hashlib
import json
import struct
import numpy as np
import cv2

from base import unit,ROOT,ramp
from scipy.ndimage import gaussian_filter1d,minimum_filter1d
from banana import generate, sha
from capture_set import roster
from exported import joint_origins, parse
from hair_volume import rotate,VIEWS
from raster import raster, sample, interp
from workflow import write,read

SIZE=2048
PROMPT="""Image 1 is a locked set of four orthographic cameras showing the SAME adult character. Image 2 is the identity portrait with the original hair. Edit ONLY the region where natural scalp hair grows in IMAGE 1. Show this character's actual scalp hair cut down to 1 millimetre of dark charcoal stubble, like the day after a very close clipper buzz, keeping the natural hairline from image 2, its irregularities, temple corners, part, age, small sideburns and hair loss pattern. The goal is to identify exactly where scalp follicles grow all the way around the ears and at the nape. Stubble should have high contrast to the surrounding skin, consistent density and fine grain. Bare skin on the ears, forehead, neck, cheeks and a narrow strip at the ear attachment. Hairline arcs naturally around each individual ear. Preserve asymmetry. Do not square off, edge up, shave a fade, invent a bald spot, change the face, beard, eyebrows, ears or neck. No long hairs, no hair above the existing skull silhouette and no hair on the ear itself. No additional panels, labels, dividing lines or text. CRITICAL: Return the unchanged 2 by 2 sheet from image 1 at 4096 by 4096. Preserve every camera, position, size, angle, ear shape and skin pixel outside the scalp. Registration takes priority over beautification. Keep the same plain light grey background."""


def camera(face):
    eye=joint_origins(face,('EyeLeft','EyeRight'))
    center=(eye['EyeLeft']+eye['EyeRight'])*.5
    scale=np.linalg.norm(eye['EyeLeft']-eye['EyeRight'])*1000
    return center, np.array([0.,-2.,-.955*scale]), 4.12*scale


def geometry(face,*,surface=None):
    """Fingerprint the actual registered neutral head, independent of packaging."""
    origin=camera(face)[0]
    key=hashlib.sha256()
    for label,(v,t,_) in parse(face,('Face','EyeLeft','EyeRight','Neck'),neutral=True):
        if label=='Face' and surface is not None:v,t=surface
        key.update(label.encode())
        key.update(np.rint((v-origin)*1.e6).astype('<i4').tobytes())
        key.update(t.astype('<i4').tobytes())
    return key.hexdigest()


def registration(face,doc,fit,cage,budget):
    """Prove the two subdivisions have the same fitted neutral control mesh.

    Regenerate the delivered topology as well as the fixed growth topology.
    Preserve the actual eyes, neck, joint frame and UV splits in both hashes.
    No registration transforms, rounding changes or shape tolerances.
    """
    from vault_mesh import SCALP_BUDGET,refine
    from capture_lens import lens
    view=lens(fit) if fit is not None else None
    def at(count):
        points,indices=refine(fit,cage,count,neutral=True)
        if view:points=view.points(points)
        return ((points-doc.ground)*doc.scale).astype('<f4'),indices
    actual=geometry(face)
    if actual!=geometry(face,surface=at(budget)):
        raise ValueError('Neutral control mesh does not reproduce the exported head')
    return dict(method='vault-v4',geometry=actual,budget=budget,referenceBudget=SCALP_BUDGET,
                reference=actual if budget==SCALP_BUDGET else geometry(face,surface=at(SCALP_BUDGET)))


def reference_geometry(face,actual):
    from vault_mesh import SCALP_BUDGET
    sidecar=face.with_suffix('.json')
    if not sidecar.is_file():return
    basis=read(sidecar).get('scalpRegistration',{})
    if (basis.get('method')=='vault-v4' and basis.get('geometry')==actual and
            basis.get('referenceBudget')==SCALP_BUDGET):
        return basis.get('reference')


def registered(face,info):
    eye,offset,width=camera(face)
    if (tuple(info['order'])!=VIEWS or not np.allclose(info['offsetMm'],offset) or
            abs(info['widthMm']-width)>.001):return False
    actual=geometry(face)
    if actual==info.get('geometry'):return True
    # Older captures were made at the fixed sampling and have no second key.
    reference=reference_geometry(face,actual)
    return bool(reference and reference==info.get('referenceGeometry',info.get('geometry')))


def required(d):
    return [d/'hair'/('scalp-'+stem+'.'+ext) for stem in ('base','buzz','mask') for ext in ('png','json')]


def validate(d,face=None):
    files=required(d)
    if any(not p.is_file() for p in files):
        raise ValueError(f'Missing scalp study. Run thrum.py hair-roots {d.name} --capture --mask')
    base,_,buzz,_,mask,_=files
    info,cut,labels=[read(p.with_suffix('.json')) for p in (base,buzz,mask)]
    if (any(r['sha256']!=sha(p) for p,r in ((base,info),(buzz,cut),(mask,labels))) or
        cut.get('inputs')!={base.name:info['sha256'],'concept.png':sha(d/'concept.png')} or
        labels.get('inputs')!={buzz.name:cut['sha256']}):
        raise ValueError('Scalp study inputs changed. Check the original hairline receipts.')
    if face is not None and not registered(face,info):
        raise ValueError('The scalp study belongs to a different fitted head or camera.')
    return files


def project(p,offset,width,i,size=SIZE):
    return rotate(p-offset,i)*[size/width,-size/width,1]+[size*.5,size*.5,0]


def layers(path):
    raw=path.read_bytes()
    size=struct.unpack_from('<I',raw,12)[0]
    doc=json.loads(raw[20:20+size])
    def data(i):
        b=doc['bufferViews'][i]
        start=28+size+b.get('byteOffset',0)
        return raw[start:start+b['byteLength']]
    geometry=dict(parse(path,('Face','EyeLeft','EyeRight','Neck'),neutral=True))
    for mesh in doc['meshes']:
        if mesh['name'] not in geometry:continue
        part=mesh['primitives'][0]
        acc=doc['accessors'][part['attributes']['TEXCOORD_0']]
        uv=np.frombuffer(data(acc['bufferView']),dtype='<f4').reshape(-1,2)
        mat=doc['materials'][part['material']]['pbrMetallicRoughness']
        tex=doc['textures'][mat['baseColorTexture']['index']]
        jpg=data(doc['images'][tex['source']]['bufferView'])
        image=cv2.imdecode(np.frombuffer(jpg,dtype='uint8'),cv2.IMREAD_COLOR)
        yield (*geometry[mesh['name']],uv,image)


def plate(face,size=SIZE):
    eye,offset,width=camera(face)
    geom=list(layers(face))
    views=[]
    for i in range(4):
        img=np.full((size,size,3),224,'uint8')
        depth=np.full((size,size),-10000.,'f')
        for v,f,n,uv,rgb in geom:
            proj=project((v-eye)*1000,offset,width,i,size)
            q,bar,z=raster(proj,f,size)
            use=(q>=0)&(z>depth)
            if not use.any():continue
            depth[use]=z[use]
            hit=q[use]
            weights=bar[use]
            coords=interp(uv,f,hit,weights)*np.array(rgb.shape[1::-1])
            color=sample(rgb,coords)
            normal=unit(interp(rotate(n,i),f,hit,weights))
            shade=.70+.32*np.maximum(0,normal@unit(np.array([-.31,.48,.76])))
            img[use]=np.clip(color*shade[:,None],0,255)
        views.append(img)
    return np.vstack((np.hstack(views[:2]),np.hstack(views[2:])))


MASK = """Perform precise binary semantic segmentation of the dark close-clipped scalp stubble in this exact 4096 x 4096 2 by 2 sheet. Produce one pure binary mask with all four panels in their original positions. Use solid pure magenta RGB(255,0,255) for ALL natural scalp hair growth, including the temple points, fine sideburns in front of the ear, the hair behind the ears and the hair at the nape. Fill between stubble hairs. Everything else is solid pure black RGB(0,0,0), including ears, forehead, all exposed skin, face, neck, beard, eyebrows, eyelashes and background. Respect the fine indentation around each ear. Exactly trace this image's actual hairline and silhouette. Keep every edge aligned to the input pixels. No resizing, recentering, antialias, outlines, labels, grayscale, skin pixels or shading."""


def capture(name,submit,mask=False,face=None):
    d=ROOT/'sources'/name
    face=face or ROOT/'exports'/name/'face.glb'
    if not face.is_file():raise ValueError('Build the portrait before measuring scalp growth')
    root=d/'hair'
    root.mkdir(exist_ok=True,parents=True)
    bald=root/'scalp-base.png'
    result=root/'scalp-buzz.png'
    if not bald.is_file():
        sheet=plate(face)
        if not cv2.imwrite(str(bald),sheet,[cv2.IMWRITE_PNG_COMPRESSION,3]):
            raise ValueError('Could not write scalp cameras')
        eye,offset,width=camera(face)
        actual=geometry(face)
        info=dict(sha256=sha(bald),head=sha(face),geometry=actual,
                  offsetMm=offset.tolist(),eye=eye.tolist(),widthMm=width,order=VIEWS)
        reference=reference_geometry(face,actual)
        if reference:info['referenceGeometry']=reference
        write(bald.with_suffix('.json'),info)
    info=read(bald.with_suffix('.json'))
    if info['head']==sha(face) and 'geometry' not in info:
        info['geometry']=geometry(face)
        write(bald.with_suffix('.json'),info)
    if not registered(face,info) and mask and all(p.is_file() for p in required(d)):
        # An existing commissioned study can be replayed via its original
        # camera calibration. Never submit the stale plate for another edit.
        from scalp_reference import files
        files(d,face)
        print(name,'cached scalp study, using the registered surface correspondence')
        return
    if not registered(face,info) or info['sha256']!=sha(bald):
        raise ValueError('Scalp cameras belong to a different head')
    if not result.is_file() and submit:
        generate(result,PROMPT,[bald,d/'concept.png'],size='4K')
    binary=root/'scalp-mask.png'
    if result.is_file():
        cut=read(result.with_suffix('.json'))
        if (cut['sha256']!=sha(result) or
                cut['inputs']!={bald.name:info['sha256'],'concept.png':sha(d/'concept.png')}):
            raise ValueError('Stale close-cut study. Restore its original registered inputs.')
    if mask and not binary.is_file() and submit:
        generate(binary,MASK,[result],size='4K')
    if binary.exists():
        validate(d,face)
        from scalp_reference import preserve
        preserve(d,face)
    dest=ROOT/'proof/58-hair/reference'/name
    dest.mkdir(exist_ok=True,parents=True)
    for path in (bald,result,binary):
        if path.is_file():
            img=cv2.imread(str(path))
            if img.shape[:2]!=(4096,4096):raise ValueError('Expected a 4K square scalp study')
            cv2.imwrite(str(dest/(path.stem+'.jpg')),cv2.resize(img,(1100,1100),interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY,94])
    missing=[p.name for p in ([result,binary] if mask else [result]) if not p.exists()]
    print(name,'cached' if not missing else 'missing 4K outputs '+', '.join(missing),flush=True)


def evidence(d):
    """Regularize a semantic mask with measured darkening in the paired cameras."""
    base,_,buzz,_,mask,_=required(d)
    a,b=[cv2.imread(str(path),cv2.IMREAD_REDUCED_GRAYSCALE_2) for path in (base,buzz)]
    raw=cv2.imread(str(mask),cv2.IMREAD_REDUCED_COLOR_2)
    if any(img is None or img.shape[:2]!=(2048,2048) for img in (a,b,raw)):
        raise ValueError('Expected locked 4096x4096 scalp cameras')
    blue,green,red=cv2.split(raw)
    label=np.minimum(blue,red).astype('f')-green
    fields=[]
    metrics=[]
    for i,view in enumerate(VIEWS):
        y,x=divmod(i,2)
        sl=np.s_[y*1024:y*1024+1024,x*1024:x*1024+1024]
        hair=ramp(48,180,label[sl])
        known=(hair>.8)&(a[sl]<198)
        if not .024<known.mean()<.65:
            raise ValueError('No usable scalp segmentation in '+view)
        change=cv2.GaussianBlur(a[sl].astype('f')-b[sl],(0,0),3.7)
        bg=np.median(change[(hair<.05)&(a[sl]<195)])
        gain=float(np.median(change[known])-bg)
        photo=ramp(.15,.80,(change-bg)/max(gain,9))
        # A low-contrast or silver crop needs more weight on the semantic edge.
        blend=.28*ramp(6.,29.,gain)
        fields.append(cv2.GaussianBlur(hair*(1-blend)+photo*blend,(0,0),3.5))
        metrics.append(dict(view=view,medianDarkening=round(gain,2),photoWeight=round(float(blend),3)))
    return fields,metrics


def boundary(s,d,angles,prior,face=None):
    """Recover a continuous edge in scalp coordinates with a hard anatomical exclusion."""
    from hair_fit import polar
    b=np.linspace(.18,2.52,500)
    a=angles[:,None]
    q=polar(*np.broadcast_arrays(a,b))
    u,v=np.rint(s.chart(q)).astype('i').transpose(2,0,1)
    index=s.hit[v,u]
    ab=s.bary[v,u]
    p=interp(s.v,s.tri,index,ab)
    margin=interp(s.ears.distance[:,None],s.tri,index,ab)[...,0]
    forbidden=(index<0)|s.ears.pinna[index]|(margin<3.0)
    safe=b[np.maximum(0,np.where(forbidden.any(1),forbidden.argmax(1)-1,len(b)-1))]
    safe=minimum_filter1d(safe,5,mode='wrap')-.012
    if safe.min()<.38:
        raise ValueError('Invalid ear region or opening near the scalp pole')
    s.safe=safe
    front,_,top,_=s.ears.at(angles)
    field=None
    s.photo['earsMm']=s.ears.bounds.round(2).tolist()
    if s.cfg.get('growth'):
        info=read(d/'hair/scalp-base.json')
        from scalp_reference import lookup
        transfer=lookup(d,face) if face is not None else None
        lookup_points=p
        if transfer is not None:
            old,s.photo['scalpTransfer']=transfer
            lookup_points=interp(old,s.tri,index,ab)
        maps,stats=evidence(d)
        s.photo['growth']=stats
        weight=np.zeros((len(a),1))
        score=np.zeros(index.shape)
        for i,img in enumerate(maps):
            # Feather between adjacent views. Occluded and grazing sides never vote.
            w=ramp(.36,.91,np.cos(a-i*np.pi/2))**2
            sel=w[:,0]>0
            pixel=project(lookup_points[sel],np.asarray(info['offsetMm']),info['widthMm'],i,len(img))
            score[sel]+=w[sel]*sample(img,pixel[...,:2])
            weight+=w
        score/=weight
        field=score.copy()
        # Choose the transition with the least combined classification error
        # on both sides. A speck or thin bare stripe cannot terminate a lock.
        score[forbidden]=-1.
        optimal=np.argmax(np.cumsum(score-.5,axis=1),axis=1)
        line=b[optimal]
        forehead=1-ramp(.50,1.05,abs(angles))
        # Preserve the portrait at the forehead. Fringe detail still comes
        # from the cropped views, which can invent a receding hairline.
        trust=.69 if s.photo['method']=='Nano Banana mask' else .45
        line+=forehead*(trust*(prior-line)-(1-trust)*s.cfg['hairlineMm']/s.axes[1])
        line=np.where((line<.35)|(line>2.50),prior,line)
    else:
        # Offline fallback when only the concept and the fitted head exist.
        # Place the temple point relative to the tragus on each side.
        z=p[:,:,2]
        ahead=front[:,None]
        temporal=(top[:,None]+5.-20.*np.exp(-((z-ahead-10.)/10.5)**2)
                  +.31*np.maximum(0,z-ahead-17.))
        area=ramp(.88,1.25,abs(angles))*ramp(2.22,1.91,abs(angles))
        measure=b[np.argmax(p[:,:,1]<temporal,axis=1)]
        line=prior+area*(measure-prior)
    if s.cfg['volume']:
        from hair_reconstruction import refine_forehead
        line=refine_forehead(s,d,p,b,line,angles)
    # Keep a soft, irregular edge. Apply the hard ear veto after smoothing.
    line=gaussian_filter1d(np.minimum(line,safe),2.,mode='wrap')
    line+=(.63*np.sin(29*angles+.3)+.36*np.sin(69*angles))/s.axes[1]
    line=np.minimum(safe,line)
    line[0]=line[-1]=min(line[0],line[-1])
    # A receding temple can have several transitions on one spoke. Preserve
    # the complete two-dimensional shape for root placement and root shading.
    # The radial summary remains useful for combing and feathering the edge.
    growth=ramp(.034,-.034,b-line[:,None])
    uncertain=None
    if field is not None:
        detail=ramp(.78,1.04,abs(a))*ramp(1.70,1.50,abs(a))
        edge=growth.copy()
        growth+=detail*(field-growth)
        if getattr(s,'temples',None) is not None:
            growth=np.maximum(growth,s.temples[:,None]*edge)
        # A very pale close-cut study can lose grey hair at the outer
        # forehead. Retain a tapered transition from the concept there.
        contrast=np.mean([row['medianDarkening'] for row in stats])
        uncertainty=ramp(24.,10.,contrast)
        temple=ramp(.59,.87,abs(a))*ramp(1.46,1.16,abs(a))
        transition=ramp(.17,-.17,b-prior[:,None]+.17)
        growth=np.maximum(growth,uncertainty*temple*transition)
        if uncertainty>.5:
            uncertain=(temple>.05)&(b<=line[:,None])&~forbidden
    growth[b>safe[:,None]]=0.
    growth[forbidden]=0.
    footprint(s,b,growth,uncertain)
    return line


def close_gaps(fill,allowed,scale):
    """Bridge narrow, enclosed misses between the portrait and pale side views.

    An open recess, a wider bald patch or any pixel without support from the
    fitted outline vetoes the entire repair. Scale is chart mm per pixel.
    """
    count,labels,stats,_=cv2.connectedComponentsWithStats(1-fill)
    closed=0
    for k in range(1,count):
        x,y,w,h,_=stats[k]
        if x==0 or y==0 or x+w==fill.shape[1] or y+h==fill.shape[0]:
            continue
        region=np.s_[y:y+h,x:x+w]
        patch=labels[region]==k
        if not allowed[region][patch].all():
            continue
        distance=cv2.distanceTransform(np.pad(patch.astype('uint8'),1),cv2.DIST_L2,5)[1:-1,1:-1]
        if (distance*scale[region]).max()<=2.:
            fill[region][patch]=1
            closed+=1
    return closed


def footprint(s,b,growth,uncertain=None):
    """Signed distance to the measured growth border on a seam-free polar disk."""
    y,x=np.indices((s.size,s.size),dtype='f')-s.size//2
    r=np.hypot(x,y)/s.pitch
    u=(r-b[0].astype('f'))/np.float32(b[1]-b[0])
    v=(np.arctan2(x,y)+np.pi)*((len(growth)-1)/(2*np.pi))
    data=cv2.remap(growth.astype('f'),u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    data[r<b[0]]=1
    data[r>b[-1]]=0
    fill=cv2.GaussianBlur(data,(0,0),3.7)>.49
    fill&=(s.hit>=0)&~s.ears.pinna[s.hit]
    regions,labels=cv2.connectedComponents(fill.astype('uint8'))
    center=labels[s.size//2,s.size//2]
    if not center:raise ValueError('Missing growth area at the crown')
    fill=(labels==center).astype('uint8')
    if uncertain is not None:
        allowed=cv2.remap(uncertain.astype('uint8'),u,v,cv2.INTER_NEAREST)>0
        allowed&=(s.hit>=0)&~s.ears.pinna[s.hit]
        scale=(np.mean(s.axes)/s.pitch)*np.sqrt(np.sinc(r/np.pi).clip(.15,1))
        s.photo['closedTempleGaps']=close_gaps(fill,allowed,scale)
    inner=cv2.distanceTransform(fill,cv2.DIST_L2,5)
    outer=cv2.distanceTransform(1-fill,cv2.DIST_L2,5)
    s.growth=(inner-outer)*(np.mean(s.axes)/s.pitch)*np.sqrt(np.sinc(r/np.pi).clip(.15,1))
    border=cv2.findContours(fill,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    pixel=max(border,key=cv2.contourArea)[:,0].astype(float)-s.size//2
    s.edge=np.c_[np.arctan2(pixel[:,0],pixel[:,1]),np.linalg.norm(pixel,axis=1)/s.pitch]


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--capture',action='store_true')
    a.add_argument('--mask',action='store_true')
    o=a.parse_args()
    for name in roster(o.names):
        capture(name,o.capture,o.mask)
