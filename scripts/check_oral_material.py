"""Compare exposed oral material in a frontal reference and WebGL portrait.

Score only sites where the reference region and a depth-tested glTF surface
agree. Report coverage separately to keep a good colour match on one visible
pixel from disguising a geometry error. Uses model millimetres and sRGB.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from measure_fit import ROOT,parse,parts,region,conform,PX,WIDTH,HEIGHT
from virtual_camera import setup

LUMA=np.float32([.2126,.7152,.0722])

def appearance(rgb):
    y=rgb@LUMA
    return dict(rgb=np.round(np.median(rgb,axis=0),1).tolist(),
                luma=np.round(np.percentile(y,[10,50,90,99]),1).tolist())


def outline_overlap(observed,drawn,x):
    """Compare filled silhouettes, including overexposure and missing teeth.

    Both inputs use the original pixel centres before colour erosion. The
    separate left and right intervals expose a failure at only one corner.
    No registration to the rendered row, which would mask an incisor shift.
    """
    result={}
    for tag,a,b in (('row',-23.,23.),('left',-32.,-14.),('right',14.,32.)):
        band=(x>=a)&(x<b)
        obs=observed&band
        if obs.sum()<PX*PX:continue
        web=drawn&band
        size=lambda m:round(float(m.sum()/PX**2),3)
        record=dict(iou=round(float((obs&web).sum()/(obs|web).sum()),4),
                    missingMm2=size(obs&~web),excessMm2=size(web&~obs))
        keep=(obs.sum(0)>=.5*PX)&(web.sum(0)>=.5*PX)
        if keep.sum()>=PX:
            for name,ref,screen in (('top',obs,web),('bottom',obs[::-1],web[::-1])):
                error=(screen.argmax(0)[keep]-ref.argmax(0)[keep])/PX
                record[name+'MAEMm']=round(float(np.mean(abs(error))),3)
                record[name+'InsetMm']=round(float(np.median(error)),3)
        result[tag]=record
    return result


def compare_strips(measures,part,valid,actual,x,screens):
    """Publish both reference overlap and colours on common visible pixels."""
    for where,a,b in (('center',0.,7.),('lateral',7.,14.),('side',14.,23.),('rear',23.,32.)):
        zone=(abs(x)>=a)&(abs(x)<b)
        band=valid&zone
        if band.sum()<PX*PX:continue
        both=band&actual
        item=measures[part+'.'+where]=dict(overlap=round(float(both.sum()/band.sum()),3),
            samples=int(both.sum()),refAreaMm2=round(float(band.sum()/PX**2),3),
            webAreaMm2=round(float((actual&zone).sum()/PX**2),3))
        if both.sum()<PX*PX*.42:continue
        for shot,screen in zip(('ref','web'),screens):item[shot]=appearance(screen[both])


def macro_regions(fit,record,x,y):
    """Reproject the separate dental study to inspect the open smile.

    The labels describe the enlargement. Treat this as a cross-check,
    separate from the direct segmentation on a complete performance scan.
    """
    from observations import points
    from stretch_enamel import crop
    path=fit.d/'mouth-mask.png'
    if not path.is_file():return {}
    p=points(fit.d/'stretch.png')
    if p is None:return {}
    mask=cv2.imread(str(path))
    if mask is None or abs(mask.shape[1]/mask.shape[0]-16/9)>.045:return {}
    a,b=crop(p)
    if np.min(b-a)<30.:return {}
    m=np.asarray(record.get('mouthMatrix',record['matrix']))
    q=(np.stack([x,y],-1)-m[2])@np.linalg.inv(m[:2])
    uv=((q+.5-a)*(np.array(mask.shape[1::-1])/(b-a))-.5).astype('f')
    sample=cv2.remap(mask,uv,None,cv2.INTER_NEAREST)
    ids=(sample>128)@np.uint8([4,2,1])
    return dict(maxilla=(ids>=1)&(ids<=4),mandible=ids==6,tongue=ids==5,gingiva=ids==7)

def contact(measures,images,mouth,x,y):
    """Compare contact darkness with the two rolls on the same scanline.

    Trace a small vertical neighbourhood independently on each registered
    image. A tiny change in seal height should not swap a dark shadow for
    a bright highlight. Only evaluate a mouth observed at rest.
    """
    if 'seam' not in mouth or mouth['aperture']>1.:return
    center=.5*(mouth['left']+mouth['right'])
    u=2.*(x[0]-center)/mouth['width']
    yy=np.interp(u,np.linspace(-1.,1.,41),np.mean(mouth['lips'][1:3],axis=0))
    for zone,lo,hi in [('center',0.,.36),('side',.36,.74),('ends',.74,.94)]:
        ok=(abs(u)>=lo)&(abs(u)<hi)
        if ok.sum()<8:continue
        summary=measures['contact.'+zone]=dict(columns=int(ok.sum()))
        for label,image in zip(('ref','web'),images):
            luminance=cv2.GaussianBlur(image.astype('f')@LUMA,(0,0),PX*.089)
            distance=abs(y[:,ok]-yy[ok])
            index=np.argmin(luminance[:,ok]+.93*distance**2+255.*(distance>2.65),axis=0)
            line=luminance[index,np.flatnonzero(ok)]
            across=index[None,:]+np.rint(PX*np.array([1.66,2.1,2.56,-1.66,-2.1,-2.56]))[:,None].astype(int)
            flank=np.median(luminance[np.clip(across,0,len(y)-1),np.flatnonzero(ok)],0)
            ratio=1.-line/np.maximum(18.,flank)
            summary[label]=dict(dark=round(float(np.median(line)),2),
                                rolls=round(float(np.median(flank)),2),
                                contrast=round(float(np.median(ratio)),4))


def vermilion(measures,images,labels,mouth,x,y):
    """Compare the lip interior separately from cheeks, wet line and teeth.

    Use the same fixed-width frequency band on both orthographic views.
    Only count common skin pixels, leaving an inset at the camera margins.
    """
    left,right=mouth['left'],mouth['right']
    cols=np.linspace(left,right,41)
    cut=(abs(x-(left+right)*.5)<.37*(right-left))
    surface=cv2.erode((labels==0).astype('B'),np.ones((7,7),'B'))>0
    curves=np.array(mouth['lips'])
    for side,(a,b) in zip(('upperLip','lowerLip'),(curves[:2],curves[2:])):
        band=cut&(y<np.interp(x,cols,a)-.85)&(y>np.interp(x,cols,b)+.85)
        if band.sum()<3.*PX**2:continue
        both=band&surface
        sample=measures[side]=dict(overlap=round(float(both.sum()/band.sum()),3),samples=int(both.sum()))
        if both.sum()<2.*PX**2:continue
        for key,image in zip(('ref','web'),images):
            lum=image.astype('f')@LUMA
            fine=cv2.GaussianBlur(lum,(0,0),PX*.071)-cv2.GaussianBlur(lum,(0,0),PX*.32)
            sample[key]=dict(**appearance(image[both]),ridgeRMS=round(float(np.sqrt(np.mean(fine[both]**2))),3))


def sample(fit,key,meshes,center,scale,folder):
    prefix=folder/f'{fit.d.name}-mouth-{key}'
    files=[Path(str(prefix)+'-'+end) for end in ('ref.jpg','Beauty.png')]
    if not all(p.is_file() for p in files):return
    photo,render=[cv2.imread(str(p))[:,:,::-1] for p in files]
    if photo.shape!=render.shape:raise ValueError(f'Unmatched pair {key}')
    controls=fit.studies[key]
    labels,zero=region(fit,key,controls,meshes,center,scale,labels_only=True)
    h,w=photo.shape[:2]
    _,_,camera,_,zoom=setup(fit,key,'mouth',w,h)
    yy,xx=np.mgrid[:HEIGHT,:WIDTH].astype('f')
    x=(xx+.5-zero[0])/PX
    y=(zero[1]-yy-.5)/PX
    uv=np.stack([(x-camera[0])*zoom+w/2-.5,(camera[1]-y)*zoom+h/2-.5],-1).astype('f')
    screens=[cv2.remap(im,uv,None,cv2.INTER_LINEAR) for im in (photo,render)]
    measures={}
    contact(measures,screens,controls['mouth'],x,y)
    vermilion(measures,screens,labels,controls['mouth'],x,y)
    macro=macro_regions(fit,controls,x,y) if key=='stretch' else {}
    for part,mat in (('maxilla',2),('mandible',5),('tongue',4),('gingiva',3)):
        actual=cv2.erode((labels==mat).astype('B'),np.ones((3,3),'B'))>0
        if part in macro:
            measures['macro.'+part+'.outline']=outline_overlap(macro[part],labels==mat,x)
            # Use identical margins so a small enamel sliver does not
            # gain area simply because only the photograph was eroded.
            interior=cv2.erode(macro[part].astype('B'),np.ones((3,3),'B'))>0
            compare_strips(measures,'macro.'+part,interior,actual,x,screens)
        strips=np.array(controls['mouth'].get('regions',{}).get(part,[]))
        # A compact build measures colour on the two central rows. Use
        # secondary margins only where corroborated by the parent photo.
        pair=controls['mouth'].get('pairedEnamel',{})
        edges=pair.get('edges',{}).get(part)
        pair=pair.get('bands',{}).get(part)
        if not len(strips) and edges:strips=np.asarray(edges)
        if not len(strips) and pair:
            xs=pair['centerMm']+np.linspace(-4.9,4.9,23)
            strips=np.array([[v,*pair['yMm']] for v in xs])
        if len(strips)<4:continue
        pos=np.argsort(strips[:,0])
        knots,u,v=strips[pos].T
        hi,lo=np.interp(x,knots,u),np.interp(x,knots,v)
        keep=np.searchsorted(knots,x).clip(1,len(knots)-1)
        valid=(knots[keep]-knots[keep-1]<4.5)&(x>knots[0])&(x<knots[-1])
        valid&=(y<hi-.2)&(y>lo+.2)
        compare_strips(measures,part,valid,actual,x,screens)
    return measures

def report(name,folder,lod=0,assets=None):
    fit=conform(name)
    home=(assets or ROOT/'web/public/characters')/name
    info=json.loads((home/'asset.json').read_text())
    scale=info['ipd']/(fit.cfg.get('pupilSpanMm',62.5)/100)
    center=np.array(info['eye'])+([0,fit.eye_y,fit.eye_z]-np.mean([eye[0] for eye in fit.eyes],0))*scale
    meshes=dict(parse(home/f'lod{lod}.glb',parts))
    return {k:d for k in fit.studies if (d:=sample(fit,k,meshes,center,scale,folder))}

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--dir',required=True,type=Path,help='Front shots from scripts/matched.py')
    a.add_argument('--lod',type=int,default=0)
    a.add_argument('--assets',type=Path,help='Character root used by matched.py for a private rebuild')
    a.add_argument('--out',type=Path)
    opt=a.parse_args()
    data={name:report(name,opt.dir,opt.lod,opt.assets) for name in opt.names}
    if not all(data.values()):raise SystemExit('Missing front-matched mouth and reference images')
    path=opt.out or opt.dir/'oral-material.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2))
    print(path, {k:len(v) for k,v in data.items()})

