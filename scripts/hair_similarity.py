"""Compare calibrated front renders with the portrait in the same pupil frame.

The reference is used in the fit, so these are fit residuals, not an
independent validation. Lighting, overhangs and shadows affect every score.
"""
import argparse,json,os,sys
from pathlib import Path
from types import SimpleNamespace
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from likeness import ROOT,measure,transform,board,roster,digest
from hair_reconstruction import portrait,contrast_domain
from hair_orientation import image_field,line
from workflow import write

SIZE=986
SPAN=202
CENTER=np.array([.50,.50])*SIZE
PUPIL=67.


def matrix(path):
    entry=json.loads(path.with_suffix('.points.json').read_text())
    if entry['sha256']!=digest(path):raise ValueError('Stale landmarks for '+path.name)
    rot,center=transform(np.array(entry['points'])[:,:2])
    return np.c_[rot*SPAN,CENTER-(rot@center)*SPAN]


def warp(pixels,mat):
    return cv2.warpAffine(pixels,mat,(SIZE,SIZE),flags=cv2.INTER_LINEAR)


def reference(d):
    rgb,mask,origin,scale,source=portrait(SimpleNamespace(ipd=PUPIL),d)
    if mask is None:raise ValueError('Cannot measure a reliable hair area on the portrait')
    mat=matrix(d/'concept.png')
    valid=np.ones(mask.shape,'uint8')
    if source=='contrast':
        y,x=np.ogrid[:mask.shape[0],:mask.shape[1]]
        valid[:]=contrast_domain((x-origin[0])/scale,(origin[1]-y)/scale,PUPIL)
    # Keep unobserved picture margins and the face exclusion out of all
    # measurements, including edges created by clipping the reference.
    scope=warp(valid,mat)==1
    scope=cv2.erode(scope.astype('uint8'),np.ones((7,7),'uint8'),borderValue=0)>0
    return warp(rgb[:,:,::-1],mat),warp(mask.astype('uint8'),mat)>0,source,scope


def candidate(render,bare):
    mat=matrix(render)
    rgb=cv2.imread(str(render))[:,:,::-1].copy()
    skin=cv2.imread(str(bare))[:,:,::-1].copy()
    if rgb.shape!=skin.shape:raise ValueError('Capture both images with the same camera')
    change=np.abs(rgb.astype('f')-skin).max(-1)
    raw=cv2.GaussianBlur((change>14).astype('f'),(0,0),2.3)>.46
    cc=cv2.connectedComponentsWithStats(raw.astype('uint8'))
    if len(cc[2])<2:raise ValueError('No measurable change from bare head')
    region=1+int(np.argmax(cc[2][1:,4]))
    mask=cc[1]==region
    return warp(rgb,mat),warp(mask.astype('uint8'),mat)>0


def residual(a,b,common=None,scope=None):
    # The surface texture direction is measured independently from the
    # orientation data used on the guides. Angles are modulo 180 degrees.
    rgb,ref=a
    image,mask=b
    erode=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))
    if scope is None:scope=np.ones_like(ref,bool)
    valid=scope&(ref&mask if common is None else common)
    solid=cv2.erode(valid.astype('uint8'),erode)>0
    f=image_field(rgb,ref)
    g=image_field(image,mask)
    strength=np.linalg.norm(f,axis=2)
    use=solid&(strength>.46)
    dot=np.abs(np.sum(line(f)*line(g),axis=-1)).clip(0,1)
    diff=np.rad2deg(np.arccos(dot))
    if use.sum()<200:raise ValueError('Insufficient common texture')
    edge=(ref.astype('uint8')-cv2.erode(ref.astype('uint8'),np.ones((3,3),'uint8')))>0
    other=(mask.astype('uint8')-cv2.erode(mask.astype('uint8'),np.ones((3,3),'uint8')))>0
    def distances(a,b):
        return cv2.distanceTransform((~a).astype('uint8'),cv2.DIST_L2,5)[b]*PUPIL/SPAN
    edge&=scope
    other&=scope
    if not edge.any() or not other.any():raise ValueError('Insufficient comparable portrait boundary')
    d=np.r_[distances(edge,other),distances(other,edge)]
    p=np.percentile(image[solid].mean(1),[20,50,80,95])
    refp=np.percentile(rgb[solid].mean(1),[20,50,80,95])
    # Equal brightness can conceal a hue shift. Compare the median
    # Lab coordinates on exactly the same eroded intersection.
    def centre(im):
        samples=im[solid].astype('f')[:,None,:]/255.
        return np.median(cv2.cvtColor(samples,cv2.COLOR_RGB2LAB)[:,0],axis=0)
    aim,got=centre(rgb),centre(image)
    return dict(iou=round(float((scope&mask&ref).sum()/(scope&(mask|ref)).sum()),4),
        measuredGroomFraction=round(float((scope&mask).sum()/max(1,mask.sum())),4),
        edgeMm=np.percentile(d,[50,90]).round(2).tolist(),samples=int(use.sum()),
        medianAngleDeg=round(float(np.median(diff[use])),2),meanAngleDeg=round(float(diff[use].mean()),2),
        brightness=p.round(1).tolist(),target=refp.round(1).tolist(),
        medianLab=np.round(got.astype(float),2).tolist(),targetLab=np.round(aim.astype(float),2).tolist(),
        medianColorDistance=round(float(np.linalg.norm(got-aim)),3))


def evaluate(name,renders,labels,bare,out,root=ROOT):
    roster([name])
    out.mkdir(exist_ok=True,parents=True)
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/mpl'))
    os.environ['THRUM_OFFLINE']='1'
    measure(renders)
    rgb,mask,source,scope=reference(root/'sources'/name)
    rows=[]
    items=[('Portrait',Image.fromarray(rgb))]
    marks=[]
    trials=[candidate(path,bare) for path in renders]
    common=np.logical_and.reduce([mask,*[x[1] for x in trials]])
    for label,path,trial in zip(labels,renders,trials,strict=True):
        stats=residual((rgb,mask),trial,common,scope)
        print(label,stats,flush=True)
        rows.append(dict(label=label,sha256=digest(path),**stats))
        items.append((label,Image.fromarray(trial[0])))
        viz=(trial[0].astype('f')*.58).astype('uint8')
        viz[~scope]//=2
        viz[scope&trial[1]&~mask]=[254,136,107]
        viz[scope&~trial[1]&mask]=[70,235,204]
        marks.append((label+('   /   Partial contrast estimate' if source=='contrast' else '   /   Portrait mask'),
                      Image.fromarray(viz)))
    board(items,out/'registered.jpg',SIZE)
    board(marks,out/'difference.jpg',SIZE)
    write(out/'fit.json',dict(subject=name,method=source,canonicalPupilMm=PUPIL,views=rows,
                              scope='Crown and temple contrast only' if source=='contrast' else
                                    'Visible mask within the portrait, cropped crown excluded' if source=='cropped mask' else
                                    'Visible mask within the portrait',
                              angleRegion='Same confident, eroded intersection of all images',
                              portrait=digest(root/'sources'/name/'concept.png'),bare=digest(bare)))
    return rows


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('name')
    a.add_argument('renders',type=Path,nargs='+')
    a.add_argument('--bare',type=Path,required=True)
    a.add_argument('--labels',nargs='+',required=True)
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    evaluate(args.name,args.renders,args.labels,args.bare,args.out)
