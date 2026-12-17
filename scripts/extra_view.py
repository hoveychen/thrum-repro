"""Score one RGB view withheld from the complete compact build.

Use a separate capture folder and the original camera guide. The detector,
mask and optional surface maps of a full reference never enter the solve.
This tests consistency with another generated view of the same sculpt.
"""
import argparse,json,os,shutil,sys,tempfile
from pathlib import Path
from copy import copy
import cv2,numpy as np
from plate import plate,ROOT


def evaluate(work,name,capture,key,out):
    sys.path.insert(0,str(work/'pipeline'))
    from capture_set import digest,roster,EXTRA
    from cameras import framing
    from conform import conform
    from multifit import Observation,Surface,N,external,reduce_img
    from raster import raster
    from exported import parse
    from workflow import write
    roster([name])
    if key not in EXTRA or EXTRA[key][1]:raise ValueError('Choose an extra level camera')
    public=work/'web/public/characters'/name
    data=json.loads((public/'asset.json').read_text())
    fitdata=json.loads((public/'fitting/index.json').read_text())
    if not data.get('motionPrior') or key in fitdata['scans']:
        raise ValueError('Expected a compact rig that excluded this camera')
    path=public/'lod0.glb'
    if digest(path)!=fitdata['glb']:raise ValueError('Stale camera calibration')
    prior=conform(name,prior=True)
    fitted=conform(name)
    if (fitted.d/'scan'/(key+'.png')).exists():raise ValueError('View supplied to the training run')
    base=capture/'scan'
    photo=base/(key+'.png')
    guide=base/('target-'+key+'.jpg')
    points=photo.with_suffix('.points.json')
    receipt=json.loads(photo.with_suffix('.json').read_text())
    for source in (guide,fitted.d/'front.png'):
        if receipt.get('inputs',{}).get(source.name)!=digest(source):
            raise ValueError('Wrong source for extra view '+source.name)
    if receipt.get('sha256')!=digest(photo):raise ValueError('Extra view changed')
    if json.loads(points.read_text())['sha256']!=digest(photo):raise ValueError('Stale landmark file')
    with tempfile.TemporaryDirectory() as tmp:
        camera=copy(prior)
        camera.guideFrame=framing(prior)
        camera.d=Path(tmp)
        (camera.d/'scan').mkdir()
        for source in (photo,guide,points):
            shutil.copyfile(source,camera.d/'scan'/source.name)
        view=Observation(camera,key)
        view.use=False
        if view.normal is not None or view.depth is not None:raise ValueError('Unexpected fields')
    start=Surface(prior)
    end=Surface(fitted)
    report=dict(view=key,actor=name,photo=digest(photo),guide=digest(guide),glb=fitdata['glb'],
                prior=view.equations(start,False),fit=view.equations(end,False))
    if report['prior'].get('landmarkIds')!=report['fit'].get('landmarkIds'):
        raise ValueError('Different landmark sets')
    # Score the exported head too. This uses all silhouette samples above a
    # fixed horizontal plane near the bottom of the face in both directions.
    v,t,_=dict(parse(path,('Face',),neutral=True))['Face']
    v=((v-data['eye'])*(fitdata['ipd']/data['ipd'])+fitdata['eyePosition'])*.01+[0,prior.eye_y,prior.eye_z]
    original=reduce_img(photo)
    out.mkdir(exist_ok=True,parents=True)
    clip=view.project(np.array([[0.,prior.eye_y-.88*fitdata['ipd']*.01,prior.eye_z]]))[0,1]
    roi=np.arange(N)[:,None]<clip
    def border(mask):
        return ((mask-cv2.erode(mask,np.ones((3,3),'B')))>0)&roi
    def distances(a,b):
        if not (a.any() and b.any()):raise ValueError('Empty outline')
        return cv2.distanceTransform((~a).astype('B'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[b]/view.px
    target=view.mask
    def score(p,tri,label):
        mask=external(raster(view.project(p),tri,N)[0]>=0)
        ref,trial=border(target),border(mask)
        d=np.r_[distances(ref,trial),distances(trial,ref)]
        overlap=np.sum((target&mask)&roi)/np.sum((target|mask)&roi)
        img=(original.astype('f')*.60).astype('B')
        img[~roi[:,0]]//=2
        for line,color in [(ref,(88,245,205)),(trial,(255,115,75))]:
            img[cv2.dilate(line.astype('B'),np.ones((3,3),'B'))>0]=color
        cv2.imwrite(str(out/(label+'.png')),img[:,:,::-1])
        return dict(samples=len(d),iou=round(float(overlap),5),
                    meanMm=round(float(d.mean()),4),p95Mm=round(float(np.percentile(d,95)),4))
    report['outline']=dict(cutBelowEyesIPD=.88,reference='teal',model='coral',
                           prior=score(start.v,start.tri,'prior'),export=score(v,t,'export'))
    write(out/'results.json',report)
    plate(out/'comparison.jpg',[[photo,out/'prior.png',out/'export.png']],
          ['WITHHELD VIEW','BEFORE FIT','EXPORTED HEAD'],width=510)
    print(name,report['outline'])


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('name')
    a.add_argument('--work',type=Path,default=ROOT)
    a.add_argument('--capture',type=Path,required=True)
    a.add_argument('--key',default='left30')
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    os.environ['THRUM_OFFLINE']='1'
    evaluate(args.work.resolve(),args.name,args.capture.resolve(),args.key,args.out.resolve())
