"""Compare calibrated front reference pictures with the shipped WebGL renderer.

Directional contrast is dimensionless. Bright detail is in 8-bit exposure
levels. These diagnostic measurements are view and light dependent.
"""
from pathlib import Path
import cv2,json,sys,argparse
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from base import ROOT,config
from capture_set import digest
from observations import load,points,SAMPLES
from commissure import solve
from cheek_lines import line_cost,lateral,contour


def setup(name):
    d=ROOT/'sources'/name
    c=config(name)
    p=points(d/'front.png')
    cam=SimpleNamespace(d=d,cfg=c,eye_y=0.,eye_z=0.,pts=p,center=p[[468,473]].mean(0),
                        scale=(p[473,0]-p[468,0])/(c.get('pupilSpanMm',62.5)*.01))
    cam.studies=load(cam)
    return cam


def load_pair(folder,name,key):
    paths=[folder/f'{name}-face-{key}-{ext}' for ext in ('ref.jpg','Beauty.png')]
    if not all(p.is_file() for p in paths):raise ValueError('Missing matched WebGL pair for '+key)
    images=[cv2.imread(str(p),cv2.IMREAD_GRAYSCALE).astype('f') for p in paths]
    if images[0].shape!=images[1].shape:raise ValueError('Different camera frames')
    return images,[digest(p) for p in paths]


def report(fit,images,key):
    h,w=images[0].shape
    pitch=w/193.
    center=np.array([.5*w,.5*h-12.*pitch])
    pose=fit.studies[key]
    m=pose['mouth']
    shift=m.get('registrationY',0.)
    def project(x,y,ref=True):
        return np.stack((x,y-(shift if ref else 0.)),axis=-1)*[pitch,-pitch]+center
    results={}
    def add(name,v,kind='contrast'):
        values=[float(a) for a in v]
        if not np.all(np.isfinite(values)):return
        results[name]=dict(zip(('source','render'),[round(a,4) for a in values]))
        results[name].update(unit=kind,absError=round(abs(values[1]-values[0]),4))
    if key in ('neutral','closedSmile','gentle','full','laugh','stretch','compress','anger','jaw','pucker'):
        for sign,t in solve(fit,key).items():
            side='left' if sign<0 else 'right'
            if len(t):
                x,y=t[:,:2].T
                height=np.linspace(-27.,29.,len(t))
                sl=gaussian_filter1d(np.gradient(x*sign,y),2)
                offset=np.linspace(-4.2,4.2,85)
                step=offset/np.hypot(1.,sl[:,None])
                gx=x[:,None]+sign*step
                gy=y[:,None]-sl[:,None]*step
                values=[]
                for i,img in enumerate(images):
                    c=line_cost(img,project(gx,gy,i==0),15,(3.,2.),bias=.1)
                    values.append(np.max(c[:,abs(offset[15:-15])<1.9],axis=1))
                for label,start,end in (('upper',4,16),('corner',-6,4),('return',-17,-6),('tail',-27,-17)):
                    use=(height>=start)&(height<end)
                    add(side+'.'+label,[np.median(v[use]) for v in values])
            boundary=lambda y:contour(sign,pose['landmarks'],y-shift)
            line=lateral(t,sign,boundary,images[0],project)
            xx,yy,hh,u,c=line.T
            offsets=np.linspace(-3.,24.,136)
            use=(hh>-14.)&(hh<10.)
            at=xx[:,None]+sign*(offsets-u[:,None])
            yy=np.broadcast_to(yy[:,None],at.shape)
            values=[]
            for i,img in enumerate(images):
                signal=line_cost(img,project(at,yy,i==0),9,(2.3,1.3))
                search=np.abs(offsets[9:-9]-u[:,None])<1.6
                values.append(np.median(np.where(search,signal,-1).max(1)[use]))
            add(side+'.outer',values)
    X=(np.arange(w)-center[0])/pitch
    Y=(center[1]-np.arange(h)[:,None])/pitch
    x=np.abs(X-.5*(m['left']+m['right']))
    u=(X-.5*(m['left']+m['right']))/(.5*m['width'])
    top,bottom=[np.interp(u,SAMPLES,m['lips'][i]) for i in (0,3)]
    cy=.5*(m['lips'][1][20]+m['lips'][2][20])
    fine={}
    mid={}
    for i,img in enumerate(images):
        y=Y+(shift if not i else 0.)
        cheek=(x>44)&(x<52)&(y-cy<11)&(y-cy>-4.)
        regions={'upperLip':(abs(u)>.33)&(abs(u)<.78)&(y>top+1.6)&(y<top+6.),
                 'belowLip':(x<14)&(y<bottom-1.6)&(y>bottom-9.),
                 'chin':(x>16)&(x<28)&(y<bottom-9.)&(y>bottom-16.),
                 'cheek':cheek,'forehead':(x<20)&(y>40)&(y<55)}
        hi=img-cv2.GaussianBlur(img,(0,0),.28*pitch)
        for label,mask in regions.items():
            if mask.sum()>60:fine.setdefault(label,[]).append(np.percentile(hi[mask],99))
        log=np.log(img+32.)
        layer=100.*(cv2.GaussianBlur(log,(0,0),.29*pitch)-cv2.GaussianBlur(log,(0,0),1.63*pitch))
        regions={'mentalis':(x<15)&(y<bottom-7.)&(y>bottom-24.),
                 'lowerLid':(abs(X)>21)&(abs(X)<48)&(Y<-6.8)&(Y>-22.7),
                 'outerEye':(abs(X)>40)&(abs(X)<56.5)&(Y<-4.3)&(Y>-19.9),
                 'glabella':(abs(X)<12.8)&(Y>5.4)&(Y<24.5)}
        for label,mask in regions.items():
            if mask.sum()>60:mid.setdefault(label,[]).append(np.std(layer[mask]))
    for label,values in fine.items():
        if len(values)==2:add(label,values,'p99')
    for label,values in mid.items():
        if len(values)==2:add(label,values,'log std × 100')
    return results


def transitions(poses):
    """Report movement in the measured features, never assume a monotone smile."""
    pairs=(('neutral','closedSmile'),('closedSmile','gentle'),('gentle','full'),
           ('full','laugh'),('neutral','compress'),('neutral','anger'),
           ('blink','compress'),('neutral','full'),('neutral','surprise'))
    tracks=[]
    for a,b in pairs:
        if a not in poses or b not in poses:continue
        before=poses[a]['measurements']
        after=poses[b]['measurements']
        for zone in sorted(before.keys() & after.keys()):
            if before[zone]['unit']!=after[zone]['unit']:raise ValueError('Measurement units changed')
            def delta(k):return round(after[zone][k]-before[zone][k],4)
            ref,render=delta('source'),delta('render')
            unit=before[zone]['unit']
            # Inspection triggers in the corresponding units. Angular light
            # and unmatched view pose still affect the score. Do not treat
            # a threshold as a likeness verdict or a target for generation.
            minimum,limit={'contrast':(.035,.13),'log std × 100':(.72,2.2),'p99':(5.,12.)}[unit]
            err=round(abs(ref-render),4)
            flipped=abs(ref)>minimum and abs(render)>minimum and ref*render<0.
            inspect=err>limit and (abs(ref)>minimum or abs(render)>1.5*limit)
            tracks.append(dict(start=a,end=b,zone=zone,unit=unit,source=ref,render=render,
                               absError=err,opposed=flipped,inspect=inspect))
    return tracks


def check(subject,folder,keys):
    fit=setup(subject)
    result={}
    for key in keys:
        images,hashes=load_pair(folder,subject,key)
        result[key]=dict(images=hashes,measurements=report(fit,images,key))
    return dict(order='image left and image right',cropWidthMm=193.,poses=result,transitions=transitions(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('subject')
    parser.add_argument('--folder',type=Path,required=True,help='Front face captures from matched.py')
    parser.add_argument('--poses',nargs='+',default=['neutral','full','laugh'])
    parser.add_argument('--out',type=Path)
    opt=parser.parse_args()
    record=check(opt.subject,opt.folder,opt.poses)
    output=opt.out or opt.folder/(opt.subject+'-crease-report.json')
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    for key,item in record['poses'].items():
        errors=[m['absError'] for m in item['measurements'].values() if m['unit']=='contrast']
        if errors:print(opt.subject,key,'median local contrast error',round(float(np.median(errors)),4))

