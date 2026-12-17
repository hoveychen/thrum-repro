"""Regional crease contrast in the registered front and oblique face captures.

Use frames from matched.py --views face --mode Beauty. The numbers describe
energy along coherent lines. They do not measure where each individual fold
lies, nor distinguish an actual fold from lighting and fine pigment.
"""
import argparse,json,hashlib
from pathlib import Path
import cv2,numpy as np
from skin_stats import WIDTH

ZONES=('outer','lower')
BANDS=('fine','mid','broad')


def stats(frame,camera):
    """Measure fixed model-space windows relative to the projected eyes."""
    if camera not in ('front','oblique'):raise ValueError('Use the front or oblique camera')
    h,w=frame.shape[:2]
    scale=w/WIDTH[camera]
    x=(np.arange(w)-.5*w)/scale
    y=(h*.5-np.arange(h)[:,None])/scale-12.
    if camera=='front':
        windows=((abs(x)>49.5)&(abs(x)<62.)&(y>-9.)&(y<6.),
                 (abs(x)>23)&(abs(x)<42)&(y>-15)&(y<-7.5))
    else:
        windows=((x>15.)&(x<31.75)&(y>-10.)&(y<5.),
                 (x>-8.5)&(x<11.)&(y>-16.)&(y<-8.))
    if not all(mask.any() for mask in windows):raise ValueError('Capture does not include eye windows')
    def blur(a,s):return cv2.GaussianBlur(a,(0,0),s*scale)
    q=np.log(frame.astype('f')@np.float32([.072,.715,.213])+23.)
    a,b,c,d=[blur(q,u) for u in (.13,.36,1.08,2.4)]
    dx,dy=(cv2.Sobel(a-d,cv2.CV_32F,i,1-i,scale=.125*scale) for i in (1,0))
    xx,yy,xy=(blur(val,.76) for val in (dx*dx,dy*dy,dx*dy))
    g=np.hypot(xx-yy,2*xy)/(xx+yy+.00061)
    return np.array([[np.sqrt(((g*field)[mask]**2).mean())*100.
                      for field in (a-b,a-c,c-d)] for mask in windows],float)


def as_record(values):
    return {k:dict(zip(BANDS,row)) for k,row in zip(ZONES,values.round(4).tolist())}


def collect(folder,camera,names,poses):
    rows={}
    readings=[]
    for name in names:
        rows[name]={}
        for action in poses:
            row=rows[name][action]={}
            values=[]
            shape=None
            for key,tail in (('reference','ref.jpg'),('render','Beauty.png')):
                path=folder/f'{name}-face-{action}-{tail}'
                blob=path.read_bytes()
                frame=cv2.imdecode(np.frombuffer(blob,'B'),cv2.IMREAD_COLOR)
                if frame is None:raise ValueError(f'Cannot decode {path}')
                if shape and shape!=frame.shape:raise ValueError('Camera crops differ')
                shape=frame.shape
                values.append(stats(frame,camera))
                row[key]=dict(sha256=hashlib.sha256(blob).hexdigest(),**as_record(values[-1]))
            readings.append(values)
    reference,render=np.asarray(readings).transpose(1,0,2,3)
    return dict(camera=camera,units='100 × RMS of oriented log luminance difference',
                bandsMm=dict(fine=[.13,.36],mid=[.13,1.08],broad=[1.08,2.4]),
                measurements=rows,meanReference=as_record(reference.mean(0)),
                meanRender=as_record(render.mean(0)),meanAbsoluteError=as_record(abs(reference-render).mean(0)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images',type=Path)
    parser.add_argument('--camera',choices=('front','oblique'),default='front')
    parser.add_argument('--subjects',nargs='+')
    parser.add_argument('--poses',nargs='+',default=['full','laugh'])
    parser.add_argument('--out',type=Path)
    o=parser.parse_args()
    from plate import selection
    report=collect(o.images,o.camera,selection(o.subjects),o.poses)
    output=o.out or o.images/'eye-stats.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(o.camera,'mean absolute differences',report['meanAbsoluteError'])


if __name__=='__main__':main()
