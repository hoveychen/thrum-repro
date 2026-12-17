"""Compare registered eye materials in calibrated WebGL frames.

Regions follow the photographed lid curves, independent of the mesh being
scored. Exclude one wet margin from skin estimates. Colour and contrast
are appearance measurements under the studio rig, not texture targets.
"""
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from pupil import measure

LUMA=np.float32([.2126,.7152,.0722])


def regions(shape,side,ipd,rim):
    h,w=shape[:2]
    px=w/140.
    x=((np.arange(w,dtype='f')+.5-w*.5)/px)*(1 if side=='Left' else -1)-ipd*.5
    y=(h*.5-.5-np.arange(h,dtype='f')[:,None])/px-5.
    U,L=np.array(rim)
    grid=np.linspace(-12.,12.,len(U))
    top=np.interp(x,grid,U)
    low=np.interp(x,grid,L)
    u=y-top
    d=low-y
    mid=abs(x)<9.7
    white=(u<-.86)&(d<-.5)&(abs(x)>6.7)&(abs(x)<10.3)
    return {
        'hood':mid&(u>=1.2)&(u<5.),
        'crease':mid&(u>=5.)&(u<8.5),
        'lashes':mid&(u>=-.18)&(u<1.17),
        'margin':mid&(d>=-.31)&(d<1.),
        'roll':mid&(d>=1.08)&(d<3.65),
        'trough':mid&(d>=3.65)&(d<8.15),
        'cheek':mid&(d>=8.15)&(d<15.2),
        'nasal':(x<-9.7)&(x>-17.)&(d>3.)&(d<10.),
        'corner':(x>11.)&(x<17.)&(y>-6.)&(y<2.8),
        'outer':(x>17.)&(x<26.)&(y>-10.)&(y<3.),
        'pupil':(x*x+y*y<1.65**2)&(u<-.36)&(d<-.36),
        'iris':(x*x+y*y<4.64**2)&(x*x+y*y>2.65**2)&(u<-.55)&(d<-.49),
        'temporal':white&(x>0),
        'medial':white&(x<0)
    }


def fields(rgb):
    lum=rgb@LUMA
    px=lum.shape[1]/140.
    def blur(t):
        return cv2.GaussianBlur(lum,(0,0),px*t)
    a,b,c=(blur(s) for s in (.19,.69,2.1))
    return np.dstack((lum,rgb[:,:,0]-rgb[:,:,1],rgb[:,:,0]-rgb[:,:,2],lum-a,a-b,b-c))


def estimate(field,masks):
    result={}
    for name,mask in masks.items():
        v=field[mask]
        if len(v)<14:continue
        row=np.r_[np.median(v[:,:3],0),v[:,3:].std(0),np.percentile(v[:,0],[10,90])]
        result[name]=dict(zip(('luma','rg','rb','fine','medium','broad','p10','p90'),
                       np.round(row,3).tolist()))
    return result


def optics(frame,side,ipd,radius):
    """Report the projected optical disc and apparent dominant catchlight.

    All measurements are in model mm in the registered eye camera. Discard
    the weak fill reflection across the iris centre before computing moments.
    """
    h,w=frame.shape[:2]
    px=w/140.
    center=np.array([.5*w+(.5 if side=='Left' else -.5)*ipd*px,h*.5-5.*px])-.5
    info=measure(frame,center,px,radius)
    from ocular_response import source
    result=source(frame,center,px,radius)
    if result:info['key']=result
    return info


def compare(folder,name,pose,modes):
    source=ROOT/'.cache'/name
    asset=json.loads((ROOT/'web/public/characters'/name/'asset.json').read_text())
    ipd=asset.get('pupilSpanMm',62.5)
    results={}
    for mode in ('ref',*modes):
        path=folder/f'{name}-eyes-{pose}-{mode}.{"jpg" if mode=="ref" else "png"}'
        if not path.exists():continue
        frame=cv2.imread(str(path))[:,:,::-1].astype('f')
        signal=fields(frame)
        for side in ('Right','Left'):
            trace=json.loads((source/('lid-'+side+'.json')).read_text()).get(pose)
            if trace is None:continue
            masks=regions(frame.shape,side,ipd,trace['reference'])
            results.setdefault(side,{})[mode]=estimate(signal,masks)
            if pose not in ('blink','compress') and mode!='Albedo':
                radius=asset.get('ocular',{}).get('radius',5.8)
                results[side][mode]['optics']=optics(frame,side,ipd,radius)
    return results


def report(folder,name,poses,modes=('Beauty',)):
    return {p:r for p in poses if (r:=compare(folder,name,p,modes))}


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--dir',required=True,type=Path)
    a.add_argument('--names',nargs='+',required=True)
    a.add_argument('--poses',nargs='+',default=['neutral','full','laugh','surprise'])
    a.add_argument('--modes',nargs='+',default=['Beauty'])
    a.add_argument('--out',type=Path)
    opt=a.parse_args()
    data={name:report(opt.dir,name,opt.poses,opt.modes) for name in opt.names}
    (opt.out or opt.dir/'eye-material.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
