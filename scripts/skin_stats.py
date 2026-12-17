"""Spatial-frequency and pigmentation checks on the calibrated face captures.

Use scripts/matched.py --views face --reference front --mode Albedo Beauty.
Return band amplitudes, not a percent likeness. Reference amplitudes include
noise and light, so an amplitude match cannot by itself establish fidelity.
"""
from pathlib import Path
import cv2,numpy as np
import argparse,json


# Eye-centred model mm on the front camera. Keep samples inside the exposed
# regions in neutral and smile. Do not mix the bright backdrop into patches.
PATCHES={
    'forehead': (22,58,21,19),
    'brow': (32,17,21,5.6),
    'socket': (32,9,14,4.7),
    'temple': (49,23,10,9),
    'cheekbone': (39,-21,20,10),
    'cheek': (40,-34,13,12),
    'jaw': (42,-61,8,16),
    'chin': (8,-89,13,11),
}


# Additional neutral comparison regions in the fixed projection of
# virtual_camera.setup(). Coordinates use a 322 x 403 reference frame.
# Keep the patch centres well inside the skin, away from hair and eyes.
TURN={
    'profile':{
        'forehead':(108,122,28,21),'temple':(152,165,25,24),
        'nose':(61,221,15,12),'cheekbone':(128,215,36,22),
        'cheek':(140,242,28,20),'jaw':(140,275,26,20),
        'ear':(208,216,16,19),'scalp':(205,109,32,28)},
    'oblique':{
        'forehead':(127,122,34,21),'temple':(216,163,24,22),
        'nose':(99,222,21,15),'cheekbone':(192,217,35,19),
        'cheek':(196,245,30,18),'jaw':(200,280,23,19),
        'ear':(279,215,15,21),'scalp':(207,96,26,23)}}
WIDTH={'front':193.,'oblique':193.+35.*np.sin(np.deg2rad(47.)),'profile':228.}

def sample(im,scale,camera='front'):
    rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB).astype('f')
    lab=cv2.cvtColor(rgb/255.,cv2.COLOR_RGB2LAB)
    lum=rgb@np.float32([.2126,.7152,.0722])
    a=cv2.GaussianBlur(lum,(0,0),.29*scale)
    b=cv2.GaussianBlur(lum,(0,0),1.05*scale)
    out={}
    h,w=im.shape[:2]
    regions=TURN.get(camera,PATCHES)
    for name,(x,y,dx,dy) in regions.items():
        for side in ((-1,1) if camera=='front' else (0,)):
            if side:
                cx=w*.5+x*side*scale
                cy=h*.5-(y+12)*scale
            else:
                cx=w*.5+(x-161.)*w/322.
                cy=h*.5+(y-201.5)*w/322.
                dx,dy=dx*WIDTH[camera]/322.,dy*WIDTH[camera]/322.
            iy,ix=np.rint([cy,cx]).astype(int)
            rx=max(round(dx*scale*.5),2)
            ry=max(round(dy*scale*.5),2)
            r=np.s_[iy-ry:iy+ry,ix-rx:ix+rx]
            if not lum[r].size:raise ValueError('Capture does not include '+name)
            stats=(np.median(rgb[r],(0,1)),np.median(lab[r],(0,1)),
                   np.std(lum[r]-a[r]),np.std(a[r]-b[r]))
            out[name+('_l' if side<0 else '_r' if side>0 else '')]=np.round(np.hstack(stats).astype(float),3)
    return out


def perioral_regions(fit,pose,w,h):
    """Measure live upper-lip shade in the posed rig's own coordinate system."""
    from anatomy import face_shapes
    from articulation import normalised,pose_weights,sample_mesh
    from nasal import RIM,pair
    from observations import SAMPLES
    from virtual_camera import setup
    _,_,center,_,px=setup(fit,pose,'face',w,h,'front')
    y,x=np.ogrid[:h,:w]
    x=(x+.5-w/2)/px+center[0]
    y=(h/2-y-.5)/px+center[1]
    vertices=normalised(fit,sample_mesh(fit,pose_weights()[pose],face_shapes(fit)))
    cx,cy,_=vertices[np.r_[RIM,pair(RIM,-1)]].mean(0)
    mouth=fit.studies[pose]['mouth']
    u=(x-.5*(mouth['left']+mouth['right']))/(.5*mouth['width'])
    above=y-np.interp(u,SAMPLES,mouth['lips'][0])
    dx=abs(x-cx)
    below=cy-y
    return {'centralGroove':(dx<6.)&(below>1.3)&(above>1.3),
            'upperLipSkin':(dx>6.)&(dx<18.)&(below>3.1)&(above>1.7),
            'alarBand':(dx<19.)&(below<-1.65)&(below>-10.4),
            'noseBase':(dx<5.4)&(below>-4.)&(below<1.6)}


def perioral_delta(image,reference,masks):
    # Smoothing at a fixed anatomical radius keeps the comparison local
    # without letting a shift of one whisker dominate a region.
    width=image.shape[1]
    def low(im):
        lab=cv2.cvtColor(im.astype('f')/255,cv2.COLOR_BGR2LAB)
        return cv2.GaussianBlur(lab,(0,0),1.52*width/WIDTH['front'])
    delta=low(image)-low(reference)
    return {name:dict(pixels=int(m.sum()),deltaE=round(float(np.linalg.norm(delta[m],axis=1).mean()),3)
                       if m.any() else None) for name,m in masks.items()}


def evaluate(images,actor,pose,camera='front',reference_bgr=None,fit=None):
    base=actor+'-face-'+pose+'-'
    rows={}
    shape=None
    local={}
    if fit is not None and camera!='front':raise ValueError('Perioral shade needs the front camera')
    for name in ['ref','Albedo','Beauty']:
        path=images/(base+name+('.jpg' if name=='ref' else '.png'))
        if not path.exists() and name=='Albedo':continue
        frame=reference_bgr if name=='ref' and reference_bgr is not None else cv2.imread(str(path))
        if frame is None:raise FileNotFoundError(path)
        if shape and frame.shape!=shape:raise ValueError('Camera crops differ')
        shape=frame.shape
        rows[name]=sample(frame,frame.shape[1]/WIDTH[camera],camera)
        if fit is not None:
            if name=='ref':
                masks=perioral_regions(fit,pose,shape[1],shape[0])
                reference=frame
            else:
                local[name]=perioral_delta(frame,reference,masks)
    data={}
    for mode in rows:
        patches={}
        for key,a in rows[mode].items():
            ref=rows['ref'][key]
            delta=float(np.linalg.norm(a[3:6]-ref[3:6]))
            fine,mid=a[6:]/np.maximum(ref[6:],.01)
            patches[key]=dict(rgb=a[:3].tolist(),lab=a[3:6].tolist(),distance=round(delta,3),
                              fine=float(a[6]),mid=float(a[7]),fineRatio=round(float(fine),4),
                              midRatio=round(float(mid),4))
        summary={k:round(float(np.median([v[k] for v in patches.values()])),4)
                 for k in ('distance','fineRatio','midRatio')}
        data[mode]=dict(median=summary,patches=patches)
        if mode in local:data[mode]['perioral']=local[mode]
    return data


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('images',type=Path)
    a.add_argument('--camera',choices=list(WIDTH),default='front')
    a.add_argument('--subjects',nargs='+')
    a.add_argument('--poses',nargs='+',default=['neutral','full'])
    a.add_argument('--out',type=Path)
    a.add_argument('--detail',action='store_true')
    a.add_argument('--perioral',action='store_true',help='Measure the skin between the nose and upper lip for a fitted face')
    o=a.parse_args()
    from plate import selection
    o.subjects=selection(o.subjects)
    if o.perioral:
        if o.camera!='front':a.error('--perioral requires --camera front')
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
        from conform import conform
    report={'units':'median Lab distance (CIE76), standard deviation ratios vs registered reference',
            'camera':o.camera,'widthMm':float(WIDTH[o.camera]),'measurements':{}}
    for name in o.subjects:
        report['measurements'][name]={}
        fit=conform(name) if o.perioral else None
        for pose in o.poses:
            result=evaluate(o.images,name,pose,o.camera,fit=fit)
            report['measurements'][name][pose]=result
            print(name,pose,*(mode+' '+' '.join(str(v) for v in r['median'].values())
                             for mode,r in result.items() if mode!='ref'))
            if o.detail:
                for p in result['ref']['patches']:
                    print(p.ljust(13),*['%3d %3d %3d | %4.1f %4.1f  '%(*r['rgb'],r['fine'],r['mid'])
                        for r in [v['patches'][p] for v in result.values()]])
    path=o.out or o.images/'skin-stats.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
