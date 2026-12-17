"""Calibrate one shared portrait rig against registered reference images.

Optimise only a small set of lamp parameters. Each objective evaluation
uses the actual viewer and an unmodified rig. No spatial image residuals
are stored on the assets. The output is a proposal, separate from the
published viewer. Check it on expressions and rotations not used here.
"""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
import cv2,numpy as np
from playwright.sync_api import sync_playwright
from matched import subject,ROOT,conform
from virtual_camera import setup
from raster import read

# Coordinates are direction slopes, powers are Three.js intensities.
KEYS=('horizontal','vertical','key','fill','leftRim','rightRim','sky','green','blue','reflection','shadow')
STUDIO=np.array([.857,.67,4.339,.792,.423,.424,.870,.861,.758,1.358,.878])
BASE=np.array([.65,.60,4.68,.391,.74,.482,.68,.863,.768,1.,.79])
LOW=np.array([.29,.21,2.50,.03,.10,.11,.44,.74,.66,.54,.42])
HIGH=np.array([1.25,1.11,7.36,1.02,1.21,.98,1.73,1.073,1.143,1.63,.88])
STEP=np.array([.035,.037,.27,.12,.19,.15,.1,.047,.06,.12,.05])
PRIOR=np.array([.22,.28,1.8,.53,.58,.52,.53,.123,.14,.4,.19])
CONFIG="""(n)=>{
  let w=n[0],h=n[1]
  const cv=document.createElement('canvas')
  cv.width=w;cv.height=h
  const context=cv.getContext('2d',{alpha:false,willReadFrequently:true})
  const s=studio,l=s.lamps,light=l[0],surface=s.active.surface
  const radius=light.position.length()
  window.takeLight=(p)=>{
    const [x,y,key,fill,left,right,sky,g,b,k,shadow]=p
    light.position.set(x,y,1).setLength(radius)
    light.color.setRGB(1.,g,b)
    l.forEach((v,i)=>{v.intensity=p[i+2]})
    light.shadow.intensity=shadow
    s.bounce.intensity=sky
    surface.reflection.value=k
    s.render()
    context.imageSmoothingQuality='high'
    context.drawImage(s.canvas,0,0,w,h)
    return Array.from(context.getImageData(0,0,w,h).data)
  }
}"""

def prepare(browser,args,name,camera='front'):
    side=camera!='front'
    casting=getattr(args,'casting',False)
    slot={'oblique':'obliqueLeft','profile':'west'}.get(camera)
    folder=args.out/camera if side else args.out
    theta={'front':0,'oblique':47,'profile':90}[camera]
    n=448
    height=560
    o=SimpleNamespace(out=folder,views=['face'],poses=['neutral'],mode=['Beauty'],
                      width=n,height=height,names=[name],reference=camera,angle=0.,
                      lighting='Capture' if casting else 'Studio',key=theta,detail=1.,plate=250,url=args.url,
                      match_background=True,maps=args.maps,assets=getattr(args,'assets',None))
    page=browser.new_page(viewport=dict(width=n,height=height))
    page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
    page.on('console',lambda msg:print(msg.type,msg.text[:1200]) if msg.type=='error' else None)
    subject(page,name,o)
    fit=conform(name)
    _,m,_,_,s=setup(fit,'neutral','face',n,height,camera)
    target=read(folder/(name+'-face-neutral-ref.jpg'))
    mask=fit.d/'scan'/(slot+'-mask.png') if side else fit.d/'mask.png'
    labels=cv2.warpAffine(read(mask),m,(n,height),flags=cv2.INTER_NEAREST)
    skin=((labels[:,:,0]>150)&(labels[:,:,1]<110)&(labels[:,:,2]<120)).astype('B')
    margin=cv2.distanceTransform(skin,cv2.DIST_L2,5)
    y,x=np.mgrid[:height,:n]
    x,y=np.abs((x-.5*n)/s),(.5*height-y)/s-12
    # Keep away from the aperture, hairline edge, inferior mandible and 
    # high-contrast labelled boundaries, where a few pixels of drift dominate.
    zone=(x<56)&(y<74)&(y>-92)&(margin>2.7*s)
    zone&=~((x<31)&(y<-53)&(y>-82))
    zone&=~((x<21)&(y<-28)&(y>-46))
    stable=(y>=26)|(y<=-12)|(x<13)
    zone&=stable
    sign=1.
    if casting:
        # Match broad skin illumination to the original casting, including
        # the shadow below the eyes. Only use jointly visible skin.
        from portrait_pigment import measurements,warp,skin as bare
        a,b=[measurements(fit.d,k) for k in ('front','concept')]
        xy,support=warp(a,b,read(fit.d/'front.png').shape[:2])
        target=cv2.remap(read(fit.d/'concept.png'),xy,None,cv2.INTER_LINEAR)
        support*=cv2.remap(bare(read(fit.d/'hairmask.png')).astype('f'),xy,None,cv2.INTER_LINEAR)
        target=cv2.warpAffine(target,m,(n,height),flags=cv2.INTER_LINEAR)
        valid=cv2.warpAffine(support,m,(n,height))>.72
        zone=(valid&(margin>1.17*s)&(x<55)&(y<60)&(y>-92))
        zone&=~((x<30)&(y<-53)&(y>-82))
        zone&=~((x<19)&(y<-29)&(y>-44))
        sign=page.evaluate('studio.active.info.captureLight.side')
    if side:
        # The silhouette moves with camera pose. Use the registered
        # segmentation and exclude the lower neck and the mouth.
        zone=(x<92)&(y<73)&(y>-80)&(margin>4.1*s)
        zone&=~((y<-53)&(y>-82)&(np.arange(n)[None,:]<n*.47))
    width,h=n//5,height//5
    def small(rgb):return cv2.resize(rgb,(width,h),interpolation=cv2.INTER_AREA).astype(float)
    ref=small(target)
    good=small(zone.astype('f'))>.91
    if good.sum()<140:raise ValueError('Insufficient reliable skin samples for '+name)
    page.evaluate(CONFIG,[width,h])
    def render(settings):
        values=settings.tolist()
        values[0]*=sign
        rgba=page.evaluate('p=>takeLight(p)',values)
        pixels=np.reshape(rgba,(h,width,4))[:,:,:3].astype(float)
        return (pixels-ref)[good]
    return render

def score(d):
    return [round(float(x),3) for x in (np.median(abs(d)),np.mean(abs(d)),np.percentile(abs(d),90))]

def optimize(renderers,steps,base,side=False,casting=False):
    # A flat side study can have more fill and less key than the concept.
    low=LOW.copy()
    high=HIGH.copy()
    prior=BASE
    if casting:
        prior=STUDIO
        low[:4]=[.32,.18,2.4,.15]
        high[3:7]=[1.69,.92,.89,2.15]
    if side:
        low[:4]=[-.75,.10,.9,.20]
        high[3:7]=[2.15,1.52,1.52,2.4]
        prior=np.array([.32,.42,2.2,1.2,.51,.51,1.5,.9,.80,.85,.67])
    start=base.copy()
    def raw(p):
        return np.vstack([fn(p) for fn in renderers]).reshape(-1)
    def energy(x,p):
        d=x/12.
        return np.mean(np.sqrt(1.+d*d)-1.)+.004*np.sum(((p-prior)/PRIOR)**2)
    point=start.copy()
    data=initial=raw(start)
    damping=.11
    for i in range(steps):
        jac=[]
        for j,dx in enumerate(STEP):
            p=point.copy()
            step=dx if p[j]+dx<=high[j] else -dx
            p[j]+=step
            jac.append((raw(p)-data)*(PRIOR[j]/step))
        D=np.array(jac).T
        w=1./np.sqrt(1.+(data/12.)**2)
        scale=144*len(data)
        system=(D.T*w)@D/scale+(.008+damping)*np.eye(len(point))
        target=-(D.T*w)@data/scale-.008*(point-prior)/PRIOR
        diff=np.linalg.solve(system,target)*PRIOR
        for alpha in (1.,.58,.23):
            candidate=np.clip(point+diff*alpha,low,high)
            new=raw(candidate)
            if energy(new,candidate)<energy(data,point):
                point,data=candidate,new
                damping=max(.006,damping*.62)
                break
        else:damping*=2.6
        print(i,score(data),point.round(4).tolist(),flush=True)
    return dict(parameters=dict(zip(KEYS,np.round(point,6).tolist())),start=start.tolist(),
                units='absolute sRGB errors on downsampled skin patches, 8 bit',
                statistics=['median','mean','p90'],before=score(initial),after=score(data))

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--maps',type=Path)
    a.add_argument('--names',nargs='+')
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--steps',type=int,default=7)
    a.add_argument('--initial',type=Path)
    a.add_argument('--assets',type=Path,help='Private candidate characters directory')
    a.add_argument('--casting',action='store_true',help='Use skin visible in the original portrait and frontal capture')
    a.add_argument('--cameras',nargs='+',choices=['front','oblique','profile'],default=['front'],
                   help='Fit the front rig or a common camera-relative rig for the side studies')
    o=a.parse_args()
    from plate import selection
    o.names=selection(o.names)
    side='front' not in o.cameras
    if not side and o.cameras!=['front']:a.error('Calibrate the front separately from the sides')
    base=BASE.copy()
    if side and o.casting:a.error('The casting portrait provides a frontal camera only')
    if side or o.casting:base=STUDIO.copy()
    if o.initial:base=np.array(list(json.loads(o.initial.read_text())['parameters'].values()))
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        renderers=[prepare(browser,o,k,cam) for k in o.names for cam in o.cameras]
        result=optimize(renderers,o.steps,base,side,o.casting)
        browser.close()
    result.update(names=o.names,pose='neutral',cameras=o.cameras,casting=o.casting)
    o.out.mkdir(parents=True,exist_ok=True)
    (o.out/'rig.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
