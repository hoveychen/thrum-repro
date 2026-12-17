"""Calibrated forehead and temple checks on matched WebGL frames.

All positions are eye-centred model mm. Ranges are robust differences
between luminance percentiles. Fine structure is measured on local skin
independently of overall exposure and of the width of the highlight.
"""
from pathlib import Path
import cv2,json,numpy as np
import argparse

LUMA=np.float32([.21,.72,.07])

def crown_streaks(rgb,px):
    """Check for repeated, elongated dark lines on a shaved scalp.

    Trace the top outline against the matched study background. All
    offsets are horizontal or vertical distances in projected model mm,
    independent of crop and height. Foreshortening makes a stretched
    input patch easy to overlook in a direct overhead view.
    """
    background=np.median(np.vstack((rgb[:12,:12],rgb[:12,-12:])).reshape(-1,3),0)
    inside=np.linalg.norm(rgb-background,axis=2)>28.
    y,x=np.mgrid[:rgb.shape[0],:rgb.shape[1]].astype('f')
    first=inside.argmax(axis=0)
    distance=(y-first[None,:])/px
    region=(np.abs(x-rgb.shape[1]*.5)<32.*px)&(distance>3.1)&(distance<12.5)
    region&=inside&(first[None,:]>1)
    if region.sum()<3.*px*px:return None
    lum=rgb@LUMA
    def blur(a,u,v):
        return cv2.GaussianBlur(a,(0,0),max(.4,u*px),sigmaY=max(.4,v*px))
    # A line remains dark as the filter travels along it. Individual
    # shaved follicles and pores lose much of their contrast.
    band=blur(lum,.16,.25)-blur(lum,.95,.25)
    line=blur(band,.08,.91)
    score=np.maximum(0.,-line)
    local=blur(score**2,1.96,1.23)
    values=score[region]
    return dict(rms=round(float(np.sqrt(np.mean(values**2))),3),
                trough99=round(float(np.percentile(values,99)),3),
                cluster95=round(float(np.sqrt(np.percentile(local[region],95))),3))


def statistics(src):
    rgb=src[:,:,::-1].astype('f')
    y,x=np.mgrid[:rgb.shape[0],:rgb.shape[1]].astype('f')
    px=rgb.shape[1]/193.
    x=(x-rgb.shape[1]*.5)/px
    y=(rgb.shape[0]*.5-y)/px-12
    lum=rgb@LUMA
    def blur(a,size):return cv2.GaussianBlur(a,(0,0),max(.4,size*px))
    a=blur(lum,.28)
    b=blur(lum,1.14)
    c=blur(lum,3.8)
    fine=lum-a
    middle=a-b
    # Narrow horizontal relief remaining after 1.1 mm lateral averaging.
    ridge=cv2.GaussianBlur(a-b,(0,0),1.1*px,sigmaY=max(.35,.15*px))
    zones={'lateral':(abs(x)>23)&(abs(x)<44)&(y>32)&(y<56),
           'central':(abs(x)<23)&(y>32)&(y<56),
           'scalp':(abs(x)<25)&(y>68)&(y<83)}
    values={'crown':crown_streaks(rgb,px)}
    for key,region in zones.items():
        local=lum[region]
        if len(local)<20:raise ValueError('Insufficient pixels in '+key)
        metrics=dict(fine=np.std(fine[region]),middle=np.std(middle[region]),broad=np.std((b-c)[region]),
                     horizontal=np.std(ridge[region]),brightness=np.median(local))
        values[key]={k:round(float(v),3) for k,v in metrics.items()}
        values[key]['rgb']=np.round(np.median(rgb[region],0),1).tolist()
    for height in (65,52,40,31):
        window=(abs(x)<41)&(abs(y-height)<4)
        section=lum[window]
        values['strip'+str(height)]=dict(span=round(float(np.ptp(np.percentile(section,[10,90]))),3),
               profile=[round(float(np.median(lum[(abs(x-pos)<5.)&(abs(y-height)<5.)])),2)
                        for pos in (-46,-30,-15,0,15,30,46)])
    return values


def macro_statistics(src):
    """Measure relief of the lateral lower fold on a 112 mm macro shot.

    Positive warmth means the valley remains redder than the local skin.
    Use the same physical aperture and filter bandwidths at every scale.
    """
    rgb=src[:,:,::-1].astype('f')
    y,x=np.mgrid[:rgb.shape[0],:rgb.shape[1]].astype('f')
    px=rgb.shape[1]/112.
    x=(x-rgb.shape[1]*.5)/px
    y=(rgb.shape[0]*.5-y)/px+49.
    def ridge(a):
        filt=lambda sigma:cv2.GaussianBlur(a,(0,0),px*1.05,sigmaY=px*sigma)
        return filt(.21)-filt(1.40)
    band=ridge(rgb@LUMA)
    chroma=ridge(rgb[:,:,0]-rgb[:,:,1])
    results={}
    for side,sign in [('left',-1),('right',1)]:
        for name,lo,hi in [('lower',34.,41.5),('upper',42.3,53.)]:
            region=(x*sign>14.5)&(x*sign<38.)&(y>lo)&(y<hi)
            local=band[region]
            if len(local)<20:raise ValueError('Insufficient pixels in '+name)
            trough=region&(band<np.percentile(local,10.))
            metrics=dict(contrast=np.std(local),trough=np.mean(band[trough]) if trough.any() else 0.,
                         warmth=np.mean(chroma[trough]) if trough.any() else 0.)
            results[side+'.'+name]={k:round(float(v),3) for k,v in metrics.items()}
    return results


def compare(folder,name,pose,macro=False):
    rows={}
    path=folder/(name+('-forehead-' if macro else '-face-')+pose)
    for mode in ('ref','Beauty','Matte','NoWrap','Albedo','Pressure','Slope','Flat'):
        p=Path(str(path)+'-'+mode+('.jpg' if mode=='ref' else '.png'))
        if not p.exists() and mode not in ('ref','Beauty'):continue
        image=cv2.imread(str(p))
        if image is None:raise FileNotFoundError(p)
        rows[mode]=macro_statistics(image) if macro else statistics(image)
    return rows


def tracks(still,peak,frames):
    """Inspect persistent single lines for a double image during motion.

    Only compare a pair of well separated, dominant valleys. Multiple
    resting wrinkles, a new expression line and held-light changes are
    valid and cannot be scored as splitting of a single known valley.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    stack=np.stack([a[:,:,::-1].astype('f')@LUMA for a in (still,peak,*frames)])
    _,h,w=stack.shape
    px=w/112.
    result=[]
    for x in range(-40,41,5):
        lo,hi=np.rint(w*.5+(x+np.array([-4.,4.]))*px).astype(int)
        data=np.mean(stack[:,:,lo:hi],axis=2)
        profile=gaussian_filter1d(data,.15*px)-gaussian_filter1d(data,1.3*px)
        def valleys(y):
            ids=find_peaks(-y,prominence=1.95,distance=.65*px,height=1.8)[0]
            return [(49.+(h*.5-i)/px,-float(y[i])) for i in ids]
        initial,goal,*trace=[valleys(line) for line in profile]
        for start,value in initial:
            if value<4.2 or not (30.<start<57.):continue
            def neighbours(row,pos,d):return [(p,v) for p,v in row if abs(p-pos)<d]
            candidates=neighbours(goal,start,3.8)
            if not candidates:continue
            end,depth=max(candidates,key=lambda v:v[1])
            if depth<5. or abs(end-start)<.87:continue
            left,right=sorted((start,end))
            def between(row):
                return [(p,v) for p,v in row if left-.48<=p<=right+.48]
            if any(v>.41*value and p!=start for p,v in between(initial)):continue
            if any(v>.41*depth and p!=end for p,v in between(candidates)):continue
            motion=[]
            for row in trace:
                chosen=sorted(between(row),key=lambda a:-a[1])
                motion.append([(p,v) for p,v in chosen if v>max(2.8,.26*min(value,depth))][:2])
            if not motion[0] or not motion[-1]:continue
            if max(abs(motion[0][0][0]-start),abs(motion[-1][0][0]-end))>1.3:continue
            split=[round(i/(len(motion)-1),3) for i,a in enumerate(motion) if
                   i not in (0,len(motion)-1) and len(a)>1 and a[1][1]>.22*a[0][1]
                   and abs(a[1][0]-a[0][0])>.83]
            if len(motion[0])>1 or len(motion[-1])>1:continue
            result.append(dict(xMm=x,referenceMm=[round(start,3),round(end,3)],
                centersMm=[[round(float(p),3) for p,v in row] for row in motion],doubleAt=split))
    return result


def movement(folder,name,pose):
    """The five steps are resolved with the same pose weights as the inspector."""
    path=folder/(name+'-forehead-'+pose)
    get=lambda suffix:cv2.imread(str(path)+'-'+suffix)
    sequence=[get('Beauty:Amount='+step+'.png') for step in ('0','0.25','0.5','0.75')]+[get('Beauty.png')]
    if any(img is None for img in sequence):raise ValueError('Missing motion frame in '+str(folder))
    original=folder/(name+'-forehead-neutral-ref.jpg')
    still=cv2.imread(str(original)) if original.exists() else sequence[0]
    return tracks(still,get('ref.jpg'),sequence)


def review(folder,name):
    """Write a hash-bound diagnostic for the repeatable face review."""
    import hashlib
    shots=folder/'forehead'
    frame=compare(folder/'front',name,'neutral')
    poses=('neutral','surprise','stretch','compress','anger')
    macro={k:compare(shots,name,k,True) for k in poses}
    motion={k:movement(shots,name,k) for k in poses if k!='neutral'}
    def digest(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    files=[*shots.glob(name+'-forehead-*.png'),*shots.glob(name+'-forehead-*-ref.jpg')]
    files.extend((folder/'front').glob(name+'-face-neutral-*.*'))
    hashes={p.relative_to(folder).as_posix():digest(p) for p in sorted(files)}
    report=dict(files=hashes,portrait=frame,macro=macro,motion=motion)
    path=folder/'forehead.json'
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report



if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('images',type=Path)
    a.add_argument('--subjects',nargs='+')
    a.add_argument('--poses',nargs='+',default=['neutral','full'])
    a.add_argument('--review',action='store_true',help='Measure a complete matched render set for one subject')
    a.add_argument('--macro',action='store_true',help='Use 112 mm forehead camera crops')
    a.add_argument('--out',type=Path)
    opts=a.parse_args()
    from plate import selection
    opts.subjects=selection(opts.subjects)
    if opts.review:
        if len(opts.subjects)!=1:a.error('--review needs one subject')
        review(opts.images,opts.subjects[0])
        raise SystemExit(0)
    results={}
    for name in opts.subjects:
        results[name]={}
        for pose in opts.poses:
            rows=compare(opts.images,name,pose,opts.macro)
            results[name][pose]=rows
            if opts.macro:
                print(name,pose,*[(mode,*(round(data[side+'.lower'][key],1) for side in ('left','right') for key in ('contrast','warmth'))) for mode,data in rows.items()])
                continue
            print(name,pose,*[(mode,round(data['strip52']['span'],1),
                        *(round(data['central'][key],2) for key in ('fine','middle','horizontal')))
                    for mode,data in rows.items()])
    output=opts.out or opts.images/'forehead.json'
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(dict(widthMm=112 if opts.macro else 193,stripMm=None if opts.macro else [-41,41,48,56],percentiles=[10,90],
                   units='8 bit sRGB luminance levels',results=results),indent=2,allow_nan=False)+'\n')
