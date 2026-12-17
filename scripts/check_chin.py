"""Locate long sharp lines across the underside of a jaw in matched renders.

Compare the central 1 mm luminance change with the average of its two
neighbours. A smooth shading ramp cancels. Average along an 8 mm segment
to avoid treating one freckle as a seam. This is a review aid. Real folds,
a whisker or a neck silhouette in the crop can also produce a response.
"""
from pathlib import Path
import argparse,hashlib,json
import cv2
import numpy as np
from compare_rebuild import paired_controls


def score(luma,span,drop,reference=None,visible=None):
    n=len(luma)
    if luma.shape!=(n,n) or not np.isfinite(luma).all() or span<=0:
        raise ValueError('Expected a calibrated square frame')
    px=n/span
    if px<3:raise ValueError('Fewer than three pixels per nominal millimetre')
    # The probes centre on the side of the chin. Exclude the lip roll
    # above and the neck below, in mm relative to the oral anchor.
    y,x=np.indices((n,n),dtype='f')
    down=drop+(y-(n-1)*.5)/px
    inside=((down>=18.)&(down<=40.)).astype('f')
    if visible is not None:
        # A filter footprint touching a vacated or hidden pixel can
        # invent a line. Keep the whole sampling kernel on the cheek.
        if visible.shape!=inside.shape:raise ValueError('Different visibility map')
        inside*=cv2.distanceTransform(visible.astype('B'),cv2.DIST_L2,5)>px+1
    signal=cv2.GaussianBlur(luma.astype('f'),(0,0),px*.23)
    best=(-1.,None)
    repeat=None
    r=round(4.*px)
    for deg in range(0,180,5):
        a=cv2.getRotationMatrix2D(((n-1)*.5,)*2,deg,1.)
        s=cv2.warpAffine(np.dstack([signal,inside]),a,(n,n))
        strip=cv2.blur(s,(1+2*r,1),borderType=cv2.BORDER_CONSTANT)
        def row(k):return cv2.remap(strip,x,y+k*px,cv2.INTER_LINEAR)
        m1,m0,p0,p1=[row(k) for k in (-1.5,-.5,.5,1.5)]
        valid=np.minimum.reduce([m1[:,:,1],m0[:,:,1],p0[:,:,1],p1[:,:,1]])>.999
        response=1.5*(p0[:,:,0]-m0[:,:,0])-.5*(p1[:,:,0]-m1[:,:,0])
        value=np.where(valid,abs(response),-1.)
        if reference is not None and deg==reference['angle']:
            col,row=reference['sample']
            if not valid[row,col]:raise ValueError('Previous sample is outside the chin region')
            repeat=round(float(value[row,col]),4)
        v,u=np.unravel_index(value.argmax(),value.shape)
        if value[v,u]>best[0]:
            coords=cv2.invertAffineTransform(a)@np.array([[u-r,u+r],[v,v],[1.,1.]])
            best=(float(value[v,u]),coords.T,deg,[int(u),int(v)])
    if best[1] is None:raise ValueError('No valid chin samples')
    return dict(peak=round(best[0],4),endsPx=best[1].round(1).tolist(),
                angle=best[2],sample=best[3],atPriorPeak=repeat)


def inspect(root,name,pose,level,prior=None):
    folder=root/name
    meta=json.loads((folder/'measurements.json').read_text())
    if meta['previewMaps'] or meta['lod']!=level:raise ValueError('Mismatched or preview render')
    results={}
    for view in ('chinEast','chinWest'):
        file=folder/f'{view}-{pose}-Beauty.png'
        image=cv2.imread(str(file))
        if image is None or len(image)!=meta['width']:raise ValueError('Invalid '+str(file))
        p,yaw,pitch,span=meta['cameras'][view]
        y=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        earlier=prior['views'][view] if prior is not None else None
        results[view]=dict(**score(y,span,-p[1],earlier),sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    context={k:meta[k] for k in ('width','light','rotation','lod')}
    context['cameras']={view:meta['cameras'][view] for view in results}
    return dict(mesh=meta['mesh'],context=context,views=results,
                weights=meta['poses'][pose],mouth=meta['mouth'],unit=meta['unit'])


def paired(old,new,pose):
    if old['context']!=new['context']:raise ValueError('Camera or light mismatch')
    # A new GLB can change the mouth anchor even at the same slider
    # settings. Allow one hundredth of a pixel of numerical roundoff.
    c=old['context']
    pixel=min(v[3] for v in c['cameras'].values())/c['width']
    origins=[]
    for r in (old,new):
        if not np.isfinite(r['unit']) or r['unit']<=0:raise ValueError('Invalid pupil calibration')
        origin=np.asarray(r['mouth'])/r['unit']
        if origin.shape!=(3,) or not np.isfinite(origin).all():raise ValueError('Invalid camera anchor')
        origins.append(origin)
    if (np.linalg.norm(origins[1]-origins[0])>.01*pixel or
        .47*abs(1./old['unit']-1./new['unit'])>.01*pixel):
        raise ValueError('Different camera anchor or distance')
    paired_controls({pose:(old['weights'],new['weights'])})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--before',type=Path,required=True)
    parser.add_argument('--after',type=Path,required=True)
    parser.add_argument('--pose',default='Rest')
    parser.add_argument('--lod',type=int,default=0)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    records={}
    for name in args.names:
        old=inspect(args.before,name,args.pose,args.lod)
        new=inspect(args.after,name,args.pose,args.lod,old)
        paired(old,new,args.pose)
        records[name]=dict(before=old,after=new)
        for key,row in old['views'].items():
            print(name,key,row['peak'],'to',new['views'][key]['atPriorPeak'],
                  'new peak',new['views'][key]['peak'])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
