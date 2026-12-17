"""Compare isolated strand renders with all four registered reference views.

Use hair_compare.py --isolated with the same head, zoom and neutral pose for
each candidate. The recovered camera calibration is fixed across all rows.
These are fit diagnostics on training images. They are sensitive to lighting,
pose, e.g. strands hidden by the fitted ear, and uncertainty in the cameras.
"""
from pathlib import Path
import argparse,sys
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from hair_compare import ROOT,roster
from hair_volume import VIEWS
from hair_orientation import image_field,line
from hair_coverage import thin_metrics
from workflow import read,write
from capture_set import digest


def calibration(name,path,root=ROOT):
    source=read(path or root/'exports'/name/'hair/hair.json')
    volume=source.get('volume',source)
    cams=volume['maps']
    center=np.asarray(volume['originMm'])
    return center,[(np.asarray(cams[k]['projectionScale']),np.asarray(cams[k]['offsetPx'])) for k in VIEWS]


def observed(rgb):
    return cv2.GaussianBlur((255.-rgb.mean(2)).astype('f'),(0,0),3.)>62.


def isolate(source,camera,gate,center):
    """Align the gate to the observed pixels in millimetres. No per-render fitting."""
    scale,offset=camera
    rgb=cv2.imread(str(source))
    n=gate['size']
    if rgb is None or rgb.shape[:2]!=(n,n) or np.linalg.norm(center-gate['center'])>.1:
        raise ValueError(f'Check the calibrated gate for {source}')
    transform=np.diag(scale*gate['width']/n)
    mat=np.c_[transform,offset-transform@np.full(2,n/2)]
    out=cv2.warpAffine(rgb,mat,(1024,1024),borderValue=(255,255,255),flags=cv2.INTER_LINEAR)
    return out[:,:,::-1].copy()


def compare(observation,images,scale):
    mask=observed(observation)
    region=[observed(x) for x in images]
    common=np.logical_and.reduce([mask,*region])
    core=cv2.erode(common.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)))!=0
    data=image_field(observation,mask)
    active=core&(np.linalg.norm(data,axis=2)>.4)
    reference=line(data[active])
    if len(reference)<1000:
        raise ValueError('Insufficient common evidence for strand orientation')
    def edge(sel):
        return sel&(cv2.erode(sel.astype('uint8'),np.ones((3,3),'uint8'))==0)
    def distance(a,b):
        return cv2.distanceTransform((~a).astype('uint8'),cv2.DIST_L2,5)[b]/np.mean(scale)
    rows=[]
    for image,sel in zip(images,region):
        d=line(image_field(image,sel)[active])
        diff=np.degrees(np.arccos(np.clip(abs(np.sum(d*reference,1)),0.,1.)))
        dist=np.r_[distance(edge(mask),edge(sel)),distance(edge(sel),edge(mask))]
        r=dict(commonPixels=len(diff),medianAngleDeg=round(float(np.median(diff)),2),
               fineHair=thin_metrics(observation,image,float(np.mean(scale))),
               meanAngleDeg=round(float(diff.mean()),2),
               silhouetteIoU=round(float((mask&sel).sum()/(mask|sel).sum()),4),
               edgeMm=np.percentile(dist,[50,90]).round(2).tolist(),
               meanSolidBrightness=round(float(image[core].mean()),2),
               sourceBrightness=round(float(observation[core].mean()),2))
        rows.append(r)
    return rows


def board(images,labels,out,width):
    pad=10
    space=47
    img=Image.new('RGB',(4*(width+pad)+pad,len(images)*(width+space)+pad),'#101618')
    pen=ImageDraw.Draw(img)
    font=ImageFont.load_default(size=max(18,int(width*.055)))
    for i,(label,row) in enumerate(zip(labels,images)):
        y=i*(width+space)
        pen.text((pad+4,y+11),label,font=font,fill='#edd2a6')
        for j,rgb in enumerate(row):
            tile=Image.fromarray(rgb).resize((width,width),Image.Resampling.LANCZOS)
            img.paste(tile,(pad+j*(width+pad),y+space))
    img.save(out,quality=95,subsampling=0)


def study(name,folders,labels,out,registration=None,mode='all',width=378,root=ROOT):
    roster([name])
    out.mkdir(exist_ok=True,parents=True)
    center,cameras=calibration(name,registration,root)
    gates=[read(folder/(name+'-camera.json')) for folder in folders]
    if len(folders)!=len(labels):raise ValueError('Give each test a label')
    boards=[]
    summary=dict(subject=name,method='Fixed projections, confident common region',mode=mode,views={})
    from hair_field import sheet_view
    for i,key in enumerate(VIEWS):
        source=root/'sources'/name/'hair/views.png'
        target=sheet_view(source.parent,i)
        files=[folder/f'{name}-{i}-{mode}.png' for folder in folders]
        rgb=[isolate(path,cameras[i],gate,center) for path,gate in zip(files,gates)]
        rows=compare(target,rgb,cameras[i][0])
        scores=[dict(label=k,sha256=digest(path),**r) for k,r,path in zip(labels,rows,files)]
        summary['views'][key]=dict(source=digest(source),tile=i,renders=scores)
        print(key,[(r['medianAngleDeg'],r['silhouetteIoU'],r['edgeMm']) for r in rows])
        boards.append([target,*rgb])
    board(list(zip(*boards)),['Reference views',*labels],out/'turnaround.jpg',width)
    write(out/'comparison.json',summary)
    return summary


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('name')
    a.add_argument('folders',type=Path,nargs='+')
    a.add_argument('--labels',nargs='+',required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--registration',type=Path,help='Use another fixed calibration JSON')
    a.add_argument('--mode',choices=('all','cards','filaments'),default='all')
    a.add_argument('--width',type=int,default=378)
    study(**vars(a.parse_args()))
