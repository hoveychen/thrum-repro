"""Audit colour and shape changes between casting, capture and actual renders.

Only translation, scale and roll are aligned for display. Colours use fixed
local patches, with the lips and eyes located on each image separately.
This is a diagnostic of image differences, not an attractiveness score.
"""
import argparse,json,os
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from likeness import ROOT,aligned,measure,transform,describe,roster,digest,board
from pupil import measure as iris
from ocular_response import source as panel
from workflow import write


def nasal_response(rgb,reg,mid,matrix):
    """Meter the visible nostril wall relative to the surrounding ala.

    Sample at constant pupil scale around each image's own landmarks.
    Comparing a dark pixel with the same pixel in another image is very
    sensitive to the small displacement from a change of viewing angle.
    """
    from nostril_fit import COORD,response
    result=[]
    for keys in ([75,97],[305,326]):
        origin=reg[keys].mean(0)
        grid=((origin+COORD*[1.,-1.]/62.5)@np.linalg.inv(matrix.T)+mid).astype('f')
        tile=cv2.remap(rgb,grid,None,cv2.INTER_LINEAR)
        result.append(response(tile))
    return result


def sample(path):
    frame=Image.open(path).convert('RGB')
    rgb=np.array(frame)
    pts=np.asarray(json.loads(path.with_suffix('.points.json').read_text())['points'])[:,:2]
    matrix,mid=transform(pts)
    span=float(np.linalg.norm(pts[473]-pts[468]))
    reg=(pts-mid)@matrix.T
    def patch(x,y,r,h=None):
        a,b=np.mgrid[-1.:1.01:.054,-1.:1.01:.054]
        xy=(np.stack([b*r+x,a*(h or r)+y],axis=2)@np.linalg.inv(matrix.T))+mid
        pixels=cv2.remap(rgb,xy.astype('f'),None,cv2.INTER_LINEAR)
        return pixels[(a*a+b*b)<1.]
    def summary(rgb):
        med=np.median(rgb,axis=0).astype('f')
        lab=cv2.cvtColor((med/255.).reshape(1,1,3),cv2.COLOR_RGB2LAB)[0,0]
        return dict(rgb=med.astype(int).tolist(),lab=lab.astype(float).round(2).tolist())
    items={}
    eyes=[]
    for i,side in enumerate((-1,1)):
        k=('Left','Right')[i]
        items['cheek'+k]=summary(patch(.58*side,.415,.104))
        items['lowerLid'+k]=summary(patch(.478*side,.147,.089,.036))
        items['temple'+k]=summary(patch(.717*side,-.16,.068))
        items['forehead'+k]=summary(patch(.325*side,-.626,.125))
        a,b,u,v,t=([33,133,159,145,468],[362,263,386,374,473])[i]
        radius=float(np.clip(np.ptp(pts[t+1:t+5,0])*31.25/span,5.3,6.4))
        zone=iris(rgb,pts[t],span/62.5,radius)
        zone['catchlight']=panel(rgb,pts[t],span/62.5,radius)
        shift=reg[t]-(reg[a]+reg[b])*.5
        zone['centrePct']=(shift*100).round(2).tolist()
        zone['verticalPct']=round(100.*float((reg[t,1]-reg[u,1])/max(.001,reg[v,1]-reg[u,1])),2)
        zone['widthPct']=round(100.*float(reg[b,0]-reg[a,0]),2)
        eyes.append(zone)
        for tag,d in [('inner',-.14),('outer',.14)]:
            items['sclera'+k+tag]=summary(patch(reg[t,0]+d*side,reg[t,1]+.011,.023,.014))
    for k,i,j in [('upperLip',0,13),('lowerLip',14,17)]:
        x,y=.5*(reg[i]+reg[j])
        items[k]=summary(patch(x,y,.155,.023))
    for k,i,r in [('nose',1,.065),('chin',200,.086),('bridge',6,.062)]:
        items[k]=summary(patch(*reg[i],r))
    return dict(sha256=digest(path),ipdPx=round(span,1),patches=items,eyes=eyes,
                nasal=nasal_response(rgb,reg,mid,matrix)),reg


def compare(name,paths,labels,out):
    d=ROOT/'sources'/name
    inputs=[d/'concept.png',d/'front.png',*paths]
    if len(set(labels+['Cast','Neutral']))!=len(inputs):raise ValueError('Specify unique labels')
    measure(paths)
    out.mkdir(parents=True,exist_ok=True)
    records,tiles={},[]
    for label,path in zip(['Cast','Neutral',*labels],inputs,strict=True):
        data,points=sample(path)
        if not records:ref=points
        data.update(describe(points,ref))
        records[label]=data
        _,image=aligned(path,860,198)
        tiles.append((label,image))
        image.save(out/(label+'.jpg'),quality=96,subsampling=0)
        print(label,*(data['patches'][key]['rgb'] for key in ('cheekLeft','cheekRight','upperLip','lowerLip')),
              *(z['verticalPct'] for z in data['eyes']))
    board(tiles,out/'aligned.jpg',860)
    write(out/'readings.json',dict(subject=name,method='Median sRGB in landmarks and local pupil coordinates. Left and right refer to image. Eye measurements use an assumed 62.5 mm pupil span.',images=records))
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('paths',nargs='+',type=Path)
    p.add_argument('--labels',nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    roster([args.name])
    if not all(name.isalnum() for name in args.labels):raise ValueError('Use short alphanumeric labels')
    os.environ['THRUM_OFFLINE']='1'
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/mpl'))
    compare(args.name,args.paths,args.labels,args.out)
