"""Compare a neutral, frontal WebGL or Blender render to its portrait in pupil coordinates.

This diagnostic aligns translation, roll and scale only. Landmark differences
are two-dimensional fractions of the apparent pupil span. Review the pictures
as well. Camera perspective, lighting and detector noise all affect the result.
"""
import argparse,json,os,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import digest,roster
from landmarks import measure

REGIONS={
    'leftLid':[33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7],
    'rightLid':[263,466,388,387,386,385,384,398,362,382,381,380,374,373,390,249],
    'brows':[70,63,105,66,107,55,65,52,53,46,300,293,334,296,336,285,295,282,283,276],
    'nose':[168,6,197,195,5,4,1,2,98,97,327,326,48,278],
    'lips':[61,40,37,0,267,270,291,321,314,17,84,91,78,13,308,14],
    'chin':[152,148,176,377,400,175,199],
    'jaw':[234,93,132,58,172,136,150,149,454,323,361,288,397,365,379,378]
}
LENGTHS={'lidGapA':(159,145,1),'lidGapB':(386,374,1),'browHeightA':(105,468,1),
         'browHeightB':(334,473,1),'noseWidth':(98,327,0),'noseHeight':(468,2,1),
         'mouthWidth':(61,291,0),'lipThickness':(0,17,1),'mouthHeight':(468,13,1),
         'chinHeight':(468,152,1),'cheekWidth':(234,454,0),'jawWidth':(172,397,0)}

def transform(points):
    vector=points[473]-points[468]
    span=np.linalg.norm(vector)
    if span<24:raise ValueError('Need a larger front-facing portrait')
    x,y=vector/span
    rotation=np.array([[x,y],[-y,x]])/span
    center=points[[468,473]].mean(0)
    return rotation,center


def aligned(path,size=760,span=175):
    entry=json.loads(path.with_suffix('.points.json').read_text())
    points=np.array(entry['points'])
    if len(points)!=478 or digest(path)!=entry['sha256']:raise ValueError('Missing or stale landmarks '+str(path))
    rotation,center=transform(points[:,:2])
    target=np.array([size*.5,size*.47])
    mat=np.c_[rotation*span,target-(rotation@center)*span]
    img=cv2.imread(str(path))
    if img is None:raise ValueError(path)
    crop=cv2.warpAffine(img,mat,(size,size),flags=cv2.INTER_LANCZOS4,borderValue=(29,23,19))
    return (points[:,:2]-center)@rotation.T,Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))


def describe(points,ref):
    delta=np.linalg.norm(points-ref,axis=1)*100
    return dict(medianDriftPct={k:round(float(np.median(delta[v])),2) for k,v in REGIONS.items()},
                distancesPct={k:round(float(100*(points[b,axis]-points[a,axis])),2)
                              for k,(a,b,axis) in LENGTHS.items()})


def board(items,path,size=760):
    gap=8
    width=len(items)*(size+gap)+gap
    sheet=Image.new('RGB',(width,size+64),'#101618')
    pen=ImageDraw.Draw(sheet)
    title=ImageFont.load_default(size=22)
    for i,(label,image) in enumerate(items):
        x=gap+i*(size+gap)
        pen.text((x+9,15),label,font=title,fill='#fad4a2')
        sheet.paste(image,(x,55))
    sheet.save(path,quality=96,subsampling=0)


def compare(name,renders,labels,out,extra=True):
    roster([name])
    out.mkdir(exist_ok=True,parents=True)
    source=ROOT/'sources'/name
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/mpl'))
    os.environ['THRUM_OFFLINE']='1'
    if any(not p.is_file() for p in renders):raise ValueError('Missing view')
    measure(renders)
    base=[('Portrait',source/'concept.png')]
    if extra:base.append(('Neutral study',source/'front.png'))
    paths=base+list(zip(labels,renders,strict=True))
    if len(set(labels+[l for l,_ in base]))!=len(paths):raise ValueError('Duplicate caption')
    items=[]
    data={}
    for i,(label,path) in enumerate(paths):
        pts,rgb=aligned(path)
        if i==0:ref=pts
        data[label]=dict(sha256=digest(path),**describe(pts,ref))
        items.append((label,rgb))
    board(items,out/'aligned.jpg')
    (out/'landmarks.json').write_text(json.dumps(dict(subject=name,
        method='MediaPipe in a shared pupil frame. Distances as percent of 2D pupil spacing, no shape warp.',
        views=data),indent=2)+'\n')
    print(out/'aligned.jpg')
    for key in LENGTHS:print(key,*[v['distancesPct'][key] for v in data.values()])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('renders',type=Path,nargs='+')
    p.add_argument('--labels',nargs='+')
    p.add_argument('--omit-neutral',action='store_true')
    p.add_argument('--out',required=True,type=Path)
    opt=p.parse_args()
    compare(opt.name,opt.renders,opt.labels or [p.stem for p in opt.renders],opt.out,not opt.omit_neutral)
