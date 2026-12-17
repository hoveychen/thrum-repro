"""Look for the matte through the canthus in fixed-size 45 degree close-ups.

This catches gaps *inside* the socket that a silhouette-based surface test misses.
Only score the central socket crop as the backdrop is visible outside the face.
"""
import argparse,json
from pathlib import Path
from PIL import Image
import numpy as np
from plate import plate,ROOT

def matte(frame):
    raw=frame.with_name(frame.stem+'-rgba.png')
    if raw.exists():image=np.asarray(Image.open(raw).convert('RGBA'))
    else:image=np.asarray(Image.open(frame).convert('RGB'))
    h,w=image.shape[:2]
    crop=image[int(.35*h):int(.61*h),int(.3*w):int(.685*w)]
    if raw.exists():return int(np.sum(crop[:,:,3]<250))
    return int(np.sum(np.all(crop==[37,47,51],axis=2)))

if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT/'pipeline'))
    from capture_set import bundled_roster
    a=argparse.ArgumentParser()
    a.add_argument('--input',required=True,type=Path)
    a.add_argument('--before',type=Path)
    a.add_argument('--out',required=True,type=Path)
    a.add_argument('--names',nargs='+',default=bundled_roster(ROOT))
    o=a.parse_args()
    o.out.mkdir(exist_ok=True,parents=True)
    stats={}
    rows=[]
    for subject in o.names:
        frames={}
        if o.before:frames['before']=o.before/(subject+'-orb45.png')
        frames['current']=o.input/(subject+'-orb45.png')
        stats[subject]={key:matte(path) for key,path in frames.items()}
        row=[]
        for key,path in frames.items():
            im=Image.open(path)
            w,h=im.size
            target=o.out/(subject+'-'+key+'.png')
            im.crop((round(.274*w),round(.268*h),round(.737*w),round(.692*h))).save(target)
            row.append(target)
        rows.append(row)
    if o.before:plate(o.out/'eye-closure.jpg',rows,['INITIAL   /   45°','INNER LID   /   45°'],width=540,aspect=1.61)
    (o.out/'eye-pixels.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
    if any(v['current']>0 for v in stats.values()):raise SystemExit(1)
