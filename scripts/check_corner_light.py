"""Audit exposure at a lip corner independently of brightness in the incisors.

Register to the end of each opening in physical coordinates. Measure the
last visible mm of the curved wet margin, the adjacent posterior teeth
and the cheek in the same picture. Missing views stay unscored.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from measure_fit import ROOT,parse,parts,conform
from raster import read,raster
from check_corners import trace
from corner_profile import CAMERAS,section
from corner_check import EXPOSURE_VIEWS,exposure_tag
from returns import get,sheet
from workflow import write
from capture_set import digest,roster

LUMA=np.float32([.2126,.7152,.0722])
STRIPS={'tip':(.16,2.4),'last':(2.4,5.5),'near':(5.5,9.),'front':(9.,14.)}


def screen(rgb,aperture,teeth,mm,backed=None):
    """Anchor a sampling window to the near-side aperture in this image."""
    r=max(1,int(round(.22/mm)))
    filled=cv2.morphologyEx(aperture.astype('B'),cv2.MORPH_CLOSE,np.ones((2*r+1,)*2,'B'))
    data=section(filled,mm)
    if data is None:return
    inner=cv2.erode(filled,np.ones((2*r+1,)*2,'B'))>0
    x=(data['end']-np.arange(rgb.shape[1]))*mm
    result={}
    light=rgb.astype('f')@LUMA
    for tag,(start,stop) in STRIPS.items():
        band=inner&((x>=start)&(x<stop))
        if band.sum()*mm**2<.35:continue
        row=dict(areaMm2=round(float(band.sum()*mm**2),3))
        if backed is not None:
            row['backgroundFraction']=round(float((~backed[band]).mean()),3)
            band&=backed
        if band.any():row['enamelFraction']=round(float(teeth[band].mean()),3)
        for kind,idx in [('aperture',band),('enamel',band&teeth),('tissue',band&~teeth)]:
            if idx.sum()*mm**2>=.25:
                row[kind]=np.percentile(light[idx],[10,50,90]).round(2).tolist()
        result[tag]=row
    return result


def reference(fit,key,view):
    data=get(fit,key,view)
    if data is None:return
    seg,matrix,*_=data
    item=sheet(fit.d/'performance',view)[0][key]
    if item.get('mirror'):return
    x,y,a,b=item['cell']
    path=fit.d/'performance'/('rim-'+view+'.png')
    rgb=cv2.resize(read(path),(2048,2048),interpolation=cv2.INTER_AREA)[y:b,x:a]
    return screen(rgb,seg>=3,seg==7,abs(matrix[0,0]))


def tooth_cover(enamel,visible,lining,mm):
    """Report soft tissue covering a visible cusp, including long flat cuts.

    Compare against the tooth surface behind the lining. Following a
    natural biting edge without hiding enamel does not count as a cut.
    """
    clipped=enamel&lining
    line=visible[:-1]&clipped[1:]
    # Allow for quantisation on a slightly tilted horizontal edge.
    rows=max(1,int(round(.3/mm)))
    width=0
    for j in np.flatnonzero(line.any(1)):
        x=np.flatnonzero(line[j:j+rows].any(0))
        width=max(width,max(map(len,np.split(x,np.flatnonzero(np.diff(x)>1)+1))))
    return dict(coveredMm2=round(float(clipped.sum()*mm**2),3),
                flatEdgeMm=round(float(width*mm),3))


def render(rgb,frame,profile,meshes,weights,yaw):
    """Locate the near end using the posed mesh, including its rear wall."""
    h,w=rgb.shape[:2]
    cam=frame['camera']
    scale=cam['pupilSpanMm']/profile['ipd']
    mm=cam['heightMm']/h
    anchor=profile['oralLight']
    roll=trace(anchor,weights)[0][int(yaw>0)]
    eye=np.asarray(profile['eye'])
    origin=np.asarray(anchor['originMeters'])
    target=eye+np.asarray(cam['targetMm'])/scale
    c,s=np.cos(np.radians(yaw)),np.sin(np.radians(yaw))
    # Put the commissure on the same side of both charts, preserving
    # the depth order from the original camera.
    sign=1 if yaw>0 else -1
    if yaw<0:rgb=rgb[:,::-1]
    def px(p):
        x,y,z=((p-target)*scale).T
        return np.stack([sign*(x*c-z*s)/mm+w*.5,-y/mm+h*.5,x*s+z*c],axis=-1)
    x,y,_=px(origin+roll/anchor['unit'])
    left,top=round(x-20/mm),round(y-17/mm)
    right,bottom=round(x+9/mm),round(y+17/mm)
    left,top,right,bottom=max(0,left),max(0,top),min(w,right),min(h,bottom)
    if min(right-left,bottom-top)<13/mm:return
    depths=[]
    for name in parts:
        v,tr,deltas=meshes[name]
        p=v+sum(deltas[k]*u for k,u in weights.items() if k in deltas)
        q=px(p)-[left,top,0]
        if name=='Face':
            # Only the near lip defines the opening. The far cheek can
            # still close a line of sight through it at full profile.
            near=p[:,0]>origin[0] if yaw>0 else p[:,0]<origin[0]
            skin=raster(q,tr[near[tr].any(1)],right-left,bottom-top)[0]>=0
        hit,_,depth=raster(q,tr,right-left,bottom-top)
        if name=='Teeth':
            upper=np.linalg.norm(deltas['jawOpen'][tr[:,0]],axis=-1)<1.e-6
            enamel=(hit>=0)&upper[hit]
        depths.append(depth)
    aperture=(~skin)&np.maximum.accumulate(skin,0)&np.maximum.accumulate(skin[::-1],0)[::-1]
    material=np.argmax(depths,axis=0)
    visible=enamel&(material==parts.index('Teeth'))
    result=screen(rgb[top:bottom,left:right],aperture,visible,mm,np.max(depths,axis=0)>-9999.)
    if result:
        # Ignore crowns hidden by gums, the tongue or the face even
        # before the narrow inner-cheek surface is drawn.
        behind=np.maximum.reduce([d for k,d in zip(parts,depths) if k not in ('Mouth','Teeth')])
        tooth=enamel&aperture&(depths[parts.index('Teeth')]>behind)
        result['lining']=tooth_cover(tooth,visible,material==parts.index('Mouth'),mm)
    return result


def check(name,folder,characters):
    base=characters/name
    head=base/'lod0.glb'
    record=json.loads((folder/(name+'.json')).read_text())
    if record['subject']!=name or record['mesh']!=digest(head):raise ValueError('Mismatched angle sweep for '+name)
    if record.get('mode','Beauty')!='Beauty':raise ValueError('Use lit renders for exposure')
    profile=json.loads((base/'asset.json').read_text())
    fit=conform(name)
    meshes=dict(parse(head,parts))
    score={}
    for key in ('full','laugh','gentle','jaw','stretch'):
        pose=record['poses'].get(key)
        if not pose:continue
        for yaw in [sign*angle for angle in EXPOSURE_VIEWS for sign in (1,-1)]:
            view=EXPOSURE_VIEWS[abs(yaw)]
            f=next((x for x in pose['frames'] if x['yaw']==yaw),None)
            if not f:continue
            if Path(f['file']).name!=f['file']:raise ValueError('Unexpected frame name')
            path=folder/f['file']
            if digest(path)!=f['sha256']:raise ValueError('Changed mouth render')
            rgb=read(path)
            if tuple(rgb.shape[:2])!=(record['height'],record['width']):raise ValueError('Mismatched frame size')
            web=render(rgb,record,profile,meshes,pose['controls'],yaw)
            measured=yaw==CAMERAS.get(view) and key in fit.studies and pose['source']=='capture'
            ref=reference(fit,key,view) if measured else None
            score[exposure_tag(key,yaw)]=dict(web=web,ref=ref,frame=f['sha256'],pose=key,yaw=int(yaw))
    return dict(subject=name,mesh=record['mesh'],sequence=digest(folder/(name+'.json')),
                units='sRGB luma p10, median, p90',
                method='Distance inward from the visible corner of each opening, in model mm. Background through the open jaw is reported separately and excluded from brightness. Only measured views have targets.',
                intervalsMm=STRIPS,views=score)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--dir',type=Path,required=True)
    a.add_argument('--assets',type=Path,default=ROOT/'web/public/characters')
    a.add_argument('--out',type=Path)
    opt=a.parse_args()
    records={n:check(n,opt.dir,opt.assets) for n in roster(opt.names)}
    write(opt.out or opt.dir/'exposure.json',records)
    for n,item in records.items():
        for key,pair in item['views'].items():
            if pair['ref'] and pair['web']:
                print(n,key,[(k,*[round(d[k]['aperture'][1]) for d in (pair['ref'],pair['web'])])
                             for k in STRIPS if all('aperture' in d.get(k,{}) for d in (pair['ref'],pair['web']))])
