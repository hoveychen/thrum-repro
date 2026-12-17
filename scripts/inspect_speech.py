"""Audit what actually occludes the teeth during speech in an exported head.

All distances in this diagnostic are in the puppet's pupil frame. Some
occlusion is anatomical. Do not equate an uncovered tooth with a good fit.
Compare the same views, lip support checks and rendered motion as a group.
"""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from check_corners import trace
from capture_set import digest
from exported import parse
from raster import raster
from workflow import write

ROOT=Path(__file__).resolve().parents[1]
PARTS=('Face','Teeth','Gingiva','Tongue','Mouth')


def speech(expressive,rate):
    js="""import {frame,duration,resolveMouth} from './web/performance.js'
    import {studyPoses} from './web/poses.js'
    const rate=Number(process.argv[1]),expressive=process.argv[2]==='yes'
    const n=Math.round(duration.Speech*rate)
    const at=t=>frame('Speech',duration.Speech*t,1,expressive).weights
    const probes={A:resolveMouth(studyPoses.A),E:resolveMouth(studyPoses.E),
      spread:at(.13793),open:at(.07586),handoff:at(.42931)}
    const sweep=Array.from({length:n+1},(_,i)=>at(i/n))
    console.log(JSON.stringify({probes,sweep,seconds:duration.Speech}))"""
    return json.loads(subprocess.check_output(
        ['node','--input-type=module','-e',js,str(rate),'yes' if expressive else 'no'],cwd=ROOT))


def occluders(fields,rate):
    """Compare the first hit to the nearest surface behind it.

    A wedge of lining can look like the tongue. Recompute the z winner
    with just the lining removed. The lips and gums are still present.
    """
    wall=fields['Mouth']
    other=np.maximum.reduce([field for name,field in fields.items() if name!='Mouth'])
    front=(wall>other+.016)&(other>-9999.)
    def area(mask):return round(float(np.count_nonzero(mask)/rate**2),4)
    tooth=(fields['Teeth']==other)&(other>-9999.)
    tongue=(fields['Tongue']==other)&(other>-9999.)
    teeth=front&tooth
    blade=front&tongue
    width=(teeth|blade).sum(1).max()/rate
    return dict(wallOverTeethMm2=area(teeth),wallOverTongueMm2=area(blade),
                maxWidthMm=round(float(width),4),visibleEnamelMm2=area(tooth&~front),
                visibleTongueMm2=area(tongue&~front))


def window(poses,corner,side,yaw,pitch,rate):
    """Orthographic window immediately medial to each deformed commissure."""
    a,p=np.radians([yaw,pitch])
    normal=np.array([side*np.sin(a)*np.cos(p),np.sin(p),np.cos(a)*np.cos(p)])
    right=np.array([side*np.cos(a),0.,-np.sin(a)])
    basis=np.array([right,-side*np.cross(normal,right),normal])
    fields={}
    for name,(v,t) in poses.items():
        local=(v-corner)@basis.T+[18.,12.,0.]
        points=local*[rate,rate,1.]
        fields[name]=raster(points,t,24*rate,28*rate)[2]
    return occluders(fields,rate)


def audit(here,lod,rate=8,hz=30,angles=(0,20)):
    meta=json.loads((here/'asset.json').read_text())
    model=here/f'lod{lod}.glb'
    profile=meta['oralLight']
    origin=np.asarray(profile['originMeters'])
    unit=meta['pupilSpanMm']/meta['ipd']
    meshes=dict(parse(model,PARTS))
    if set(meshes)!=set(PARTS):raise ValueError('Incomplete oral rig')
    timings=speech(meta['subject'].get('performance')!='quiet',hz)
    def pose(w):
        return {name:((v-origin+sum(d[k]*a for k,a in w.items() if k in d and a))*unit,t)
                for name,(v,t,d) in meshes.items()}
    def sample(w):
        poses=pose(w)
        corners,seam=trace(profile,w)
        if seam>.005:raise ValueError('Detached lip corner')
        rows={}
        for sign,center in zip((-1,1),corners):
            for angle in angles:
                rows[f'{sign}/{angle}']=window(poses,center,sign,angle,-3.,rate)
        return poses,rows
    probes={k:sample(w)[1] for k,w in timings['probes'].items()}
    motion=[]
    previous=None
    for i,w in enumerate(timings['sweep']):
        positions,rows=sample(w)
        step={}
        if previous is not None:
            for part in ('Mouth','Tongue','Teeth'):
                delta=positions[part][0]-previous[part][0]
                step[part]=round(float(np.linalg.norm(delta,axis=1).max()),5)
        motion.append(dict(frame=i,views=rows,largestStepMm=step))
        previous=positions
    def worst(key,fn):
        value,index=max((fn(x),x['frame']) for x in motion)
        return {key:dict(frame=index,value=value)}
    maximum={}
    for part in ('Mouth','Tongue','Teeth'):
        maximum.update(worst(part+'StepMm',lambda r:r['largestStepMm'].get(part,0.)))
    for k in ('wallOverTeethMm2','wallOverTongueMm2','maxWidthMm'):
        maximum.update(worst(k,lambda r:max(view[k] for view in r['views'].values())))
    return dict(subject=here.name,glb=digest(model),lod=lod,rate=rate,seconds=timings['seconds'],
                requestedHz=hz,angles=list(angles),pitch=-3.,probes=probes,maxima=maximum,motion=motion)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--assets',type=Path,default=ROOT/'web/public/characters')
    parser.add_argument('--lod',type=int,choices=(0,1,2),default=0)
    parser.add_argument('--hz',type=int,choices=(15,30,60),default=30)
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    for name in opt.names:
        report=audit(opt.assets/name,opt.lod,hz=opt.hz)
        write(opt.out/f'{name}-lod{opt.lod}.json',report)
        print(name,opt.lod,len(report['motion']),report['maxima'],flush=True)


if __name__=='__main__':main()
