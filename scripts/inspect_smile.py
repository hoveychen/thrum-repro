"""Separate changes in the fitted mouth from changes in playback.

Render a frontal, orthographic material ID buffer in the pupil frame.
Compare the same registered controls and the public clip separately. A
wet-margin width includes the corner return. The projected opening and
the area of enamel or gum in front of it are separate measurements.
"""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from inspect_speech import ROOT,PARTS
from capture_set import digest
from exported import parse
from raster import raster
from workflow import write


def controls(root,expressive,hz):
    js="""import {frame,resolveMouth,duration,peak} from './web/performance.js'
    import {studyPoses as p} from './web/poses.js'
    const [active,hz]=process.argv.slice(1)
    const keys=['neutral','closedSmile','gentle','full','laugh','stretch','A','E']
    const probes=Object.fromEntries(keys.map(k=>[k,resolveMouth(p[k])]))
    const at=t=>frame('Smile',duration.Smile*t,1,active==='1').weights
    probes.playback=at(peak.Smile)
    const n=Math.ceil(duration.Smile*Number(hz))
    const times=n?Array.from({length:n+1},(_,i)=>i/n):[]
    console.log(JSON.stringify({probes,times,sweep:times.map(at),seconds:duration.Smile,phase:peak.Smile}))"""
    return json.loads(subprocess.check_output(
        ['node','--input-type=module','-e',js,'1' if expressive else '0',str(hz)],cwd=root))


def opening(fields,rate):
    """Use one connected oral opening, ignoring isolated subpixel seams."""
    z=np.maximum.reduce(list(fields.values()))
    inside=(z>fields['Face'])&(z>-9999.)
    n,labels,stats,_=cv2.connectedComponentsWithStats(inside.astype('B'))
    # A border fragment can be part of a nearby surface in a crop. Only
    # measure regions crossing the centre of the paired incisor window.
    centre=z.shape[1]//2
    mid=slice(centre-3*rate,centre+3*rate)
    candidates=np.unique(labels[:,mid])
    keep=[j for j in candidates if j!=0 and stats[j,cv2.CC_STAT_AREA]>=rate**2]
    mask=np.isin(labels,keep)
    def area(x):return round(float(x.sum()/rate**2),4)
    def height(x):return round(float(x[:,mid].sum(0).mean()/rate),4)
    # A slit narrower than 0.2 mm may extend through a closed seam.
    columns=np.flatnonzero(mask.sum(0)>=max(1,.2*rate))
    spans=(columns[-1]-columns[0]+1)/rate if len(columns) else 0.
    result=dict(visibleWidthMm=round(float(spans),4),centreMm=height(mask),
                visibleMm2=area(mask),unfilteredMm2=area(inside))
    for k in ('Teeth','Gingiva','Tongue','Mouth'):
        visible=mask&(fields[k]==z)
        result[k]=dict(areaMm2=area(visible),centreMm=height(visible))
    return result


def trace(profile,w):
    knots=np.array(profile['rest']).reshape(-1,3)
    for k,v in profile['deltas'].items():
        if w.get(k):knots+=np.asarray(v).reshape(-1,3)*w[k]
    upper,lower=np.split(knots,[profile['split']])
    def middle(x):return x[len(x)//2,1]
    ends=upper[[0,-1]]
    return dict(cornersMm=ends.round(5).tolist(),widthMm=round(float(np.ptp(ends[:,0])),4),
                splitMm=round(float(np.linalg.norm(ends-lower[[0,-1]],axis=1).max()),5),
                upperArcMm=round(float(ends[:,1].mean()-middle(upper)),4),
                wetGapMm=round(float(middle(upper)-middle(lower)),4))


def audit(folder,lod=0,rate=10,hz=0,root=ROOT):
    data=json.loads((folder/'asset.json').read_text())
    model=folder/f'lod{lod}.glb'
    profile=data['oralLight']
    origin=np.asarray(profile['originMeters'])
    unit=data['pupilSpanMm']/data['ipd']
    motion=data.get('motionPrior',{})
    meshes=dict(parse(model,PARTS))
    if set(meshes)!=set(PARTS):raise ValueError('Missing oral mesh in '+str(model))
    case=controls(root,data['subject'].get('performance')!='quiet',hz)
    def inspect(w):
        fields={}
        for name,(v,t,ds) in meshes.items():
            pos=v-origin
            for k,value in w.items():
                if value and k in ds:pos+=value*ds[k]
            points=pos*unit*[rate,-rate,1.]+[45*rate,21*rate,0.]
            fields[name]=raster(points,t,90*rate,52*rate)[2]
        return {**trace(profile,w),**opening(fields,rate)}
    probes={}
    for key,w in case['probes'].items():
        source='playback' if key=='playback' else 'prior' if key in motion.get('inferred',[]) else 'study'
        probes[key]=dict(source=source,weights=w,**inspect(w))
    sweep=[dict(phase=round(t,6),**inspect(w)) for w,t in zip(case['sweep'],case['times'])]
    return dict(mesh=digest(model),metadata=digest(folder/'asset.json'),level=lod,
                pxPerMm=rate,pupilSpanMm=data['pupilSpanMm'],playbackPhase=case['phase'],
                seconds=case['seconds'],hz=hz,samples=len(sweep),probes=probes,sweep=sweep,
                scripts={k:digest(root/'web'/k) for k in ('performance.js','poses.js')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--assets',type=Path,default=ROOT/'web/public/characters')
    p.add_argument('--viewer-root',type=Path,default=ROOT,
                   help='Project root of the local playback code to evaluate')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--lod',type=int,choices=(0,1,2),default=0)
    p.add_argument('--hz',type=int,default=0,help='Additional playback samples per second, 0 for key frames')
    p.add_argument('--rate',type=int,default=10)
    args=p.parse_args()
    if args.rate<1 or args.hz<0:p.error('Invalid sampling rate')
    reports={}
    for name in args.names:
        report=audit(args.assets/name,args.lod,args.rate,args.hz,args.viewer_root)
        reports[name]=report
        for key,row in report['probes'].items():
            print(name,key,row['source'],'width %.2f opening %.2f enamel %.2f gum %.2f'%(
                row['widthMm'],row['centreMm'],row['Teeth']['areaMm2'],row['Gingiva']['areaMm2']))
    write(args.out,reports)
