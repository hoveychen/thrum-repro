"""Find dental surfaces that protrude through the exterior chin/cheek projection."""
from pathlib import Path
import numpy as np
import sys,subprocess,struct,json,argparse,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from raster import raster
import cv2

from exported import parse

def positions(name,allposes=False,lod=0):
    a=ROOT/'web/public/characters'/name
    info=json.loads((a/'asset.json').read_text())
    subj=info['subject']
    meshes=dict(parse(a/f'lod{lod}.glb',('Face','Teeth','Gingiva','Tongue','Mouth')))
    cases=json.loads(subprocess.check_output(['node','--input-type=module','-e',"""import {frame,peak,duration,resolveMouth} from './web/performance.js'
import {studyPoses,smilePose,mixPose} from './web/poses.js'
let a={'rest':{},'jaw':{jawOpen:1},'jaw.5':{jawOpen:.5},'forward':{jawForward:1},'left':{jawLeft:1},'right':{jawRight:1}}
const expressive="""+str(subj.get('performance','standard')!='quiet').lower()+"""
for(const k of Object.keys(peak))a[k]=frame(k,duration[k]*peak[k],1,expressive).weights
for(const [k,v] of Object.entries(studyPoses))a['fit.'+k]=resolveMouth(v)
for(const k of Object.keys(a))a[k]=resolveMouth(a[k])
if("""+str(allposes).lower()+"""){
  for(let i=0;i<70;i++)a['speech'+i]=frame('Speech',i/12,1,expressive).weights
  for(const k of Object.keys(duration)){
    const steps=k==='Reel'?57:14
    for(let i=0;i<steps;i++)a['clip.'+k+i]=frame(k,duration[k]*i/steps,1,expressive).weights
  }
  for(let i=1;i<25;i++){
    a['smile.'+i]=resolveMouth(smilePose(i/25,expressive))
    a['smileVowel.'+i]=resolveMouth(mixPose(studyPoses.full,studyPoses.A,i/25))
    a['laugh.'+i]=resolveMouth(mixPose(studyPoses.full,studyPoses.laugh,i/25))
    a['opening.'+i]=resolveMouth({jawOpen:i/25})
  }
}
console.log(JSON.stringify(a))"""],cwd=ROOT))
    if allposes and info.get('orbital'):
        from fitdata import sweeps
        for key,frames in sweeps().items():
            for i,weights in enumerate(frames[1:-1],1):
                cases[f'sweep.{key}.{i}']=weights
    anchor=np.array(info['eye'])+[0,-info['ipd']*1.1,.011]
    span=info.get('pupilSpanMm',62.5)
    calibration=a/'fitting/index.json'
    if calibration.is_file():
        record=json.loads(calibration.read_text())
        span=record['ipd']
        anchor=np.array(info['eye'])+np.array(record['anchor'])*info['ipd']/span
    if info.get('oralLight',{}).get('originMeters') is not None:
        anchor=np.array(info['oralLight']['originMeters'])
    return meshes,anchor,info['ipd']*1000./span,cases

def test(c,allposes=False,lod=0):
    meshes,anchor,scale,cases=positions(c,allposes,lod)
    from check_cheeks import measure
    cheeks=measure(meshes,anchor,scale,cases)
    print(c,'cheek band at +/-',cheeks['angleDeg'],'deg',cheeks['minimumMm'],'model mm',cheeks['failures'][:2],flush=True)
    from check_corners import measure as returns
    info=json.loads((ROOT/'web/public/characters'/c/'asset.json').read_text())
    corners=returns(meshes,anchor,scale,cases,info.get('oralLight'))
    if corners:print(c,'corner projections',corners['samples'],'flags',len(corners['failures']),flush=True)
    factor=5
    worst=0;worst_inner=0;inner_at=None
    for case,w in cases.items():
        stats={}
        for name,(v,tr,dsp) in meshes.items():
            pos=v+sum(dsp[k]*amount for k,amount in w.items() if k in dsp)
            xyz=(pos-anchor)*1000/scale
            xyz=xyz*[factor,-factor,1]+[225,140,0]
            hit,b,z=raster(xyz,tr,450,485)
            if name=='Face':skin=z;continue
            if name=='Teeth':teeth=z
            if name=='Tongue':
                # Flag visible tongue breaking through enamel. Samples with
                # no teeth exposed in this pixel are outside this check.
                inner=(z>teeth+.03)&(teeth>skin)&(teeth>-46)
                inner=cv2.morphologyEx(inner.astype('B'),cv2.MORPH_OPEN,np.ones((3,3),'B'))>0
                area=inner.sum()/factor**2
                if area>worst_inner:worst_inner=area;inner_at=case
            bad=(z>skin+.02)&(skin>-46)
            # Ignore the few grazing fragments on rear-facing mucosa.
            bad=cv2.morphologyEx(bad.astype('B'),cv2.MORPH_OPEN,np.ones((3,3),'B'))>0
            if bad.sum()>0:
                ys,xs=np.where(bad)
                stats[name]=dict(area=round(len(xs)/factor**2,1),peak=round(float((z[bad]-skin[bad]).max()),2),x=((np.array([xs.min(),xs.max()])-225)/factor).tolist(),y=((140-np.array([ys.min(),ys.max()]))/factor).tolist())
                worst=max(worst,len(xs)/factor**2)
        if stats and (not case.startswith('speech') or int(case[6:])%8==0):print(c,case,stats)
    print(c,len(cases),'poses checked','largest projected overlap in model mm²',worst,flush=True)
    print(c,'largest visible tongue over enamel',worst_inner,'at',inner_at,flush=True)
    with (ROOT/'web/public/characters'/c/f'lod{lod}.glb').open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(glb=digest,lod=lod,poseCount=len(cases),cheeks=cheeks,corners=corners,
                projectedOverlapMm2=float(worst),tongueOverEnamelMm2=float(worst_inner))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--all',action='store_true')
    a.add_argument('--lod',type=int,choices=[0,1,2],default=0)
    a.add_argument('--out',type=Path,default=ROOT/'.cache/occlusion.json')
    o=a.parse_args()
    o.out.parent.mkdir(exist_ok=True,parents=True)
    records={c:test(c,o.all,o.lod) for c in o.names}
    o.out.write_text(json.dumps(records,indent=2)+'\n')
    if o.all:
        from corner_check import support_problem
        failures={name:issue for name,row in records.items()
                  if row['corners'] and (issue:=support_problem(row['corners']))}
        for name,issue in failures.items():print(name,issue)
        if failures:raise SystemExit(1)
    if any(v['projectedOverlapMm2'] or v['tongueOverEnamelMm2'] or v['cheeks']['failures']
           or v['corners'].get('failures') for v in records.values()):raise SystemExit(1)
