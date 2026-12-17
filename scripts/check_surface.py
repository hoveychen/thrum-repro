"""Check exported facial skin for self-intersection, including the eyelids.

The oral and ocular coverage tests cannot detect a buried fold. Use Blender
triangle BVHs on the welded skin, compare disjoint triangles and report each
location. A touch on an edge shared by two polygons is expected.
"""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from occlusion import ROOT,positions
from check_bite import contact_tree,controls


def facial_samples(dense):
    return json.loads(subprocess.check_output(['node','--input-type=module','-e',"""
    import {studyPoses} from './web/poses.js'
    import {resolveMouth} from './web/performance.js'
    const poses={}
    const steps=Number(process.argv[1])
    for(const key of ['neutral','full','laugh','anger','surprise','gentle','stretch','compress']){
      for(let i=key==='compress'?0:1;i<=steps;i++){
        const w={...studyPoses[key],eyeBlinkLeft:i/steps,eyeBlinkRight:i/steps}
        poses[key+'Blink'+i]=resolveMouth(w)
        if(key!=='neutral')for(const side of ['Left','Right']){
          poses[key+'Wink'+side+i]=resolveMouth({...studyPoses[key],['eyeBlink'+side]:i/steps})
        }
      }
    }
    for(const g of ['eyeLookUp','eyeLookOut','eyeLookDown','eyeLookIn','eyeSquint','eyeWide']){
      for(let i=0;i<=steps;i++){
        poses[g+'Blink'+i]=resolveMouth({[g+'Left']:1,[g+'Right']:1,eyeBlinkLeft:i/steps,eyeBlinkRight:i/steps})
      }
    }
    console.log(JSON.stringify(poses))
    """,'16' if dense else '3'],cwd=ROOT))

def speech_strip(v,t,morph,anchor,problems,steps=37):
    """Sweep both lip rolls through every pair with closed sides.

    The motion is sampled independently of fitting, on the exported mesh.
    Reweld UV splits first. An interval is linear between resolved samples.
    """
    from blend_tracks import blend_tracks
    from corner_check import CLOSED_SIDES
    from swept import contacts
    from lid_return import positions as frame_positions
    near=np.all(abs(v-anchor)<[34.,16.,24.],axis=1)
    faces=t[near[t].any(1)]
    ids,remap=np.unique(faces,return_inverse=True)
    faces=remap.reshape(-1,3)
    active={k:a[ids] for k,a in morph.items()}
    stepset=np.c_[np.arange(steps),np.arange(1,steps+1)]
    paths={}
    flagged=0
    for a,b,weights in blend_tracks(steps):
        if a not in CLOSED_SIDES and b not in CLOSED_SIDES:continue
        path='.'.join(sorted((a,b)))
        if path in paths or len(weights)!=steps+1:raise ValueError('Invalid lip trajectory '+path)
        paths[path]=len(stepset)
        motion=frame_positions(v[ids],active,weights)
        mask=contacts(motion,faces,stepset)
        for i in np.flatnonzero(mask.any(1)):
            flagged+=1
            loc=int(i)
            problems[f'{a}-{b}.{loc}']={'mouth':dict(count=int(mask[i].sum()),
                fromStudy=a,toStudy=b,interval=[loc/steps,(loc+1)/steps])}
    return dict(intervals=sum(paths.values()),paths=len(paths),steps=steps,byPath=paths,
                vertices=len(ids),triangles=len(faces),flagged=flagged)


def audit(name,lod=0,dense=False,focus=False,trace=False):
    mesh,_,_,cases=positions(name,dense,lod)
    if dense:cases.update(controls(True))
    cases.update(facial_samples(dense))
    root=ROOT/'web/public/characters'/name
    info=json.loads((root/'asset.json').read_text())
    study=root/'fitting/index.json'
    span=info.get('pupilSpanMm',62.5)
    meta=json.loads(study.read_text()) if study.exists() else {'ipd':span,'eyePosition':[0,0,0],
                                                              'anchor':[0,-span*1.1,12]}
    scale=meta['ipd']/info['ipd']
    p,t,m=mesh['Face']
    _,ids,rev=np.unique(p,axis=0,return_index=True,return_inverse=True)
    v=(p[ids]-info['eye'])*scale+meta['eyePosition']
    t=rev[t]
    if focus:
        x,y,z=abs(v[t].mean(axis=1)).T
        use=(y<23.)&(abs(x-meta['ipd']*.5)<23)&(z<32.)
        sel,back=np.unique(t[use],return_inverse=True)
        t=back.reshape(-1,3)
        v=v[sel]
        ids=ids[sel]
    morph={k:a[ids]*scale for k,a in m.items() if np.any(a[ids])}
    problems={}
    unique={}
    for key,w in cases.items():
        state=tuple(sorted((k,a) for k,a in w.items() if k in morph and a))
        if state in unique:
            if unique[state]:problems[key]=unique[state]
            continue
        pt=v+sum(morph[channel]*a for channel,a in state)
        bvh=contact_tree(pt,t)
        pairs=np.array([(i,j)for i,j in bvh.overlap(bvh) if i<j and not set(t[i])&set(t[j])],dtype=int)
        unique[state]=None
        if not len(pairs):continue
        pos=pt[t[pairs]].reshape(-1,6,3).mean(1)
        x,y,z=pos.T
        region=np.select([abs(x)>56.,(abs(x)>12)&(abs(y)<22)&(z>-35),
                          y<meta['anchor'][1]+meta['eyePosition'][1]+14,abs(x)<24.],
                         ['ear','lids','mouth','nose'],default='other')
        problems[key]=unique[state]={str(k):dict(count=int((region==k).sum()),
            centreMm=np.round(pos[region==k].mean(0),3).tolist()) for k in sorted(set(region))}
        if trace:print(name,lod,key,len(pairs),np.round(pos.mean(0),3),ids[t[pairs[0]]].ravel(),flush=True)
    speech={}
    if dense and not focus and '__U' in morph and 'anchor' in meta:
        speech=speech_strip(v,t,morph,np.array(meta['anchor'])+meta['eyePosition'],problems)
    print(name,lod,len(cases),'poses',len(unique),'distinct',len(problems),'flagged',
          'worst',max(problems,key=lambda k:sum(a['count'] for a in problems[k].values()),default=None),flush=True)
    with (root/f'lod{lod}.glb').open('rb') as h:
        digest=hashlib.file_digest(h,'sha256').hexdigest()
    return dict(level=lod,poses=len(cases),unique=len(unique),focus='eyes' if focus else 'skin',
                glb=digest,sweptSpeech=speech,flags=problems)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--lod',type=int,default=0,choices=(0,1,2))
    a.add_argument('--trace',action='store_true')
    a.add_argument('--eyes',action='store_true')
    a.add_argument('--all',action='store_true')
    a.add_argument('--out',type=Path,default=ROOT/'.cache/skin-surface.json')
    o=a.parse_args()
    record={s:audit(s,o.lod,o.all,o.eyes,o.trace) for s in o.names}
    o.out.parent.mkdir(exist_ok=True,parents=True)
    o.out.write_text(json.dumps(record,indent=2)+'\n')
    if any(v['flags'] for v in record.values()):raise SystemExit(1)

