"""Measure the F pose independently on the exported face and dental triangles.

The driver supplies the actual moments of articulation. We sweep the skin
against both rows of teeth and gingiva, including the transitions into and
out of each F. Distances are model-scale estimates, not clinical measurements.
"""
from functools import lru_cache
import argparse,json,subprocess
import numpy as np
from occlusion import ROOT,positions
from raster import raster


@lru_cache(maxsize=3)
def passages(steps=20):
    js="""import {speechKeys, frame} from './web/performance.js'
    const keys=speechKeys(),steps=Number(process.argv[1]),out=[]
    for(let i=1;i<keys.length-1;i++){
      const {time,phone}=keys[i]
      if(phone!=='f')continue
      const start=keys[i-1].time,end=keys[i+1].time
      const motion=Array.from({length:2*steps+1},(_,j)=>{
        const t=j<=steps?time+(time-start)*(j-steps)/steps:time+(end-time)*(j-steps)/steps
        return frame('Speech',t).weights
      })
      out.push({start,time,end,motion})
    }
    console.log(JSON.stringify(out))"""
    return json.loads(subprocess.check_output(['node','--input-type=module','-e',js,str(steps)],cwd=ROOT))


def peak(meshes,origin,scale,weights):
    import bpy
    from mathutils.bvhtree import BVHTree
    points={}
    for key in ('Face','Teeth','Mouth','Tongue','Gingiva'):
        vertices,_,d=meshes[key]
        v=vertices+sum(d[k]*u for k,u in weights.items() if k in d)
        points[key]=(v-origin)*1000./scale
    face=points['Face']
    skin=meshes['Face'][1]
    teeth=points['Teeth']
    lower=np.linalg.norm(meshes['Teeth'][2]['jawOpen'],axis=1)>.0001
    front=teeth[(abs(teeth[:,0])<11.)&~lower]
    if not len(front):raise ValueError('Unable to locate the upper incisors')
    h=front[:,1].min()
    depths=[]
    for key,p in points.items():
        ind,_,z=raster((p-[0,h,0])*[10.,-10.,1.]+[126.,140.,0],meshes[key][1],252,245)
        depths.append(z)
        if key=='Teeth':bottom=lower[meshes[key][1][ind,0]]&(ind>=0)
    enamel=np.argmax(depths,axis=0)==1
    lo=(bottom&enamel).sum(0)/10
    hi=(~bottom&enamel).sum(0)/10
    region=slice(126-70,126+71)

    # Exclude upper lip and cheek triangles. Sample each crown's rounded
    # edge, including the slight differences in central incisor height.
    center=face[skin].mean(1)
    local=(abs(center[:,0])<17.)&(center[:,1]<h+2.35)&(center[:,1]>h-12.)&(center[:,2]>-23)
    if not local.any():raise ValueError('No skin near the lower lip')
    tree=BVHTree.FromPolygons(face.tolist(),skin[local].tolist(),all_triangles=True)
    distances=[]
    for x in np.linspace(-7,7,15):
        band=front[abs(front[:,0]-x)<1.2]
        if len(band):
            edge=band[band[:,1]<band[:,1].min()+.52]
            distances.append(min(tree.find_nearest(t)[-1] for t in edge))
    if len(distances)<10:raise ValueError('Insufficient samples along the incisal edges')
    vals=np.round([min(distances),np.median(distances),max(distances),
                   np.median(lo[region]),max(lo[region]),np.median(hi[region])],3).tolist()
    report=dict(zip(('minGapMm','medianGapMm','maxGapMm','lowerMm','peakLowerMm','upperMm'),vals))
    report['samples']=len(distances)
    # A roll may visibly occlude the teeth while still hovering in depth.
    # A small between-tooth sliver is possible even with the rim in place.
    report['inspect']=bool(vals[1]>1. or vals[3]>.5 or vals[5]<.6)
    return report


def transition(meshes,center,scale,frames):
    from tongue_path import sweep
    parts=[]
    for key in ('Face','Teeth','Gingiva'):
        v,t,deltas=meshes[key]
        p=(v-center)*1000/scale
        if key=='Face':
            near=(abs(p-[0.,-6.,-9.])<[36.,32.,32.]).all(1)
            t=t[near[t].any(1)]
        ids,sub=np.unique(t,return_inverse=True)
        s={k:a[ids]*(1000/scale) for k,a in deltas.items() if any(w.get(k) for w in frames)}
        motion=np.array([p[ids]+sum(a*w[k] for k,a in s.items() if w.get(k)) for w in frames])
        parts.append((motion,sub.reshape(-1,3)))
    intervals=np.c_[np.arange(len(frames)-1),np.arange(1,len(frames))]
    return sweep(parts,intervals)()


def measure(meshes,center,scale,cases,record):
    if '__F' not in meshes['Face'][2]:return {}
    study=peak(meshes,center,scale,cases['fit.F'])
    result=dict(study=study,clip=[],intervals=0,flagged=0,inspect=study['inspect'])
    for item in passages():
        frames=item['motion']
        moment=peak(meshes,center,scale,frames[len(frames)//2])
        hits=transition(meshes,center,scale,frames)
        result['clip'].append(dict(seconds=item['time'],**moment))
        result['intervals']+=len(hits)
        result['flagged']+=int(hits.sum())
        result['inspect']|=moment['inspect']
        for j in np.flatnonzero(hits):
            record[f"speechF.{item['time']}.{j}"]={'Face/arch':dict(count=1,interval=int(j))}
    return result


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--lod',type=int,choices=[0,1,2],default=0)
    o=a.parse_args()
    for name in o.names:
        report=measure(*positions(name,False,o.lod),{})
        print(name,o.lod,json.dumps(report),flush=True)

