"""Use Blender's triangle BVH to inspect jaw and lip collisions in exported clips."""
from occlusion import positions,ROOT
from collections import Counter,defaultdict
import sys,json,argparse,subprocess
import numpy as np
from pathlib import Path
import bpy
from mathutils.bvhtree import BVHTree

def contact_tree(v,t):
    return BVHTree.FromPolygons(v.tolist(),t.tolist(),all_triangles=True)

def controls(allposes):
    cases={}
    for i in range(1,11):cases['open'+str(i)]={'jawOpen':i/10}
    # Resolve the artist-facing control using exactly the shipping driver.
    tongue=json.loads(subprocess.check_output(['node','--input-type=module','-e',"""
    import {resolveMouth} from './web/performance.js'
    import {readdirSync} from 'node:fs'
    const result={}
    if(process.argv[1]==='all'){
      const keys=readdirSync('templates/targets/faceunits').filter(n=>n.endsWith('.target')).map(n=>n.slice(0,-7))
      for(const key of keys){
        result['manual.'+key]=resolveMouth({[key]:1})
        if(key.endsWith('Left') && keys.includes(key.slice(0,-4)+'Right'))
          result['manual.'+key.slice(0,-4)+'Both']=resolveMouth({[key]:1,[key.slice(0,-4)+'Right']:1})
      }
    }
    for(let i=1;i<=41;i++) {
      result['tongue'+i]=resolveMouth({tongueOut:i/41})
      if(process.argv[1]==='all')result['tongueAtFullJaw'+i]=resolveMouth({tongueOut:i/41,jawOpen:1})
    }
    console.log(JSON.stringify(result))
    """,'all' if allposes else 'short'],cwd=ROOT))
    cases.update(tongue)
    return cases

def proximal(mesh):
    """Check all crowns within each row on the exported rigid rest geometry.

    Components come from connected triangles. There are no assumptions about
    the exporter reordering vertices, a specific LOD, or a dental atlas.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    p,t,d=mesh
    ids,inv=np.unique(t,return_inverse=True)
    t=inv.reshape(-1,3)
    arcs=csr_matrix((np.ones(t.size),(t.ravel(),np.roll(t,-1,1).ravel())),shape=(len(ids),len(ids)))
    count,labels=connected_components(arcs,directed=False)
    if count!=28:raise ValueError(f'Expected 28 distinct dental crowns. Found {count}.')
    lower=np.linalg.norm(d['jawOpen'][ids],axis=1)>.0001
    split=lower[t[:,0]]
    if np.any(lower[t]!=split[:,None]):raise ValueError('Arch spans a mobile jaw joint')
    overlap={}
    for mask,key in [(split,'lower'),(~split,'upper')]:
        tri=t[mask]
        bvh=contact_tree(p[ids],tri)
        pairs=np.array(bvh.overlap(bvh),int).reshape(-1,2)
        a,b=labels[tri[pairs,0]].T
        other=np.unique(np.stack((a[a<b],b[a<b]),axis=1),axis=0)
        if len(other):overlap[key]=other.tolist()
    return dict(crowns=count,intersections=overlap)


def moving_parts(meshes,center,scale,frames):
    from lid_return import positions as motion
    parts=[]
    for part in ('Tongue','Face','Teeth','Gingiva'):
        v,t,deltas=meshes[part]
        p=(v-center)*1000/scale
        if part=='Face':
            t=t[(abs(p[t].mean(1)-[0.,-8.,-10.])<[42.,42.,34.]).all(1)]
        ids,sub=np.unique(t,return_inverse=True)
        shapes={k:a[ids]*(1000/scale) for k,a in deltas.items() if any(w.get(k) for w in frames)}
        parts.append((motion(p[ids],shapes,frames),sub.reshape(-1,3)))
    return parts

def tongue_sweep(meshes,center,scale,record,steps=53):
    """Independently sweep both jaw settings on the actual exported mesh."""
    from tongue_path import trajectory,sweep
    frames,intervals,values=trajectory(steps)
    parts=moving_parts(meshes,center,scale,frames)
    flagged=sweep(parts,intervals)()
    for i in np.flatnonzero(flagged):
        jaw,j=divmod(int(i),len(values)-1)
        record[f'tongueSweep.{jaw}.{j}']={'Tongue/path':dict(count=1,
            jawOpen=jaw,bounds=values[j:j+2])}
    return dict(intervals=len(intervals),paths=2,flagged=int(flagged.sum()))


def contact_sweep(meshes,center,scale,record,steps=37):
    """The lips can clear each other while a cheek passes through an upper molar."""
    from blend_tracks import contact_tracks
    from tongue_path import sweep
    intervals=np.c_[np.arange(steps),np.arange(1,steps+1)]
    paths=[]
    flagged=0
    for a,b,frames in contact_tracks(steps):
        key=a+'-'+b
        paths.append(key)
        parts=moving_parts(meshes,center,scale,frames)
        # sweep compares the first part against the remaining parts.
        tongue=sweep(parts,intervals)()
        skin=sweep(parts[1:],intervals)()
        flagged+=int((tongue|skin).sum())
        for label,hits in [('Tongue/path',tongue),('Face/arch',skin)]:
            for i in np.flatnonzero(hits):
                record.setdefault(f'blend.{key}.{i}',{})[label]=dict(count=1,interval=int(i))
    return dict(paths=paths,steps=steps,intervals=len(paths)*steps,flagged=flagged)


def lining_sweep(meshes,center,scale,cases,record,steps=113):
    """Reconstruct the exported fold, including texture splits and in-betweens.

    Check only triangles moved by the lining controls against *all* nearby
    surfaces. Geometry behind the fold keeps its original contact contract.
    The build uses 53 intervals and additional clearance. This pass uses
    a denser, differently sampled track and the actual exported positions.
    """
    from lining_clearance import Clearance,channel_paths,controls,intervals,welded
    data={name:((v-center)*1000./scale,t.astype(int),
                {k:d*(1000./scale) for k,d in shapes.items()})
          for name,(v,t,shapes) in meshes.items()}
    data['Mouth']=welded(data['Mouth'])
    from spread_contact import CHANNELS,moving,contacts_on_blade
    blade=None
    if 'Tongue' in data and any(k.startswith(('__lining','__blade')) and k not in CHANNELS
                                for k in data['Tongue'][2]):
        raise ValueError('Unknown tongue backing motion')
    if 'Tongue' in data and any(k in data['Tongue'][2] for k in CHANNELS):
        data['Tongue']=welded(data['Tongue'])
        _,t,lingual=data['Tongue']
        blade=moving(t,lingual)
        if not blade.any() or CHANNELS[0] not in lingual or '__lining_E' not in data['Mouth'][2]:
            raise ValueError('Unpaired spread vowel motion')
    shapes=data['Mouth'][2]
    primary={k.removeprefix('__lining_') for k in shapes if k.startswith('__lining_')}
    arcs={k.removeprefix('__liningArc_') for k in shapes if k.startswith('__liningArc_')}
    if arcs!=primary:raise ValueError('Incomplete inner cheek controls')
    supported={k for name in primary for k in controls(name)}
    if any(k.startswith('__lining') and k not in supported for k in shapes):
        raise ValueError('Unknown inner cheek motion')
    study={}
    for key in sorted(primary):
        used=[k for k in controls(key) if k in shapes]
        mask=np.logical_or.reduce([np.any(shapes[k]!=0.,1) for k in used])
        if not mask.any():raise ValueError('Empty inner cheek controls')
        x=data['Mouth'][0][mask,0]
        # Test the union. The tongue moves before and after the cheek
        # through some handoffs, including a rounded vowel.
        tracked=controls(key)
        if key=='E' and blade is not None:tracked=(*tracked,*CHANNELS)
        extra={'sample.'+tag:[w,w] for tag,w in cases.items() if any(w.get(k) for k in tracked)}
        frames,links,names=channel_paths(tracked,steps,extra)
        flagged=triangles=0
        tongue_flags=0
        # A speech clip adds thousands of segments. Bound peak storage
        # without dropping an endpoint or bridging unrelated clips.
        for start in range(0,len(links),281):
            batch,pairs=intervals(frames,links,slice(start,start+281))
            test=Clearance(data,batch,pairs,np.flatnonzero(mask))
            flags=test.test()
            triangles=len(test.faces)
            for i in np.flatnonzero(flags.any(1)):
                flagged+=1
                path,step=names[start+i]
                row=record.setdefault(f'lining.{key}.{path}.{step}',{})
                row['Mouth/fold']=dict(count=int(flags[i].sum()),interval=step)
            del test
            if key=='E' and blade is not None:
                # The tongue can touch the gums or its own surface far
                # from any vertex in the fitted cheek. Check it separately.
                for part,hit in contacts_on_blade(data,batch,pairs,blade).items():
                    for i in np.flatnonzero(hit.any(1)):
                        tongue_flags+=1
                        path,step=names[start+i]
                        row=record.setdefault(f'lining.E.{path}.{step}',{})
                        row['Tongue/'+part]=dict(count=int(hit[i].sum()),interval=step)
        by_path=Counter(n for n,_ in names if n not in extra)
        study[key]=dict(triangles=triangles,vertices=int(mask.sum()),channels=used,
                        sides=dict(left=int((x<0).sum()),right=int((x>=0).sum())),
                        intervals=len(links)-len(extra),samples=len(extra),
                        paths=sorted(by_path),byPath=dict(by_path),
                        flagged=flagged)
        if key=='E' and blade is not None:
            study[key]['blade']=dict(triangles=int(blade.sum()),flagged=tongue_flags,
                                     intervals=len(links)-len(extra),samples=len(extra))
            study[key]['flagged']+=tongue_flags
    return dict(steps=steps,controls=study,mode='fitted' if study else 'unchanged',
                flagged=sum(v['flagged'] for v in study.values()))


def check(who,allposes,lod=0):
    meshes,center,scale,cases=positions(who,allposes,lod)
    cases.update(controls(allposes))
    record={}
    teeth=proximal(meshes['Teeth'])
    if teeth['intersections']:print(who,lod,'within arch',teeth['intersections'])
    for case,weights in cases.items():
        trees={};faces={}
        def add(key,p,t):
            faces[key]=p[t].mean(axis=1)
            trees[key]=contact_tree(np.float32(p),t)
        for part,(v,t,entries) in meshes.items():
            pos=v+sum(entries[k]*val for k,val in weights.items() if k in entries)
            p=(pos-center)*1000/scale
            if part=='Face':
                keep=(abs(p[t].mean(1)-[0,-8,-20])<[41,43,48]).all(1)
                add(part,p,t[keep])
            elif part=='Teeth':
                bottom=np.linalg.norm(entries['jawOpen'][t[:,0]],axis=-1)>.0001
                add('bottom',p,t[bottom])
                add('top',p,t[~bottom])
            else:add(part,p,t)
        out={}
        for src,target in [('top','bottom'),('top','Face'),('bottom','Face'),('Tongue','top'),('Tongue','bottom'),('Tongue','Gingiva'),('Tongue','Face'),('Gingiva','Face')]:
            cross=trees[src].overlap(trees[target])
            if not cross:continue
            pts=faces[target][np.unique(np.array(cross)[:,1])]
            out[src+'/'+target]=dict(count=len(cross),bounds=np.round([pts.min(0),pts.max(0)],1).tolist())
        if out:record[case]=out
    sweep=tongue_sweep(meshes,center,scale,record) if allposes and 'Tongue' in meshes else {}
    lining=lining_sweep(meshes,center,scale,cases,record) if allposes and 'Mouth' in meshes else {}
    blends=contact_sweep(meshes,center,scale,record) if allposes and '__M' in meshes['Face'][2] else {}
    from check_labiodental import measure
    speech=measure(meshes,center,scale,cases,record) if allposes else {}
    if speech:
        print(who,'F lower lip to upper incisors',speech['study']['medianGapMm'],
              'model mm, swept intervals',speech['intervals'],'flagged',speech['flagged'])
    counts=defaultdict(list)
    for k,data in record.items():
        for label,item in data.items():counts[label].append((item['count'],k))
    print(who,len(cases),'poses')
    for test,frames in counts.items():
        peak,k=max(frames)
        print(test,len(frames),'peak',k,peak,record[k][test].get('bounds',record[k][test].get('interval')))
    import hashlib
    glb=ROOT/'web/public/characters'/who/('lod'+str(lod)+'.glb')
    with glb.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    result=dict(poseCount=len(cases),intersections=record,sweptTongue=sweep,labiodental=speech,proximal=teeth,glb=digest,lod=lod)
    if lining:result['sweptLining']=lining
    if blends:result['blends']=blends
    if allposes and not lod and (glb.parent/'fitting').exists():
        from fitdata import save_json,bind_contact
        save_json(glb.parent/'fitting/contact.json',result)
        bind_contact(glb.parent/'fitting')
    return result

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--all',action='store_true')
    a.add_argument('--lod',type=int,choices=[0,1,2],default=0)
    a.add_argument('--out',type=Path,default=ROOT/'.cache/bite-check.json')
    o=a.parse_args()
    o.out.parent.mkdir(parents=True,exist_ok=True)
    data={c:check(c,o.all,o.lod) for c in o.names}
    o.out.write_text(json.dumps(data,indent=2)+'\n')
    if o.all:
        from corner_check import valid_sweep
        failed=[name for name,row in data.items() if 'sweptLining' in row and not valid_sweep(row['sweptLining'])]
        for name in failed:print(name,'Incomplete or failed swept inner cheek contact test')
        if failed:raise SystemExit(1)
    if any(v['intersections'] or v['proximal']['intersections'] for v in data.values()):raise SystemExit(1)
