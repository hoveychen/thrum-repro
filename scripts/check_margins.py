"""Check the lip skin against itself on the exported glTF.

Count distinct intersecting triangle pairs without a common vertex. At a
closed pose also measure light leaking through the projected oral slit. This
is a stricter, separate test from the dental, lining and lingual contacts.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from occlusion import ROOT,positions
from check_bite import contact_tree,controls
from raster import raster
from blend_tracks import SEALED,blend_tracks


def opening(pt,tri):
    s=12.
    hit=raster(pt*[s,-s,1]+[492.,158.,0],tri,984,314)[0]
    hole=hit[50:-50,165:-165]<0
    return dict(areaMm2=round(float(hole.sum()/s**2),3),
                maxHeightMm=round(float(hole.sum(0).max()/s),3))

def blend_sweep(v,tri,morph,problems,steps=37):
    """Bound memory by sweeping small batches, never joining unrelated paths."""
    from swept import contacts
    from lid_return import positions as frames
    tracks=[(a,b,track,amount) for amount in (1,.8,.5)
            for a,b,track in blend_tracks(steps,amount)]
    closed={}
    flagged=0
    for start in range(0,len(tracks),10):
        batch=tracks[start:start+10]
        weights=[w for a,b,track,amount in batch for w in track]
        index=np.arange(len(weights)).reshape(len(batch),steps+1)
        segments=np.stack((index[:,:-1].ravel(),index[:,1:].ravel()),axis=1)
        motion=frames(v,morph,weights)
        mask=contacts(motion,tri,segments).any(1).reshape(len(batch),steps)
        for i,(a,b,_,amount) in enumerate(batch):
            key=a+'-'+b+(f'@{amount}' if amount!=1 else '')
            if mask[i].any():
                at=np.flatnonzero(mask[i]).tolist()
                problems['blend.'+key]=dict(intervalStarts=at,steps=steps)
                flagged+=len(at)
            if a in SEALED and b in SEALED:
                # Record the peak projected gap too. Simply separating the
                # lips can remove intersections while losing the seal.
                samples=[opening(motion[j],tri) for j in index[i]]
                peak=max(range(len(samples)),key=lambda j:samples[j]['areaMm2'])
                closed[key]=dict(step=peak,**samples[peak])
    return dict(paths=len(tracks),steps=steps,intervals=len(tracks)*steps,
                flagged=flagged,closed=closed)

def audit(name,lod=0,allposes=False,trace=False):
    meshes,_,scale,cases=positions(name,allposes,lod)
    if allposes:cases.update(controls(True))
    src=ROOT/'web/public/characters'/name
    info=json.loads((src/'asset.json').read_text())
    file=src/'fitting/index.json'
    span=info.get('pupilSpanMm',62.5)
    manifest=json.loads(file.read_text()) if file.exists() else {'ipd':span,'anchor':[0,-span*(1.16 if info['subject']['age']>.5 else 1.07),22]}
    center=np.array(info['eye'])+np.array(manifest['anchor'])*info['ipd']/manifest['ipd']
    p,tri,morph=meshes['Face']
    div=manifest['ipd']/info['ipd']
    v=(p-center)*div
    support=np.all(abs(v[tri].mean(1)-[0,-6,-10])<[40,21,30],1)
    tri=tri[support]
    # The glTF writer duplicates vertices on UV seams.
    _,sel,rev=np.unique(v,axis=0,return_index=True,return_inverse=True)
    ids,ind=np.unique(rev[tri],return_inverse=True)
    ids=sel[ids];tri=ind.reshape(-1,3)
    v=v[ids]
    morph={k:delta[ids]*div for k,delta in morph.items() if np.any(delta[ids])}
    result={};leaks={};peaks={}
    for k,w in cases.items():
        pt=v+sum(morph[channel]*a for channel,a in w.items() if channel in morph)
        bvh=contact_tree(pt,tri)
        pairs=np.array([(i,j) for i,j in bvh.overlap(bvh) if i<j and not set(tri[i])&set(tri[j])],dtype=int)
        n=len(pairs)
        if n:
            hit=pt[tri[pairs]].reshape(-1,6,3)
            loc=hit.mean(1)
            lo,hi=loc.min(0),loc.max(0)
            result[k]=dict(pairs=n,extentMm=np.round([lo,hi],2).tolist())
            if trace or k.startswith('fit.'):print(name,lod,k,'pairs',n,result[k]['extentMm'])
            if trace: print('ids',ids[np.unique(tri[pairs])][:70])
        if k.startswith('fit.') and k[4:] in ('neutral','blink',*SEALED):
            leaks[k]=opening(pt,tri)
            if trace:print(k,'visible opening',leaks[k])
        if n:
            section=k.split('.')[0]
            if section not in peaks or peaks[section][1]<n:peaks[section]=[k,n]
    blends=blend_sweep(v,tri,morph,result) if allposes and '__M' in morph else None
    print(name,lod,'cases',len(cases),'blend intervals',blends and blends['intervals'],
          'crossings',len(result),'peaks',peaks,'max slit area',max(a['areaMm2'] for a in leaks.values()),flush=True)
    with (src/f'lod{lod}.glb').open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(glb=sha,lod=lod,poseCount=len(cases),intersections=result,closed=leaks,blends=blends)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--lod',type=int,choices=[0,1,2],default=0)
    a.add_argument('--all',action='store_true')
    a.add_argument('--trace',action='store_true')
    a.add_argument('--out',type=Path,default=ROOT/'.cache/margins.json')
    o=a.parse_args()
    o.out.parent.mkdir(exist_ok=True,parents=True)
    data={name:audit(name,o.lod,o.all,o.trace) for name in o.names}
    o.out.write_text(json.dumps(data,indent=2)+'\n')
    if any(v['intersections'] for v in data.values()):raise SystemExit(1)
