"""Audit expression-driven scalp binding and sample contact on the animated head."""
import argparse,sys,struct,json
from pathlib import Path
import numpy as np
from hair_intersections import ROOT,roster,Surface,Ears,parse,joint_origins,read,write,ribbon,attribute
from hair_skin import follow,unpack
from hair_fibres import fibres,copies
from hair_gpu import ViewerStrands
from capture_set import digest


def clips(path):
    raw=Path(path).read_bytes()
    size=struct.unpack_from('<I',raw,12)[0]
    doc=json.loads(raw[20:20+size])
    def values(index):
        a=doc['accessors'][index]
        view=doc['bufferViews'][a['bufferView']]
        if a['componentType']!=5126 or a['type']!='SCALAR' or 'byteStride' in view:
            raise ValueError('Unexpected facial animation format')
        start=28+size+view.get('byteOffset',0)+a.get('byteOffset',0)
        return np.frombuffer(raw,'<f4',a['count'],start)
    for clip in doc['animations']:
        for channel in clip['channels']:
            target=channel['target']
            if target['path']=='weights' and doc['nodes'][target['node']]['name']=='Face':
                sampler=clip['samplers'][channel['sampler']]
                if sampler.get('interpolation','LINEAR')!='LINEAR':raise ValueError('Unsupported animation interpolation')
                t=values(sampler['input'])
                yield clip['name'],t,values(sampler['output']).reshape(len(t),-1)
                break
        else:raise ValueError('No face animation on '+clip['name'])


def cases(body,shapes,tri,pins,count,isolated):
    # Score each stored key by RMS and peak displacement at the actual pins.
    # Matrix products avoid reconstructing thousands of complete head meshes.
    modes=np.stack([follow(tri,d,pins) for d in shapes.values()])
    basis=modes.reshape(len(modes),-1).astype('f')
    for key,time,weights in clips(body):
        if weights.shape[1]!=len(basis):raise ValueError('Wrong number of animated shapes')
        samples=(weights@basis).reshape(len(time),-1,3)
        motion=np.linalg.norm(samples,axis=-1).max(1)
        # One peak per time slice includes brief action as well as a hold.
        for region in np.array_split(np.arange(len(time)),min(count,len(time))):
            i=int(region[np.argmax(motion[region])])
            yield key+'@'+str(i),weights[i],float(motion[i]),len(region)
    if isolated:
        for i,k in enumerate(shapes):
            if k.startswith('__') or np.max(abs(modes[i]))<1.e-6:continue
            yield k,np.eye(len(modes))[i],float(np.linalg.norm(modes[i],axis=-1).max()),0


def inspect(name,o,level,playback=None):
    base=o.work/'web/public/characters'/name
    public=base/o.layer
    body=base/f'lod{level}.glb'
    file=public/f'lod{level}.glb'
    meta=read(o.work/'exports'/name/o.layer/'hair.json')
    eye,head=map(np.asarray,(meta['eyeMeters'],meta['headMeters']))
    style=meta['recipe']['style']
    n=meta['runtime']['levels'][level]['cards']
    v,tri,targets=dict(parse(body,['Face']))['Face']
    v=(v-joint_origins(body,('Head',))['Head']+head-eye)*1000
    ears=Ears(body,v,tri)
    shapes={key:d*1000 for key,d in targets.items()}
    pos,_,wind=dict(parse(file,['Locks']))['Locks']
    p=(pos.reshape(n,-1,2,3)+head-eye)*1000
    links=unpack(file,'Locks').reshape(n,-1,2,4)
    if not np.array_equal(links[:,:,0],links[:,:,1]):raise ValueError('Mismatched paired cards')
    links=links[:,:,0]
    roots=links[:,0]
    if np.any(ears.pinna[roots[:,0]]):raise ValueError('Card pinned to ear')
    pin_error=np.linalg.norm(p[:,0,0]-follow(tri,v,roots),axis=-1)
    if pin_error.max()>.001:raise ValueError('Invalid neutral attachment')
    fields=np.stack([d.reshape(p.shape)*1000 for d in wind.values()])
    def field(key,d):
        return attribute(file,'Locks',key,d)[::2].reshape(*p.shape[:2],d)
    fine=not level and o.fibres
    actual=None
    if fine and meta['runtime'].get('strands'):
        actual=ViewerStrands(public,meta['runtime'],eye,head,v,tri,ears)
    elif fine:
        strands=list(fibres(p,field('_FLOW',3),field('TEXCOORD_0',2),field('_GROOM',3),style,np.arange(n)))
    if playback is None:
        samples=cases(body,shapes,tri,roots,o.peaks,o.isolated)
    else:
        # Match by name. A viewer or importer can reorder morph targets.
        index=[playback['channels'][key] for key in shapes]
        samples=(('Reel@'+str(i),np.asarray(row['face'])[index],None,1)
                 for i,row in enumerate(playback['frames']))
    poses=[]
    for i,(tag,weights,before,keys) in enumerate(samples):
        offset=sum(w*d for w,d in zip(weights,shapes.values()) if w)
        if np.isscalar(offset):offset=np.zeros_like(v)
        active=v+offset
        surf=Surface(active,tri)
        delta=follow(tri,offset,links)
        if before is None:
            before=float(np.linalg.norm(delta[:,0],axis=1).max())
            if i%120==0:print(name,level,tag,flush=True)
        if o.rigid:delta.fill(0.)
        error=np.linalg.norm(p[:,0,0]+delta[:,0]-follow(tri,active,roots),axis=-1)
        if actual:
            expected=actual.anchors(active)
            posed=np.zeros_like(offset) if o.rigid else offset
            strand_error=0.
        runs={}
        for drive in o.loads:
            # Combine the actual travelling gust bases with signed sway. A
            # constant drive is more severe near some ear folds than a gust.
            if drive=='playback' and playback is not None:
                amount=playback['frames'][i]['air']
            elif drive=='gust':
                phase=i*2.39
                amount=[.56,.44*np.sin(phase),.44*np.cos(phase)]
            else:amount=[float(drive),0.,0.]
            motion=np.einsum('i,ijklm->jklm',amount,fields) if any(amount) else 0.
            q=p+motion+delta[:,:,None]
            stats=ribbon(surf,ears.pinna,q)
            result=dict(centers=stats['center']['cards'],edges=stats['ribbon']['cards'],
                        interiors=stats['faceContacts'],earEdges=stats['ribbon']['earCards'])
            if actual:
                contact,drift=actual.trace(surf,posed,amount,expected)
                strand_error=max(strand_error,drift)
                result.update(contact)
            elif fine:
                d=q[:,:,0]-p[:,:,0]
                result['fibres']=sum(int((surf.trace(line+d)>=0).any(1).sum()) for line in strands)
            runs[drive]=result
            if any(result.values()):print(name,level,tag,drive,result,flush=True)
        poses.append(dict(clip=tag,keys=keys,rigidDriftMm=round(before,6),driftMm=round(float(error.max()),6),contacts=runs))
        if actual:
            poses[-1]['strandDriftMm']=round(strand_error,6)
            poses[-1]['driftMm']=max(poses[-1]['driftMm'],poses[-1]['strandDriftMm'])
        if playback is not None:poses[-1]['air']=playback['frames'][i]['air']
    max_drift=max(x['driftMm'] for x in poses)
    hits=sum(any(any(v.values()) for v in x['contacts'].values()) for x in poses)
    count=len(actual.p) if actual else n*copies(style) if fine else 0
    result=dict(subject=name,style=style,lod=level,cards=n,fibres=count,
                maxRigidDriftMm=max(x['rigidDriftMm'] for x in poses),maxDriftMm=max_drift,
                posesWithHits=hits,keyframesScored=sum(x['keys'] for x in poses),samples=len(poses))
    if actual:result.update(actual.meta)
    print(result,flush=True)
    return dict(**result,poses=poses,headSHA256=digest(body),hairSHA256=digest(file))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--work',type=Path,default=ROOT)
    a.add_argument('--layer',default='hair')
    a.add_argument('--levels',type=int,nargs='+',choices=[0,1,2],default=[0,1,2])
    a.add_argument('--peaks',type=int,default=1,help='Time slices per action, testing the worst root motion within each')
    a.add_argument('--isolated',action='store_true',help='Also pose each public channel affecting the roots at full strength')
    a.add_argument('--fibres',action='store_true')
    a.add_argument('--rigid',action='store_true',help='For comparison disable expression following')
    a.add_argument('--strict',action='store_true')
    a.add_argument('--loads',nargs='+',default=['0','gust'])
    a.add_argument('--out',type=Path,default=ROOT/'proof/58-hair/ear-fit/animation.json')
    o=a.parse_args()
    if o.peaks<1:raise ValueError('Need at least one key per clip')
    levels=[inspect(name,o,i) for name in roster(o.names) for i in o.levels]
    o.out.parent.mkdir(parents=True,exist_ok=True)
    write(o.out,dict(method='Head-local face morphs. Score all keys for rigid-root drift. Inspect collisions at selected peaks only. Excludes the initial 0.01 mm of intentional skin contact.',rigid=o.rigid,levels=levels))
    if o.strict and any(x['posesWithHits'] or x['maxDriftMm']>.001 for x in levels):
        raise SystemExit('Animated groom lost skin contact or crossed the head')
