"""Audit exported strands and ribbon edges against actual LOD triangles in bind pose."""
import argparse, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import roster,digest
from exported import joint_origins,parse
from hair_anatomy import Ears,attribute
from hair_segments import Surface,subdivide as split
from hair_fibres import fibres,copies,interior
from hair_contact import MAX_DRIVE,WIND_MM
from hair_gpu import ViewerStrands
from workflow import read,write


def count(name,hit,ear):
    active=hit>=0
    pinna=ear[hit]&active
    return {name:int(active.any(1).sum()),'ear'+name.capitalize():int(pinna.any(1).sum()),
            'crossings':int(active.sum()),'earCrossings':int(pinna.sum())}


def ribbon(surf,ear,p):
    # Both sides, the triangulation diagonal and each crossbar. Also test
    # the spine to distinguish a ribbon width issue from a bad guide.
    center=surf.trace(p.mean(2))
    hits=np.concatenate([surf.trace(p[:,:,i]) for i in [0,1]]+
                        [surf.test(p[:,1:,0],p[:,1:,1])[0],
                         surf.trace_diagonal(p[:,:,0],p[:,:,1])],axis=1)
    return dict(center=count('cards',center,ear),ribbon=count('cards',hits,ear),
                faceContacts=int(interior(surf,p).sum()))


def instanced(surf,ear,p,bend,file,style,loads):
    def field(key,n):
        return attribute(file,'Locks',key,n)[::2].reshape(*p.shape[:2],n)
    opts=field('_GROOM',3)
    result=dict(paths=len(p)*copies(style),drive={str(k):{} for k in loads})
    for q in fibres(p,field('_FLOW',3),field('TEXCOORD_0',2),opts,style,np.arange(len(p))):
        for k in loads:
            data=result['drive'][str(k)]
            part=count('fibres',surf.trace(q+k*bend[:,:,0]),ear)
            for key,v in part.items():data[key]=data.get(key,0)+v
    print('Realtime fibres',result['paths'],max(v['fibres'] for v in result['drive'].values()),'worst case')
    return result


def blender(folder,eye,surf,ear,sub,loads,cubic=False):
    from hair_blender import bpy
    bpy.ops.wm.open_mainfile(filepath=str(folder/'hair.blend'),load_ui=False,use_scripts=False)
    data=bpy.data.objects['Render Strands'].data
    n=len(data.curves)
    count_points=data.curves[0].points_length
    points=np.empty((n,count_points,3),'f')
    data.position_data.foreach_get('vector',points.ravel())
    mobility=np.empty(n,'f')
    limits=np.empty((n,count_points),'f')
    data.attributes['mobility'].data.foreach_get('value',mobility)
    data.attributes['wind_limit'].data.foreach_get('value',limits.ravel())
    out=dict(paths=n,points=count_points,subdivisions=None if cubic else sub,drive={},
             blendSHA256=digest(folder/'hair.blend'))
    if cubic:
        # Re-evaluate the serialized control positions and local wind limits.
        # Any signed phase up to MAX_DRIVE is included in this neutral test.
        p=(points[...,[0,2,1]]*[1,1,-1]-eye)*1000
        amplitude=limits*mobility[:,None]*np.linspace(0,1,count_points)**2.15
        if (not np.isfinite(limits).all() or limits.min()<0 or limits.max()>1.
                or np.any(amplitude[:,0])):raise ValueError('Invalid strand wind limits')
        safe=surf.curve_motion(p,amplitude*MAX_DRIVE,WIND_MM)
        out['envelope']=dict(maxDrive=MAX_DRIVE,spans=int(safe.size),
                             flaggedSpans=int((safe<1.).sum()),flaggedPaths=int((safe.min(1)<1.).sum()))
        print('Cubic swept envelope',out['envelope'],flush=True)
    for k in loads:
        total={}
        step=8192 if cubic else 2048
        for i in range(0,n,step):
            sl=slice(i,i+step)
            p=(points[sl][...,[0,2,1]]*[1,1,-1]-eye)*1000
            amplitude=limits[sl]*mobility[sl,None]*np.linspace(0,1,count_points)**2.15
            p+=amplitude[...,None]*(WIND_MM*k)
            hit=surf.curves(p)[0] if cubic else surf.trace(split(p,sub))
            part=count('strands',hit,ear)
            for key,v in part.items():total[key]=total.get(key,0)+v
        out['drive'][str(k)]=total
        print('Strands',k,n,total,flush=True)
    return out


def inspect(name,o):
    folder=o.work/'exports'/name/o.layer
    body=o.work/'web/public/characters'/name
    runtime=body/o.layer
    info=read(folder/'hair.json')
    eye,head=map(np.asarray,(info['eyeMeters'],info['headMeters']))
    result=dict(subject=name,style=info['recipe']['style'],levels=[])
    for i,rec in enumerate(info['runtime']['levels']):
        path=body/f'lod{i}.glb'
        v,tri,_=dict(parse(path,['Face'],neutral=True))['Face']
        v=(v-joint_origins(path,('Head',))['Head']+head-eye)*1000
        surf=Surface(v,tri)
        ears=Ears(path,v,tri)
        if i==0:
            if o.fibres and info['runtime'].get('strands'):
                actual=ViewerStrands(runtime,info['runtime'],eye,head,v,tri,ears)
                result['filaments']=actual.neutral(surf,o.loads,count)
                del actual
            with np.load(folder/'guides.npz',allow_pickle=False) as g:
                p=g['points']
                pin=int(ears.pinna[g['triangle']].sum())
                minimum=ears.distance_at(tri,g['triangle'],g['bary'])
                hit=surf.curves(p)[0] if o.cubic else surf.trace(split(p,o.sub))
                result['guides']=dict(paths=len(p),onEar=pin,minMarginMm=round(float(minimum.min()),3),
                                      guideSHA256=digest(folder/'guides.npz'),
                                      **count('guides',hit,ears.pinna))
                print(name,result['guides'],flush=True)
            if o.blender:
                result['blender']=blender(folder,eye,surf,ears.pinna,o.sub,o.loads,o.cubic)
        file=runtime/f'lod{i}.glb'
        v,_,shapes=dict(parse(file,('Locks',)))['Locks']
        p=(v.reshape(rec['cards'],-1,2,3)+head-eye)*1000
        bend=shapes['Sway'].reshape(p.shape)*1000
        cases={str(k):ribbon(surf,ears.pinna,p+k*bend) for k in o.loads}
        if i==0 and o.fibres and 'filaments' not in result:
            result['filaments']=instanced(surf,ears.pinna,p,bend,file,info['recipe']['style'],o.loads)
        result['levels'].append(dict(lod=i,cards=len(p),drive=cases,
                                     headSHA256=digest(path),hairSHA256=digest(file)))
        print(name,i,'at rest',cases.get('0.0',cases[str(o.loads[0])]),flush=True)
    return result


def failures(subjects):
    """Keep the original counts available for inspection when a build fails."""
    for data in subjects:
        key=data['subject']+'/'+data['style']
        guides=data['guides']
        if guides['onEar'] or guides['minMarginMm']<2.75:
            yield key+' invalid root or ear clearance'
        if guides['crossings']:
            yield key+' guide crossings'
        for layer in ('filaments','blender'):
            if data.get(layer,{}).get('envelope',{}).get('flaggedSpans'):
                yield f'{key} {layer} wind envelope intersects the neutral head'
            for drive,counts in data.get(layer,{}).get('drive',{}).items():
                if counts['crossings']:
                    yield f'{key} {layer} at {drive}'
        for level in data['levels']:
            for drive,counts in level['drive'].items():
                if counts['faceContacts'] or any(counts[k]['crossings'] for k in ('center','ribbon')):
                    yield f"{key} LOD {level['lod']} at {drive}"


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--work',type=Path,default=ROOT)
    a.add_argument('--layer',default='hair')
    a.add_argument('--blender',action='store_true')
    a.add_argument('--fibres',action='store_true',help='Reconstruct all LOD 0 shader centre lines')
    a.add_argument('--strict',action='store_true',help='Return failure on any detected crossing or ear clearance violation')
    test=a.add_mutually_exclusive_group()
    test.add_argument('--sub',type=int,choices=[1,2,3,4,8],default=4)
    test.add_argument('--cubic',action='store_true',help='Test guide and Blender curves for crossings between samples')
    a.add_argument('--loads',type=float,nargs='+',default=[0.,-MAX_DRIVE,MAX_DRIVE])
    a.add_argument('--out',type=Path,default=ROOT/'proof/58-hair/ear-fit/intersections.json')
    o=a.parse_args()
    o.out.parent.mkdir(parents=True,exist_ok=True)
    subjects=[inspect(name,o) for name in roster(o.names)]
    problems=list(failures(subjects))
    curves=('First contact per Catmull-Rom span from cubic plane roots. Coplanar contact excluded.'
            if o.cubic else f'Curves sampled at {o.sub} subdivisions.')
    write(o.out,dict(method='Two-sided segments and ribbon interiors against the actual Face triangles in each rest rig. Ear triangles include attachment. Exclude first 0.01 mm of root segments. Ribbon counts include transparent regions. Signed loads use the Sway basis. '+curves,
                  subjects=subjects,failures=problems))
    if problems and o.strict:raise SystemExit('\n'.join(problems))
