"""Measure the exported hair with the head, neck and clothing in bind pose."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import roster
from exported import parse
from hair_fit import Scalp
from hair_contact import trial, radial_penetration, MAX_DRIVE, WIND_MM
from base import unit
from workflow import read, write


def check_shell(s,points):
    """Recheck radial warnings against the nearest real triangle.

    The radial grid can bridge a hollow under the skull or behind an ear.
    Find the closest face, edge or vertex directly, using the winding of the
    selected triangle for the side test. Intersections remain a separate check.
    """
    a,b,c=s.v[s.tri].transpose(1,0,2)
    normal=unit(np.cross(b-a,c-a))
    edges=[(p,q-p) for p,q in ((a,b),(b,c),(c,a))]
    result=[]
    # Inspect the most severe warnings first. Cap the brute force
    # diagnostic on a failed groom and explicitly report incomplete coverage.
    for point in points[:128]:
        h=((point-a)*normal).sum(-1)
        inside=np.sum(normal**2,axis=1)>.9
        closest=np.full_like(h,np.inf)
        for x,e in edges:
            dx=point-x
            inside&=(np.cross(e,dx)*normal).sum(-1)>=0
            t=((dx*e).sum(-1)/np.maximum(1.e-12,(e*e).sum(-1))).clip(0,1)
            d=dx-e*t[:,None]
            np.minimum(closest,(d*d).sum(-1),out=closest)
        closest[inside]=h[inside]**2
        i=np.argmin(closest)
        result.append(float(np.sqrt(closest[i])*np.sign(h[i])))
    return dict(flaggedPoints=len(points),checkedPoints=len(result),
                minSignedMm=round(min(result),5),maxSignedMm=round(max(result),5),
                onOrBehindPlane=sum(x<=0. for x in result))


def measure(s,base,bend):
    result = {}
    for value in [-MAX_DRIVE,-1.,-.5,0.,.5,1.,MAX_DRIVE]:
        sample=base+value*bend
        row=trial(s,sample)
        if row['headPaths']:
            depth=radial_penetration(s,sample)
            mask=depth>.5
            row['nearestTriangles']=check_shell(s,sample[mask][np.argsort(-depth[mask])])
        result[str(value)] = row
    return dict(paths=len(base),points=base.shape[1],samples=result,
                maxMovingTipMm=round(float(np.linalg.norm(bend[:,-1],axis=1).max()),3),
                maxRootMm=round(float(np.linalg.norm(bend[:,0],axis=1).max()),5))


def level(s,path,meta):
    v,_,shapes = dict(parse(path,('Locks',)))['Locks']
    shape = (meta['cards'],meta['segments']+1,2,3)
    p = (v.reshape(shape)+s.head-s.eye)*1000
    delta = shapes['Sway'].reshape(shape)*1000
    if not np.allclose(shapes['Sway']**2,shapes['GustCos']**2+shapes['GustSin']**2,atol=1.e-10):
        raise ValueError('Gust amplitude differs from the checked wind basis')
    def both(x):
        return x.transpose(0,2,1,3).reshape(-1,x.shape[1],3)
    return dict(centers=measure(s,p.mean(2),delta.mean(2)),edges=measure(s,both(p),both(delta)))


def blender(s,folder):
    from hair_blender import bpy
    bpy.ops.wm.open_mainfile(filepath=str(folder/'hair.blend'),load_ui=False,use_scripts=False)
    obj = bpy.data.objects['Render Strands']
    n = len(obj.data.curves)
    count = obj.data.curves[0].points_length
    points = np.empty((n,count,3),'f')
    obj.data.position_data.foreach_get('vector',points.ravel())
    # Sample every 13th child, spanning all lock types and all scalp regions.
    ids = np.arange(0,n,13)
    p = (points[ids][...,[0,2,1]]*[1,1,-1]-s.eye)*1000
    mobility = np.empty(n,'f')
    limits = np.empty((n,count),'f')
    obj.data.attributes['mobility'].data.foreach_get('value',mobility)
    obj.data.attributes['wind_limit'].data.foreach_get('value',limits.ravel())
    response = np.linspace(0,1,count)**2.15*mobility[ids,None]*limits[ids]
    return measure(s,p,response[...,None]*WIND_MM)


def inspect(name,work,include_blend):
    folder = work/'exports'/name/'hair'
    public = work/'web/public/characters'/name/'hair'
    record = read(folder/'hair.json')
    s = Scalp(ROOT/'sources'/name,folder.parent/'face.glb',{**record['recipe'],'volume':False})
    result = dict(subject=name,method='Bind pose, control points except the pinned root. Signed wind loads. Head counts flag approximate radial shell depth over 0.5 mm. For flagged points on exported levels and sampled children the nearest triangle recheck uses positive distance for the outer side. Units in mm.',
                  guides=record['clearance'])
    result['levels'] = [level(s if i==0 else s.for_level(public.parent/f'lod{i}.glb'),
                              public/f'lod{i}.glb',x) for i,x in enumerate(record['runtime']['levels'])]
    if include_blend and (folder/'hair.blend').exists():
        result['sampledChildren'] = blender(s,folder)
    for part in [*(p[k] for p in result['levels'] for k in ('centers','edges')),*([result['sampledChildren']] if 'sampledChildren' in result else [])]:
        worst={key:max(row[key] for row in part['samples'].values())
               for key in ('headPaths','maxHeadMm','neckOrCollarPaths','maxNeckOrCollarMm')}
        flags=[row['nearestTriangles'] for row in part['samples'].values() if 'nearestTriangles' in row]
        if flags:
            worst['minSignedMm']=min(x['minSignedMm'] for x in flags)
        print(name,part['paths'],part['points'],worst,flush=True)
    return result


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--work',type=Path,default=ROOT)
    a.add_argument('--blender',action='store_true')
    a.add_argument('--out',type=Path,default=ROOT/'proof/58-hair/clearance.json')
    o=a.parse_args()
    write(o.out,[inspect(n,o.work,o.blender) for n in roster(o.names)])
