"""Sample the reopened Cycles project against its own evaluated, moving face."""
import argparse
from pathlib import Path
import numpy as np
from hair_intersections import ROOT,roster,Surface,split,read,write,count,parse,Ears
from hair_blender import bpy
from capture_set import digest


def field(data,label,shape,integer=False):
    a=np.empty(shape,'i' if integer else 'f')
    data.attributes[label].data.foreach_get('value' if integer or len(shape)==1 else 'vector',a.ravel())
    return a


def scalp_frame(obj,face,graph):
    head=face.evaluated_get(graph)
    mesh=head.data
    xyz=np.empty((len(mesh.vertices),3),'f')
    mesh.vertices.foreach_get('co',xyz.ravel())
    tri=np.empty((len(mesh.loop_triangles),3),'i')
    mesh.loop_triangles.foreach_get('vertices',tri.ravel())
    rel=np.asarray(obj.matrix_world.inverted()@head.matrix_world)
    return (xyz@rel[:3,:3].T+rel[:3,3])*1000,tri


def inspect(name,o):
    folder=o.work/'exports'/name
    info=read(folder/'hair/hair.json')
    face=folder/'face.glb'
    v,tri,_=dict(parse(face,['Face'],neutral=True))['Face']
    pinna=Ears(face,(v-info['eyeMeters'])*1000,tri).pinna
    bpy.ops.wm.open_mainfile(filepath=str(folder/'hair/hair.blend'),load_ui=False,use_scripts=False)
    strands=bpy.data.objects['Render Strands']
    face=bpy.data.objects['Face']
    n=len(strands.data.curves)
    m=strands.data.curves[0].points_length
    indices=np.stack([field(strands.data,'root_corner_'+str(i),(n,),True) for i in range(3)],axis=-1)
    weights=field(strands.data,'root_weights',(n,3))
    rest=field(strands.data,'root_rest',(n,3))*1000
    report=dict(name=name,paths=n,subdivisions=None if o.cubic else o.sub,frames=[],
                blendSHA256=digest(folder/'hair/hair.blend'),faceSHA256=digest(folder/'face.glb'))
    scene=bpy.context.scene
    frames=range(scene.frame_start,scene.frame_end+2) if o.all_frames else o.frames
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        deps=bpy.context.evaluated_depsgraph_get()
        posed=strands.evaluated_get(deps)
        v,tri=scalp_frame(posed,face,deps)
        if len(pinna)!=len(tri):raise ValueError('Evaluated face topology changed')
        exact=(v[indices]*weights[...,None]).sum(1)
        p=np.empty((n,m,3),'f')
        posed.data.position_data.foreach_get('vector',p.ravel())
        p*=1000
        drift=np.linalg.norm(exact-p[:,0],axis=1)
        change=np.linalg.norm(exact-rest,axis=1)
        # Also test the actual first derivative. Four samples can miss a
        # shallow strand that turns back out within its first fraction.
        a,b,c=v[indices].transpose(1,0,2)
        normal=np.cross(b-a,c-a)
        d=p[:,1]-p[:,0]
        sine=(normal*d).sum(-1)/np.maximum(1.e-12,np.linalg.norm(normal,axis=1)*np.linalg.norm(d,axis=1))
        angle=float(np.degrees(np.arcsin(sine.clip(-1,1))).min())
        total=dict(frame=frame,peakScalpMm=round(float(change.max()),6),
                   maxDriftMm=round(float(drift.max()),6),minExitDeg=round(angle,6))
        # Test in a local frame near the head for float32 precision.
        center=v.mean(0)
        surf=Surface(v-center,tri)
        step=n if o.cubic else 2048
        for i in range(0,n,step):
            sample=p[i:i+step]-center
            if o.cubic:
                hits,params=surf.curves(sample)
            else:
                sample=split(sample,o.sub)
                hits=surf.trace(sample)
            stats=count('strands',hits,pinna)
            if o.details and stats['strands']:
                for j,k in list(zip(*np.nonzero(hits>=0)))[:6]:
                    location=sample[j,k]+center
                    if o.cubic:
                        t=float(params[j,k])
                        a,b=sample[j,k:k+2]
                        prev=sample[j,k-1] if k else 2*a-b
                        after=sample[j,k+2] if k+2<m else 2*b-a
                        location=location+.5*t*((b-prev)+t*((2*prev-5*a+4*b-after)+t*(-prev+3*a-3*b+after)))
                        print('span parameter',t)
                    print('contact',i+j,k,'head space xyz',location.round(3),
                          'distance from root',round(float(np.linalg.norm(location-p[i+j,0])),4))
            for key,x in stats.items():total[key]=total.get(key,0)+x
        report['frames'].append(total)
        print(name,total,flush=True)
    return report


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--work',type=Path,default=ROOT)
    samples=a.add_mutually_exclusive_group()
    samples.add_argument('--frames',type=int,nargs='+',default=[0,121,250,365,457,458,459,515])
    samples.add_argument('--all-frames',action='store_true',help='Test the full saved scene range and loop endpoint')
    test=a.add_mutually_exclusive_group()
    test.add_argument('--sub',type=int,choices=[1,2,4,8],default=4)
    test.add_argument('--cubic',action='store_true',help='Test each Catmull-Rom span against triangle planes between control points')
    a.add_argument('--out',type=Path,default=ROOT/'proof/58-hair/ear-fit/blender-animation.json')
    a.add_argument('--strict',action='store_true')
    a.add_argument('--details',action='store_true',help='Print locations of contacts to diagnose local clearance')
    o=a.parse_args()
    o.out.parent.mkdir(parents=True,exist_ok=True)
    data=[inspect(name,o) for name in roster(o.names)]
    method='Head-local evaluated Cycles face and all render curves with the saved wind, sampled on the Reel timeline. Initial 0.01 mm of skin attachment excluded.'
    if o.cubic:method+=' First intersection per Catmull-Rom span using cubic plane roots and triangle bounds. Coplanar contact excluded.'
    write(o.out,dict(method=method,subjects=data))
    if o.strict and any(x['crossings'] or x['minExitDeg']<=0 or x['maxDriftMm']>.002 for d in data for x in d['frames']):
        raise SystemExit('A rendered strand lost its root or entered the face')
