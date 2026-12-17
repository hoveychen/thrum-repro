"""Standalone animated head GLBs for look development and engine integration."""
from dataclasses import replace
from glb import Document
from motion import embed_clips
from bust import trim
from base import ROOT, FACS
import numpy as np
import shutil,json

def portrait(src,fit,meshes,folder,public=None,*,cage=None):
    # The standalone reference uses the same dimensions and neutral vertex
    # positions as the complete body, with its origin at the cut of the neck.
    parts=[m for m in meshes if m.name in {'Face','Neck','EyeLeft','EyeRight','Lashes','Lid margin','Teeth','Gingiva','Tongue','Mouth'}]
    index=next(i for i,m in enumerate(parts) if m.name=='Neck')
    neck,cap=trim(fit,next(m for m in parts if m.name=='Face'),parts[index],src.joints)
    parts[index]=neck
    parts.append(cap)
    src.material_inputs['Base']=dict(name='Base',color=[.014,.016,.018],rough=.77,double=True)
    joints={name:(p,q,parent if name!='Neck' else '') for name,(p,q,parent) in src.joints.items()
            if name in ('Neck','Head','EyeLeft','EyeRight')}
    doc=Document(joints,neck.v[:,1].min(),src.scale,fit.d.name+' portrait')
    transform=np.zeros((len(src.joints),len(joints)),'f')
    for i,k in enumerate(src.joints):
        transform[i,list(joints).index(k if k in joints else 'Neck')]=1.
    info=[]
    skin=fit.d/'maps/skin.jpg'
    for m in parts:
        if m.material not in doc.mat:
            settings=src.material_inputs[m.material].copy()
            if m.material=='Skin' and skin.exists():settings['maps']=dict(settings['maps'],base=skin)
            doc.material(**settings)
        info.append(doc.mesh(replace(m,w=m.w@transform)))
    raw_tracks=set(next(m for m in parts if m.name=='Face').shapes)
    tracks={k for k in raw_tracks if not k.startswith('__')}
    if tracks!=set(FACS):raise ValueError('Missing face channels '+str(set(FACS)-tracks))
    clips=embed_clips(doc,fit,0)
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/'face.glb'
    doc.write(file)
    for k in ('wrinkles.png','blink.png'):
        shutil.copyfile(fit.d/'maps'/k,folder/k)
    manifest={'name':fit.cfg['name'],'file':file.name,'clips':clips,'faceChannels':sorted(tracks),'correctives':sorted(raw_tracks-tracks),
              'units':'meters','skeleton':list(joints),'triangles':sum(m['triangles'] for m in info),
              'parts':info,'materialInputs':doc.g['asset']['extras']}
    if cage is not None:
        from hair_growth import registration
        manifest['scalpRegistration']=registration(file,doc,fit,cage,public['vaultBudget'])
    if public:
        for field in ('orbital','ocular','motionPrior','pigment'):
            if field in public:manifest[field]=public[field]
    for chart in ('orbitalAtlas','strainAtlas'):
        if public and public.get(chart):
            manifest[chart]=a=public[chart]
            shutil.copyfile(fit.d/'maps'/a['file'],folder/a['file'])
    if public and 'oralLight' in public:
        trace=public['oralLight'].copy()
        trace['originMeters']=((fit.dental_origin-doc.ground)*doc.scale).round(8).tolist()
        manifest['oralLight']=trace
    if public and 'lipAtlas' in public:
        manifest['lipAtlas']=a=public['lipAtlas']
        for k in ('albedo','normal'):shutil.copyfile(fit.d/'maps'/a[k],folder/a[k])
    (folder/'face.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(fit.d.name,'portrait',manifest['triangles'],'triangles',len(tracks),'channels',flush=True)
    return manifest
