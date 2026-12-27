"""Reconstruct and package a named subject from its cached capture."""
from anatomy import *
from glb import Document
from lids import lids
from dentition import dentition
from wardrobe import wardrobe,neck_material
from groom import hair,spring_rig
from bake import bake_head,iris
from folds import bake_folds
from studies import publish,catalog
from tongue import papillae
from motion import embed_clips
from portable import portrait
from capture_lens import lens
import shutil
import argparse

WEB=ROOT/'web/public/characters'

def build(name,lods=(0,),rebake=False,folds=False,guide_only=False):
    source=ROOT/'sources'/name
    if rebake and not guide_only and (source/'performance/lips-2-mask.png').exists():
        from character_fit import refit
        refit(name)
    elif rebake and not guide_only:
        from portrait_capture import photographic
        if photographic(source):
            from character_fit import refit
            refit(name,compact=True)
    fit=conform(name,True)
    out=WEB/name
    maps=fit.d/'maps'
    shapes=face_shapes(fit)
    joints,weights=skeleton(fit.v)
    for center,rad,lid in fit.eyes:
        key='Eye'+('Left' if center[0]>0 else 'Right')
        joints[key]=(center,center+[0,0,.1],'Head')
    face_only=fit.cfg.get("faceOnly",False)
    chains=[] if face_only else spring_rig(fit,joints)
    weights=np.pad(weights,((0,0),(0,len(joints)-weights.shape[1])))
    h=head_mesh(fit,shapes,joints)
    if guide_only:
        # A UV guide is a capture input. Never export this intermediate as
        # an actor, even if a validated version already exists in the viewer.
        bake_head(fit,h,maps,roots=not face_only)
        neck_material(neck_mesh(fit,joints,weights,0),fit,maps)
        return
    out.mkdir(exist_ok=True,parents=True)
    if rebake or not (maps/'iris.png').exists() or not (maps/'base.jpg').exists():
        src=fit.d/'scan'
        if (src/'directUV.png').exists() and (src/'back-normal.png').exists():
            from skincam import prep
            from transfer_skin import transfer
            from periphery import gather
            from skin import composite
            bake_head(fit,prep(fit)[0],src/'frontal',roots=False)
            from projector import project_studies
            project_studies(fit)
            transfer(name)
            gather(fit)
            composite(fit.d,fit,h)
        else:
            bake_head(fit,h,maps,roots=not face_only)
            if face_only:shutil.copyfile(maps/'base.jpg',maps/'skin.jpg')
        iris(fit,maps)
    if rebake or folds or not (maps/'blink.png').exists():bake_folds(fit,h,maps)
    shutil.copyfile(maps/'blink.png',out/'blink.png')
    shutil.copyfile(maps/'wrinkles.png',out/'wrinkles.png')
    ground=fit.v[:13380,1].min()-.035
    scale=fit.cfg['height']/(fit.v[:13380,1].max()-ground)
    public={k:fit.cfg[k] for k in ('name','age','ageYears','role','height','style','accent','faceOnly','performance') if k in fit.cfg}
    info={'springs':chains,'subject':public,'eye':((np.mean([eye[0] for eye in fit.eyes],0)-[0,ground,0])*scale).tolist(),
          'ipd':scale*(fit.eyes[0][0][0]-fit.eyes[1][0][0]),'levels':{}}
    info['pupilSpanMm']=fit.cfg.get('pupilSpanMm',62.5)
    if fit.cfg.get('captureDistanceMm'):info['captureDistanceMm']=fit.cfg['captureDistanceMm']
    if fit.identity:
        from review import fingerprint
        from light_response import capture
        if fit.identity.get('captureMode')=='compact':
            info['motionPrior']={k:fit.identity[k] for k in ('observed','inferred','priorSha256')}
        if hasattr(fit,'pigment_report'):
            info['pigment']=fit.pigment_report
        elif not rebake and (out/'asset.json').is_file():
            saved=json.loads((out/'asset.json').read_text())
            if 'pigment' in saved:info['pigment']=saved['pigment']
        info['captureLight']=capture(fit)
        if rebake:info['captureDigest']=fingerprint(fit.d)[0]
        elif (out/'asset.json').is_file():
            info['captureDigest']=json.loads((out/'asset.json').read_text()).get('captureDigest')
    # Centre viewer lenses on measured features in exported metres. The
    # camera scales with the actual face and its morph travel at each IPD.
    centre=np.mean([p for p,_,_ in fit.eyes],0)
    view=lens(fit)
    crown=h.v if view is None else view.points(h.v)
    top=(crown[:,1].max()-centre[1])*scale
    bottom=(fit.v[747,1]-centre[1])*scale
    mouth=(fit.v[474]-centre)*scale
    pitch=info['ipd']/info['pupilSpanMm']
    widths=[v['mouth']['width'] for v in (fit.studies or {}).values()]
    info['framing']=dict(centerY=(top+bottom)*.5-.032*(top-bottom),
            faceDistance=2.84*(top-bottom),pivotZ=(h.v[:,2].min()-centre[2])*scale*.414,
            mouth=(mouth+[0.,2.55*pitch,-6.*pitch]).tolist(),
            mouthDistance=max([95.,*(w*1.41 for w in widths)])*pitch/.46,
            eyeDistance=(info['ipd']+54.*pitch)/.46)
    if hasattr(fit,'lid_report'):
        from pupil import settings
        info['ocular']=settings(fit)
        fmt=maps/'blink-format.txt'
        info['ocular']['contact']=fmt.exists() and fmt.read_text()=='contact'
        info['orbital']={side:{pose:q['fitted'] for pose,q in values.items()}
                        for side,values in fit.lid_report.items()}
    if fit.identity and (fit.d/'performance/full-normal.png').exists():
        from vermilion import atlas
        info['lipAtlas']=atlas(fit,h,maps)
        for file in ('labial.png','labial-n.png'):
            shutil.copyfile(maps/file,out/file)
    if fit.identity and ('full' in fit.studies or fit.identity.get('captureMode')=='compact'):
        import strain
        info['strainAtlas']=strain.atlas(fit,h,maps)
        shutil.copyfile(maps/'strain.png',out/'strain.png')
    if fit.identity and 'full' in fit.studies:
        import eye_detail
        eye_study=eye_detail.atlas(fit,h,maps)
        if eye_study:
            info['orbitalAtlas']=eye_study
            file=eye_study['file']
            shutil.copyfile(maps/file,out/file)
    custom_mouth=(fit.d/'mouth-mask.png').exists()
    if custom_mouth:papillae(fit)
    for lod in lods:
        doc=Document(joints,ground,scale,name,lod)
        doc.material('Skin',[1]*3,1,dict(base=maps/'base.jpg',normal=maps/'normal.jpg',orm=maps/'orm.png'))
        doc.material('Iris',[1]*3,.185,dict(base=maps/'iris.png'))
        if custom_mouth:
            doc.material('Tongue',[.99,.944,.929],.278,dict(base=maps/'tongue.jpg',normal=maps/'tongue-n.jpg'))
        else:
            doc.material('Tongue',[.44,.15,.13],.31)
        doc.material('Mouth',[.162,.041,.039] if fit.identity else [.091,.011,.014],.47,double=True)
        if lod and fit.identity:
            from distance import reduce
            levelhead=reduce(fit,h,shapes)
        else:
            levelhead=h if not lod else head_mesh(fit,shapes,joints,lod)
        margins=lids(fit,levelhead,joints,lod,doc)
        arches=dentition(fit,joints,doc,lod,skin=levelhead)
        if fit.identity and not lod:
            from dental_lod import compact
            arches=[compact(m) for m in arches]
        meshes=[levelhead,*margins,*arches,
                *mouth_interior(fit,shapes,joints,lod,arches,levelhead,h),*eye_geometry(fit,joints,lod)]
        head_count=sum(len(triangles(m.f)) for m in meshes)
        if face_only:
            neck=neck_mesh(fit,joints,weights,lod)
            if not (maps/'neck.jpg').is_file():neck_material(neck,fit,maps)
            textures={'base':maps/'neck.jpg'}
            if (maps/'neck-n.jpg').is_file():textures['normal']=maps/'neck-n.jpg'
            doc.material('Neck',[1.]*3,.585,textures)
            meshes.append(neck)
        else:
            meshes.extend(wardrobe(fit,joints,weights,lod,doc))
            meshes.append(hair(fit,joints,lod,chains,doc))
        join_skin(levelhead,next(m for m in meshes if m.name=='Neck'))
        if fit.identity:
            from oral_light import traces
            info['oralLight']=traces(fit,shapes,next(m for m in meshes if m.name=='Teeth'),doc.ground,doc.scale,h)
        if lod==0:
            if fit.identity:
                from vault_mesh import refine
                # Reserve the budget for moving anatomy first. Rank skull and ear
                # edges for the remaining splits, excluding the bust base.
                budget=max(0,45000-head_count)
                meshes[0]=refine(fit,levelhead,budget)
                info['surfaceRefinement']='vault-v4'
                info['vaultBudget']=budget
        if view:meshes=[view.mesh(m) for m in meshes]
        if lod==0:
            portrait(doc,fit,meshes,ROOT/'exports'/name,info,cage=levelhead if fit.identity else None)
        if face_only:
            # The neck section of the full template ends inside a jacket.
            # Give an exposed portrait the same closed contour as face.glb.
            from bust import trim
            ni=next(i for i,m in enumerate(meshes) if m.name=='Neck')
            meshes[ni],cap=trim(fit,meshes[0],meshes[ni],joints)
            doc.material('Base',[.014,.016,.018],.77,double=True)
            meshes.append(cap)
        if lod==2:
            from reduce import distant
            meshes=distant(meshes)
        details=[doc.mesh(m) for m in meshes]
        info['clips']=embed_clips(doc,fit,lod)
        doc.write(out/f'lod{lod}.glb')
        if lod==0 and fit.identity:
            from beard import publish as publish_beard
            beard=publish_beard(fit,meshes[0],out,info['ipd'])
            if beard:info['beard']=beard
        info['levels'][str(lod)]={'triangles':sum(m['triangles'] for m in details),'parts':details}
        print(name,lod,info['levels'][str(lod)]['triangles'],flush=True)
    if (out/'asset.json').exists():
        existing=json.loads((out/'asset.json').read_text())
        for key,level in existing.get('levels',{}).items():
            if (out/f'lod{key}.glb').exists():info['levels'].setdefault(key,level)
        if fit.identity and 0 not in lods and existing.get('fitting'):
            info['fitting']=existing['fitting']
        if 0 not in lods and 'beard' in existing:
            info['beard']=existing['beard']
    info.update(publish(name))
    if fit.identity and 0 in lods:
        from fitdata import publish as publish_fitting
        publish_fitting(name,fast=not rebake,info=info)
    else:
        from studies import commit
        commit(out/'asset.json',json.dumps(info,indent=2))
    catalog()

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('subjects',nargs='+')
    a.add_argument('--lods',type=int,nargs='+',choices=[0,1,2],default=[0])
    a.add_argument('--bake',action='store_true')
    a.add_argument('--guide-only',action='store_true',help='Bake the initial UV guide without exporting or publishing a character')
    a.add_argument('--folds',action='store_true',help='Refresh the expression relief and eyelid textures after a rig edit')
    args=a.parse_args()
    for c in args.subjects:build(c,args.lods,args.bake,args.folds,args.guide_only)
