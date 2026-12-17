"""Preflight a whole cast, then create and verify one character at a time.

Only capture and the explicit Studio steps can call a provider. All final
bakes are built away from the public viewer and validated before promotion.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import capture_set as cs


def read(file):
    return json.loads(file.read_text(encoding='utf-8'))


def write(file,data):
    file.parent.mkdir(parents=True,exist_ok=True)
    pending=file.with_name('.'+file.name+'.'+str(os.getpid()))
    pending.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    pending.replace(file)


def schedule(d,face_only=True,fitted=True,retexture=True,hair=None,hair_mask=False,hair_study=False,hair_roots=False,*,fresh=False,registered_uv=False,compact=False):
    """Describe the exact disk contract of each paid stage. No clients or credentials."""
    def present(file):
        return not fresh and (d/file).is_file()
    def missing(files):
        return [p for p in files if not present(p)]

    foundation=[p+'.png' for p in [*cs.FOUNDATION,'stroma','mouth-study','mouth-mask']]
    if not face_only:foundation.extend(('hairmask.png','weave.png'))
    # The guide JPEGs and landmark files are local derivatives, not API outputs.
    angles=[f'scan/{k}.png' for k in (*cs.BASE_ANGLES,*cs.BASE_NORMALS)]
    if not registered_uv:angles.append('scan/directUV.png')
    images={'capture':missing(foundation),'angles':missing(angles)}
    local={'capture':missing([p+'.points.json' for p in cs.BASE_POINTS[:-1]]),
           'angles':missing(['sculpt.points.json'])}
    if registered_uv:local['angles']+=missing(['scan/directUV.png'])
    if compact:
        local['angles']+=missing([f'scan/{k}.points.json' for k in cs.BASE_ANGLES if k!='back'])
    studio=[k for k in ('target','retexture') if (k=='target' or retexture) and not present(k+'.glb')]
    if 'target' in studio:
        local['capture']+=missing([k+'.jpg' for k in ('face','west','back','east')])
    if 'retexture' in studio:
        local['angles']+=missing(['scan/'+k+'.jpg' for k in ('face','west','back','east')])
    if fitted:
        images['fit-capture']=cs.fitted_outputs() if fresh else cs.missing_outputs(d)
        local['fit-capture']=sorted(set(missing(cs.fit_files()))-set(images['fit-capture'])-set(angles))
    if hair_mask and face_only:
        images['hair-mask']=missing(['hairmask.png'])
        local['hair-mask']=[]
    if hair_study:
        from hair_reference import VIEWS
        maps=hair_study!='rgb'
        kinds=('normal','depth') if maps else ()
        images['hair-views']=missing(['hair/views.png',*(f'hair/{v}-{k}.png' for v in VIEWS for k in kinds)])
        ext=('png','jpg') if maps else ('jpg',)
        local['hair-views']=missing([f'hair/{v}.{k}' for v in VIEWS for k in ext])
        if not present('hair/volume.glb'):
            studio.append('hair')
    stages=[]
    for key in ('capture','hair-mask','target','angles','retexture','fit-capture','hair-views','hair-volume'):
        if key in images:
            payments=images[key]
            steps='capture' if payments else ('prepare' if local[key] else 'cached')
            stages.append(dict(stage=key,status=steps,images=len(payments),outputs=payments,local=local[key]))
        elif key=='target' or key=='retexture' and retexture:
            stages.append(dict(stage=key,status='studio' if key in studio else 'cached'))
        elif key=='hair-volume' and hair_study:
            status='studio' if 'hair' in studio else ('cached' if present('hair/volume.json') else 'prepare')
            stages.append(dict(stage=key,status=status))
    stages.append(dict(stage='rebuild',status='offline'))
    if hair_roots:
        jobs=images['hair-roots']=missing(['hair/scalp-buzz.png','hair/scalp-mask.png'])
        local=missing(['hair/scalp-base.png','hair/scalp-base.json'])
        stages.append(dict(stage='hair-roots',status='capture' if jobs else 'cached',
                           images=len(jobs),outputs=jobs,local=local))
    stages.extend(dict(stage=key,status='offline') for key in
                  [*(['hair'] if hair else []),'verify',*(['review'] if fitted or compact else []),'publish'])
    ready=all(s['status'] in ('cached','offline') for s in stages)
    return dict(subject=d.name,fitted=fitted,imageOutputs=sum(map(len,images.values())),
                studioStages=studio,offlineReady=ready,localOnly=not studio and not any(images.values()),stages=stages)


def hair_recipe(d,style,study,roots=False):
    from hair import config
    result=config(d,style)
    if roots:result['growth']=True
    if study:
        previous=config(d)
        if (d/'hair.json').exists() and previous['style']!=result['style']:
            raise ValueError('The hair study and sources/'+d.name+'/hair.json must use the same style.')
        result.update(volume=True,maps=study!='rgb')
        if style=='recipe' and not (d/'hair.json').exists():
            result['style']='reference'
    return result


def prepare(api,name,args):
    """Check all subjects before any paid call. Planning must leave the tree untouched."""
    from portrait_capture import is_photo, use_pigment, local_atlas
    photo=getattr(args,'photographic',False)
    d=api.SOURCES/name
    new=not d.exists()
    if new:
        if not args.image:
            raise ValueError(f'Provide --image PATH for new subject {name} or run init first.')
        if (api.WEB/name/'asset.json').is_file() or (api.ROOT/'exports'/name/'face.glb').is_file():
            raise ValueError('This ID already has assets without its original sources. Use a new ID.')
        from PIL import Image
        with Image.open(args.image) as image:image.verify()
        cfg=api.new_recipe(name,args.recipe or api.ROOT/'templates/recipe.json',photo)
    else:
        cfg=api.recipe(d)
        if photo and not is_photo(cfg):
            raise ValueError(f'{name} uses the standard capture profile. Choose a new ID for a photographic capture.')
        api.need(d,['concept.png'])
        if args.image:
            receipt=d/'concept.json'
            original=read(receipt).get('inputDigest') if receipt.is_file() else None
            if cs.digest(args.image) not in (original,cs.digest(d/'concept.png')):
                raise ValueError(f'{name} already belongs to a different portrait. Use another ID.')
        if args.recipe and api.validated(api.new_recipe(name,args.recipe,photo))!=cfg:
            raise ValueError(f'{name} already has a different recipe. Use a new ID or edit its local recipe explicitly.')
        api.check_captures(d)
    prior=cs.full_started(d)
    # Manual Studio handoffs and crashes can precede the first fitted file.
    # Preserve the selected service stages even if resume omitted the flags.
    record=api.ROOT/'exports'/name/'run.json'
    previous=read(record).get('plan',{}) if not new and record.is_file() else {}
    if previous.get('subject')!=name:previous={}
    if args.fitted is False and prior:
        raise ValueError('This ID has fitted observations. Use a new ID for a basic build.')
    fitted=previous.get('fitted',False) if args.fitted is None else args.fitted
    retexture=previous.get('retexture',True) if args.skip_retexture is None else not args.skip_retexture
    if args.hair_mask and not args.hair:raise ValueError('Specify --hair with --hair-mask')
    if args.hair_study and not args.hair:raise ValueError('Specify --hair with --hair-study or --hair-study-rgb')
    if args.hair_roots and not args.hair:raise ValueError('Specify --hair with --hair-roots')
    compact=is_photo(cfg) and not (fitted or prior)
    if use_pigment(cfg) and not (fitted or prior or compact):
        raise ValueError('The portrait pigment pass needs a photographic or fitted build.')
    mask=args.hair_mask or use_pigment(cfg)
    result=schedule(d,cfg.get('faceOnly',False),fitted or prior,retexture,args.hair,mask,args.hair_study,args.hair_roots,
                    registered_uv=local_atlas(cfg),compact=compact)
    result['compact']=compact
    result['captureProfile']=cfg.get('captureProfile','standard')
    result['registeredUV']=local_atlas(cfg)
    result['hairMask']=mask
    if args.hair:
        from hair_reference import required, validate
        groom=result['hair']=hair_recipe(d,args.hair,args.hair_study,args.hair_roots)
        result['hairStudy']=bool(args.hair_study)
        result['hairRoots']=args.hair_roots
        if groom['growth']:
            from hair_growth import required as scalp_files, validate as validate_scalp
            missing=[p for p in scalp_files(d) if not p.is_file()]
            if not missing:
                validate_scalp(d)
            elif not args.hair_roots:
                raise ValueError('Restore the scalp study or plan with --hair-roots.')
            elif any(p.suffix=='.json' and p.with_suffix('.png').is_file() for p in missing):
                raise ValueError('Restore missing scalp receipts before resuming.')
        if groom['volume']:
            missing=[p for p in required(d,groom['maps']) if not p.is_file()]
            if not missing:
                validate(d,groom['maps'])
            elif not args.hair_study:
                option='--hair-study' if groom['maps'] else '--hair-study-rgb'
                raise ValueError(f'Missing hair study inputs. Restore the captures or plan with {option}.')
            elif any(p.suffix=='.json' and p.name!='volume.json' and p.with_suffix('.png').is_file() for p in missing):
                raise ValueError('Restore missing Nano Banana hair receipts before resuming.')
    result['retexture']=retexture
    result['input']='new' if new else 'existing'
    result['conceptSHA256']=cs.digest(args.image if new else d/'concept.png')
    if new:result['recipeSHA256']=cs.digest(args.recipe or api.ROOT/'templates/recipe.json')
    result['offline']=args.offline or os.getenv('THRUM_OFFLINE')=='1'
    result['requiresFittedFlag']=bool(prior and not fitted and next(
        s['status'] for s in result['stages'] if s['stage']=='fit-capture')!='cached')
    if getattr(args,'capture_only',False):
        if args.hair_roots:
            raise ValueError('--hair-roots requires a rebuilt head. Omit --capture-only.')
        if args.render:
            raise ValueError('--render requires a build. Omit --capture-only.')
        result['captureOnly']=True
        result['stages']=[s for s in result['stages'] if s['status']!='offline']
    return result


@contextmanager
def lock(root,key):
    """Reject concurrent writers. OS locks are released even if the worker dies."""
    folder=root/'.cache'/'jobs'
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/(key+'.lock')).open('a+b') as handle:
        try:
            if os.name=='nt':
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as err:
            raise ValueError(f'Another creation job is active for {key}.') from err
        yield


def private_tree(root,work,name):
    """Run the same CLI in an isolated output tree. No environment file or old viewer."""
    ignored=shutil.ignore_patterns('__pycache__','*.blend','*.blend1','.DS_Store')
    for folder in ('pipeline','scripts','templates','tests'):
        shutil.copytree(root/folder,work/folder,ignore=ignored)
    for file in ('thrum.py','package.json'):shutil.copyfile(root/file,work/file)
    (work/'node_modules').symlink_to(root/'node_modules',target_is_directory=True)
    # The editable fit, UV studies and maps belong in the local source folder.
    # Only published assets are isolated here. The .cache is intentionally new.
    (work/'sources').mkdir()
    (work/'sources'/name).symlink_to(root/'sources'/name,target_is_directory=True)
    (work/'web/public/characters').mkdir(parents=True)
    for js in (root/'web').glob('*.js'):shutil.copyfile(js,work/'web'/js.name)
    write(work/'subjects.json',{'subjects':[name]})


def run_private(work,*args):
    env={k:v for k,v in os.environ.items() if k not in ('GEMINI_API_KEY','GOOGLE_API_KEY','TRIPO_API_KEY','PYTHONPATH')}
    env['THRUM_OFFLINE']='1'
    subprocess.run([sys.executable,'-u','thrum.py',*args],cwd=work,env=env,check=True)


def candidate(work,name,fitted):
    """Record the exact bytes that passed validation and will enter the viewer."""
    public=work/'web/public/characters'/name
    folder=work/'exports'/name
    asset=read(public/'asset.json')
    if set(asset['levels'])!={'0','1','2'}:raise ValueError('Missing viewer level')
    audit=read(folder/'checks/asset-audit.json')[name]
    if audit['portrait']['channels']!=52:raise ValueError('Missing facial controls')
    models={file.name:cs.digest(file) for file in
            [folder/'face.glb',*(public/f'lod{i}.glb' for i in range(3))]}
    expected={'face.glb':audit['portrait']['sha256'],**{f'lod{i}.glb':level['sha256']
                                                         for i,level in enumerate(audit['levels'])}}
    if models!=expected:raise ValueError('One or more GLBs changed after verification')
    export=read(folder/'face.json')
    maps=['blink.png','wrinkles.png']
    for slot in ('orbitalAtlas','strainAtlas'):
        if slot in export:maps.append(export[slot]['file'])
    if 'lipAtlas' in export:maps.extend(export['lipAtlas'][k] for k in ('albedo','normal'))
    surfaces={'face.json':cs.digest(folder/'face.json')}
    for file in maps:
        if Path(file).name!=file or not file.endswith('.png'):raise ValueError('Unexpected performance map path')
        surfaces[file]=cs.digest(folder/file)
        if surfaces[file]!=cs.digest(public/file):raise ValueError('Portable map differs from the viewer '+file)
    from studies import resources
    if asset.get('resources')!=resources(public):raise ValueError('Viewer asset revisions changed after verification')
    info=dict(subject=name,models=models,surfaces=surfaces,triangles=[asset['levels'][str(i)]['triangles'] for i in range(3)],
              channels=audit['portrait']['channels'],viewer=f'?c={name}&shot=Portrait')
    info['authoring']={f.name:cs.digest(f) for f in (folder/'face.blend',folder/'preview.png') if f.is_file()}
    if 'beard' in asset:
        from beard import verify as verify_beard
        from beard_motion import verified_motion,verified_runtime
        info['beard']=verify_beard(public,asset,work/'sources'/name)
        report=folder/'checks/beard'/name/'motion.json'
        verified_motion(read(report),asset)
        info['beard']['motion']=cs.digest(report)
        runtime=report.with_name('viewer.json')
        verified_runtime(read(runtime),asset)
        info['beard']['viewer']=cs.digest(runtime)
    elif (public/'beard.bin').exists():
        raise ValueError('Orphan beard attachment stream')
    if (folder/'hair').is_dir() or (public/'hair').is_dir():
        from hair import verify_assets
        groom=verify_assets(folder/'hair',public/'hair',public)
        if groom['runtime']['lod0']!=models['lod0.glb'] or groom['inputs'][f'exports/{name}/face.glb']!=models['face.glb']:
            raise ValueError('Hair and head versions differ')
        info['hair']=groom['runtime']
        info['viewer']+='&hair=1'
    if fitted:
        report=read(folder/'review/review.json')
        if report['state'] not in ('inspect','checked'):
            raise ValueError(f"{name} review {report['state']}. No character published.")
        if len(report['geometry'])!=18 or any(v['state']!='pass' for v in report['geometry'].values()):
            raise ValueError('Missing or unsuccessful geometry checks')
        if report['glb']!=models['lod0.glb'] or report['inputs']!=asset['captureDigest']:
            raise ValueError('Review does not match the candidate')
        from review import appearance
        if report['appearance']!=appearance(work,public):raise ValueError('Surface or shader changed after review')
        info.update(evidence=report['evidence'],review=report['state'],findings=len(report['issues']),
                    expressions=len(report['motion']),inputs=report['inputs'])
    return info


def install(root,work,name,refresh):
    """Publish only generated deliverables. Roll back on a failed move or catalog update."""
    exports=Path('exports')/name
    public=Path('web/public/characters')/name
    if (work/exports/'hair').is_dir():
        from hair import protect_edit
        protect_edit(root/exports/'hair')
    previous=work/'previous'
    paths=[]
    for p in (work/exports).iterdir():
        if p.name=='review':
            # Preserve the local judgement history and any matched renders.
            paths.extend(q.relative_to(work) for q in p.iterdir() if q.is_file())
        elif p.is_file() or p.name in ('checks','hair'):paths.append(p.relative_to(work))
    if (work/'templates/master.blend').is_file():paths.append(Path('templates/master.blend'))
    if (work/'exports/blender-check.json').is_file():
        # Keep each one-character Blender report alongside that character's checks.
        (work/'exports/blender-check.json').replace(work/exports/'checks/blender.json')
    # Keep optional authoring files from a previous build out of the
    # published directory if this candidate deliberately omitted them.
    retired=[exports/file for file in ('face.blend','preview.png')
             if (root/exports/file).is_file() and not (work/exports/file).is_file()]
    history=None
    if retired:
        folder=root/exports/'history'
        folder.mkdir(parents=True,exist_ok=True)
        history=Path(tempfile.mkdtemp(dir=folder,prefix='retired-'))
    paths.append(public)
    moved=[]
    index=root/public.parent/'catalog.json'
    old_catalog=index.read_bytes() if index.exists() else None
    try:
        for rel in retired+paths:
            src,dest=work/rel,root/rel
            backup=history/rel.name if rel in retired else previous/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            # Register intent before either rename. A cancellation can be
            # delivered after a successful syscall but before the next line.
            moved.append((src,dest,backup))
            if dest.exists():
                backup.parent.mkdir(parents=True,exist_ok=True)
                dest.replace(backup)
            if rel not in retired:src.replace(dest)
        refresh()
    except BaseException:
        for src,dest,backup in reversed(moved):
            if not src.exists() and dest.exists() and src.relative_to(work) not in retired:
                dest.replace(src)
            if backup.exists():backup.replace(dest)
        if old_catalog is None:
            index.unlink(missing_ok=True)
        elif not index.exists() or index.read_bytes()!=old_catalog:
            restore=index.with_name('.catalog-rollback-'+str(os.getpid()))
            restore.write_bytes(old_catalog)
            restore.replace(index)
        raise


def build_checked(api,name,args,plan,progress):
    """The viewer continues to serve the previous accepted build during all tests."""
    from studies import catalog
    from review import fingerprint
    root=api.ROOT
    fitted=plan['fitted']
    review_required=fitted or plan.get('compact',False)
    source=root/'sources'/name
    api.check_captures(source,fitted=fitted)
    digest=fingerprint(source)[0]
    if (plan.get('hair') or {}).get('growth'):
        from scalp_reference import preserve
        preserve(source,root/'exports'/name/'face.glb')
    with tempfile.TemporaryDirectory(dir=root/'.cache',prefix='candidate-'+name+'-') as tmp:
        work=Path(tmp)
        progress('rebuild')
        private_tree(root,work,name)
        run_private(work,'rebuild',name,*(['--no-blend'] if args.no_blend else []),
                    *(['--render'] if args.render else []))
        if args.hair_roots:
            from hair_growth import capture
            progress('hair-roots')
            stage=next(s for s in plan['stages'] if s['stage']=='hair-roots')
            capture(name,stage['status']=='capture' and not plan['offline'],True,
                    face=work/'exports'/name/'face.glb')
        if args.hair:
            progress('hair')
            write(work/'groom.json',plan['hair'])
            run_private(work,'hair',name,'--config',str(work/'groom.json'),
                        *(['--no-blend'] if args.no_blend else []),*(['--render'] if args.render else []))
            if read(work/'exports'/name/'hair/hair.json')['recipe']!=plan['hair']:
                raise ValueError('Hair settings changed during the bake')
        progress('verify')
        checks=work/'exports'/name/'checks'
        try:
            run_private(work,'verify',name,'--jobs',str(args.jobs),'--out',str(checks))
            if review_required:
                progress('review')
                run_private(work,'review',name,'--checks',str(checks))
            result=candidate(work,name,review_required)
            if args.hair:
                if 'hair' not in result or hair_recipe(source,args.hair,args.hair_study,args.hair_roots)!=plan['hair']:
                    raise ValueError('Missing or outdated hair candidate')
            if fingerprint(source)[0]!=digest:raise ValueError('Source inputs changed during the bake. Rebuild before publication.')
        except BaseException:
            # Keep diagnostics separate from the last successful checks.
            failure=Path(tempfile.mkdtemp(dir=root/'exports'/name,prefix='failed-'))
            for folder in (checks,checks.parent/'review'):
                if folder.exists():folder.rename(failure/folder.name)
            print('Candidate diagnostics saved in',failure,flush=True)
            raise
        result['inputs']=digest
        write(work/'exports'/name/'published.json',result)
        progress('publish')
        with lock(root,'_catalog'):
            install(root,work,name,catalog)
        return result


def retexture_source(d,plan,args):
    if (args.adapter and 'retexture' in plan['studioStages'] and (d/'target.glb').is_file()
            and not plan['offline']):
        path=d/'target.json'
        task=read(path).get('task') if path.is_file() else None
        ids=task.get('model_ids') if isinstance(task,dict) else None
        if not isinstance(ids,list) or not ids or not isinstance(ids[0],str) or not ids[0].strip():
            raise ValueError('Studio retexture requires the original model ID in target.json. '
                             'Restore the private receipt, use a manual handoff or pass --skip-retexture.')


def create_one(api,plan,args):
    name=plan['subject']
    d=api.SOURCES/name
    path=api.ROOT/'exports'/name/'run.json'
    record=dict(format=1,subject=name,plan=plan)
    def progress(step,state='running'):
        record.update(stage=step,state=state)
        write(path,record)
    try:
        progress('init')
        if plan['input']=='new':
            api.init(SimpleNamespace(name=name,image=args.image,recipe=args.recipe or api.ROOT/'templates/recipe.json',
                                     photographic=getattr(args,'photographic',False)))
        if args.hair and not (d/'hair.json').exists():
            fields=['style','volume','maps']+(['growth'] if args.hair_roots else [])
            write(d/'hair.json',{k:plan['hair'][k] for k in fields})
        for stage in plan['stages']:
            if stage['status'] in ('offline','cached'):continue
            key=stage['stage']
            if key=='hair-roots':continue  # Requires the newly rebuilt private head.
            progress(key)
            if key=='hair-views':
                from hair_reference import VIEWS
                submit=stage['status']=='capture'
                if submit and plan['offline']:raise ValueError('Provider stage blocked in offline mode')
                map_args=['--maps',*VIEWS] if plan['hair']['maps'] else []
                api.pipeline('hair_reference',name,*map_args,*(['--capture'] if submit else []),paid=submit)
            elif key=='hair-volume':
                if stage['status']=='prepare':
                    from hair_reference import adopt_volume
                    adopt_volume(d)
                elif plan['offline']:
                    raise ValueError('Provider stage blocked in offline mode')
                elif not api.studio(name,'hair',args.adapter):
                    progress(key,'handoff')
                    return False
            elif plan['offline']:
                if stage['status']!='prepare':raise ValueError('Provider stage blocked in offline mode')
                # A missing crop description or set of points can be rebuilt
                # from local pixels. Keep the provider guard in the child.
                api.run(api.PYTHON,'thrum.py',key,name)
            elif key in ('target','retexture'):
                if not api.studio(name,key,args.adapter):
                    progress(key,'handoff')
                    return False
                api.need(d,[key+'.glb'])
                api.check_captures(d)
                if key=='target':retexture_source(d,plan,args)
            elif key=='capture':api.capture(name)
            elif key=='hair-mask':
                if not (d/'hairmask.png').is_file():api.pipeline('extract',name,'--stages','hairmask',paid=True)
            elif key=='angles':api.angles(name)
            elif key=='fit-capture':api.fit_capture(name)
            else:raise ValueError('Unknown creation stage '+key)
        checked=schedule(d,api.recipe(d).get('faceOnly',False),plan['fitted'],plan['retexture'],args.hair,plan['hairMask'],args.hair_study,
                         registered_uv=plan['registeredUV'],compact=plan['compact'])
        if not checked['offlineReady']:raise ValueError(f'Incomplete captures. Run create {name} --plan again.')
        if args.hair and plan['hair']['volume']:
            from hair_reference import validate
            validate(d,plan['hair']['maps'])
        if plan.get('captureOnly'):
            api.check_captures(d,fitted=plan['fitted'])
            progress('capture','captured')
            print('Captures ready for offline build',name,flush=True)
            return True
        result=build_checked(api,name,args,plan,progress)
        record['result']=result
        progress('publish','published')
        print('Published',name,result['viewer'],flush=True)
        if result.get('review')=='inspect':
            print('Visual review suggested for',result['findings'],'observations in',path.parent/'review/review.json')
        return True
    except BaseException as exc:
        # Never copy a provider error, private path or grant into the public record.
        record['errorType']=type(exc).__name__
        progress(record.get('stage','init'),'failed')
        raise


def requests_for(args):
    """Resolve local files before dispatch. Never infer a paid cast from disk."""
    manifest=getattr(args,'manifest',None)
    if not manifest:
        names=cs.roster(args.names)
        if (args.image or args.recipe) and len(names)!=1:
            raise ValueError('Use one subject ID with --image or --recipe.')
        return [(name,args) for name in names]
    if args.image or args.recipe:
        raise ValueError('Use the image and recipe fields in the manifest.')
    batch=read(manifest)
    if not isinstance(batch,dict) or set(batch)!={'subjects'} or not isinstance(batch['subjects'],list):
        raise ValueError('Expected a JSON object with a subjects array')
    rows=batch['subjects']
    if any(not isinstance(r,dict) or 'id' not in r or set(r)-{'id','image','recipe'} for r in rows):
        raise ValueError('Batch entries require id and accept optional image and recipe paths')
    names=cs.roster([r['id'] for r in rows])
    selected=cs.roster(args.names) if args.names else names
    by_id=dict(zip(names,rows))
    if set(selected)-set(names):raise ValueError('Requested subject is absent from the manifest')
    def options(name):
        config=vars(args).copy()
        config['names']=[name]
        for field in ('image','recipe'):
            if field in by_id[name]:
                path=by_id[name][field]
                if not isinstance(path,str) or not path.strip():raise ValueError('Expected a local '+field+' path for '+name)
                config[field]=(manifest.parent/path).resolve(strict=True)
        return SimpleNamespace(**config)
    return [(name,options(name)) for name in selected]


def create(api,args):
    requests=requests_for(args)
    if args.render and args.no_blend:raise ValueError('--render requires Blender authoring. Remove --no-blend.')
    plans=[prepare(api,name,options) for name,options in requests]
    counts=dict(imageOutputs=sum(p['imageOutputs'] for p in plans),studioJobs=sum(len(p['studioStages']) for p in plans))
    if args.plan:
        print(json.dumps({'format':1,'subjects':plans,**counts},indent=2))
        return
    for option,k in [('max_images','imageOutputs'),('max_studio_jobs','studioJobs')]:
        limit=getattr(args,option,None)
        if limit is not None and counts[k]>limit:
            raise ValueError(f"Planned {k} ({counts[k]}) exceeds --{option.replace('_','-')} {limit}. No requests made.")
    for p in plans:
        name=p['subject']
        if p['offline'] and not p['localOnly']:
            steps=', '.join(s['stage'] for s in p['stages'] if s['status'] not in ('cached','offline'))
            raise ValueError(f'{name} needs {steps}. No requests made. Inspect create {name} --plan.')
        if p['requiresFittedFlag']:
            raise ValueError(f'{name} has a partial fit. Check create {name} --fitted --plan before continuing with --fitted.')
        retexture_source(api.SOURCES/name,p,args)
        if p['studioStages'] and args.adapter and not args.adapter.is_file():
            raise ValueError('Studio adapter does not exist.')
    for plan,(name,options) in zip(plans,requests):
        with lock(api.ROOT,plan['subject']):
            if plan!=prepare(api,name,options):raise ValueError('Inputs changed after planning. Rerun create.')
            if not create_one(api,plan,options):raise SystemExit(3)

