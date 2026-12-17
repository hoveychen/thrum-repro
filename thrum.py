#!/usr/bin/env python3
"""Thrum's local, resumable entry point. Run from a Python environment with requirements.txt."""
from pathlib import Path
import argparse,sys,subprocess,re,hashlib,os,json,tempfile
from PIL import Image,ImageOps

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'pipeline'))
import capture_set
SOURCES=ROOT/'sources'
WEB=ROOT/'web/public/characters'
PYTHON=sys.executable
NAMES=capture_set.bundled_roster(ROOT)
BASE=list(capture_set.FOUNDATION)
ANGLES=list(capture_set.BASE_ANGLES)
POINTS=list(capture_set.BASE_POINTS)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def identifier(name):
    if not re.fullmatch('[a-z][a-z0-9_-]{0,62}',name):
        raise argparse.ArgumentTypeError('Use a lowercase letter, then letters, numbers, dashes or underscores')
    return name

def run(*cmd,paid=False):
    env=os.environ.copy()
    if not paid:env['THRUM_OFFLINE']='1'
    print('>',*(str(arg) for arg in cmd),flush=True)
    subprocess.run([str(x) for x in cmd],cwd=ROOT,env=env,check=True)

def pipeline(stage,*args,**kwargs):
    run(PYTHON,'pipeline/'+stage+'.py',*args,**kwargs)

def validated(data):
    from base import resolve_recipe
    from skin_relief import use_luminance
    from portrait_capture import use_pigment, local_atlas
    data=resolve_recipe(data)
    use_luminance(data)
    use_pigment(data)
    local_atlas(data)
    for k in ('frame','name','role','ageYears','age','height','athletic','macro','style'):
        if k not in data:raise ValueError('Missing recipe field '+k)
    if data['frame'] not in ['female','male']:raise ValueError('Unknown frame')
    if not all(0<=data[k]<=1 for k in ('age','athletic')):raise ValueError('Age and athletic are normalized weights')
    if not set(data['macro'])<={'african','asian','caucasian'}:raise ValueError('Unknown HM08 macro target')
    if any(v<0 for v in data['macro'].values()) or abs(sum(data['macro'].values())-1)>1.e-5:raise ValueError('Macro weights must sum to one')
    if not data['height']>0 or not data.get('pupilSpanMm',62.5)>0:raise ValueError('Invalid template dimensions')
    return data

def recipe(d):
    return validated(json.loads((d/'recipe.json').read_text()))

def new_recipe(name,path,photographic=False):
    cfg=json.loads(path.read_text())
    if path.resolve() in {(ROOT/'templates'/p).resolve() for p in ('recipe.json','recipe-wardrobe.json')}:
        cfg['name']=name.title()
    cfg.setdefault('faceOnly',True)
    if photographic:cfg['captureProfile']='photographic'
    validated(cfg)
    return cfg

def init(args):
    d=SOURCES/args.name
    if d.exists():raise ValueError('Subject already exists. Choose a new ID to protect prior captures.')
    cfg=new_recipe(args.name,args.recipe,getattr(args,'photographic',False))
    original_digest=sha(args.image)
    with Image.open(args.image) as original:
        im=ImageOps.exif_transpose(original)
        if 'A' in im.getbands():
            bg=Image.new('RGB',im.size,(175,175,175))
            bg.paste(im,mask=im.getchannel('A'))
            im=bg
        im=im.convert('RGB')
        if im.info.get('icc_profile'):
            from PIL import ImageCms
            import io
            profile=ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile']))
            im=ImageCms.profileToProfile(im,profile,ImageCms.createProfile('sRGB'),outputMode='RGB')
        # Preserve frame and proportions. Add neutral borders if the concept is not square.
        im=ImageOps.pad(im,(2048,2048),Image.Resampling.LANCZOS,color=(175,175,175))
        im.info.clear()
    d.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=d.parent,prefix='.init-') as tmp:
        work=Path(tmp)/args.name
        work.mkdir()
        (work/'recipe.json').write_text(json.dumps(cfg,indent=2)+'\n')
        im.save(work/'concept.png')
        (work/'concept.json').write_text(json.dumps(dict(source='local',inputDigest=original_digest,
             sha256=sha(work/'concept.png'),size=im.size),indent=2)+'\n')
        if d.exists():raise ValueError('Subject now exists. Choose a new ID.')
        work.rename(d)
    print('Prepared',d)

def need(d,files):
    missing=[f for f in files if not (d/f).is_file()]
    if missing:raise ValueError(d.name+' needs '+', '.join(missing))

def check_captures(d,*,fitted=False):
    # Rebuilds can trust cached measurements only if the matching capture is present.
    capture_set.validate(d,fitted=fitted)
    for k in POINTS[:-1]:
        path=d/(k+'.points.json')
        if not path.exists():continue
        obj=json.loads(path.read_text())
        if len(obj['points'])!=478 or obj['sha256']!=sha(d/(k+'.png')):
            raise ValueError('Run the landmark stage again for '+str(path))
    for k in ['target','retexture']:
        file=d/(k+'.glb')
        if not file.is_file():continue
        capture_set.validate_glb(file)
        receipt=file.with_suffix('.json')
        if receipt.is_file():
            info=json.loads(receipt.read_text())
            if info.get('sha256') and sha(file)!=info['sha256']:raise ValueError('Changed export '+str(file))

def status(who):
    d=SOURCES/who
    cfg=recipe(d)
    print(who,cfg['name'],'·',cfg.get('role',''))
    receipt=ROOT/'exports'/who/'run.json'
    if receipt.is_file():
        job=json.loads(receipt.read_text())
        print('   last creation ·',job['stage'],job['state'])
    if (ROOT/'exports'/who/'published.json').is_file():
        result=json.loads((ROOT/'exports'/who/'published.json').read_text())
        print('   accepted build ·',result['viewer'],'· review',result.get('review','basic'))
    groups={'aligned capture':[k+'.png' for k in BASE]+['stroma.png','mouth-study.png','mouth-mask.png'],
            'sculpt':['target.glb','sculpt.points.json'],
            'camera views':['scan/'+k+'.png' for k in ANGLES],
            'camera normals':['scan/'+k+'-normal.png' for k in ANGLES[1:]],
            'full UV':['scan/directUV.png'],'Studio retexture (optional)':['retexture.glb']}
    if capture_set.compact(d):
        groups.update({'registered landmarks':capture_set.compact_files(),
                       'compact fit':['compact-fit.json','compact-neutral.json']})
        print('   compact · four observed poses · 15 estimated from the motion template')
        print('   optional full capture ·',len(capture_set.missing_outputs(d)),'additional images')
    else:groups.update({'fit cameras and fields':capture_set.angle_files(),
                   'material studies':capture_set.MATERIAL_FILES+capture_set.PINNA,
                   'performance and dental observations':capture_set.motion_files(),
                   'fit landmarks':[f+'.points.json' for f,_ in capture_set.landmarks()],
                   'solved identity':['identity.json','neutral-fit.json']})
    for group,paths in groups.items():
        missing=[s for s in paths if not (d/s).is_file()]
        print('  ',group,'·','ready' if not missing else 'missing '+(', '.join(missing) if len(missing)<7 else str(len(missing))+' of '+str(len(paths))))
    f=WEB/who/'asset.json'
    if f.exists():
        info=json.loads(f.read_text())
        print('   viewer ·',', '.join('LOD'+k+' '+str(d['triangles']) for k,d in sorted(info['levels'].items())),'triangles')
        print('   head colour ·',', '.join(info.get('surfaces',[])))
        groom=f.parent/'hair/manifest.json'
        if groom.is_file():
            saved=json.loads(groom.read_text())
            heads=[info.get('resources',{}).get(f'lod{i}.glb') for i in range(3)]
            current=saved.get('heads')==heads and all(heads)
            print('   hair ·',saved['style'],'·',', '.join(str(x['cards']) for x in saved['levels']),
                  'cards ·','fitted mask' if saved.get('growth') else 'local hairline',
                  '·','matching head revisions' if current else 'rebuild for the current head')
            print('   inspect ·',f'?c={who}&shot=LeftEar&hair=1&roots=1&wind=0')
        elif (d/'hair.json').exists():
            print('   hair · recipe available · run thrum.py hair',who,'--plan')

def capture(who):
    from portrait_capture import use_pigment
    d=SOURCES/who
    cfg=recipe(d)
    need(d,['concept.png'])
    stages=BASE+(['hairmask'] if not cfg.get('faceOnly') or use_pigment(cfg) else [])
    pipeline('extract',who,'--stages',*stages,paid=True)
    pipeline('landmarks',who,paid=True)
    pipeline('optics',who,paid=True)
    pipeline('dentition_refs',who,paid=True)
    if not cfg.get('faceOnly'):pipeline('weave',who,paid=True)
    check_captures(d)

def studio(who,stage,adapter):
    d=SOURCES/who
    target=d/('hair/volume.glb' if stage=='hair' else stage+'.glb')
    if stage=='hair':
        from hair_reference import inspect_views, adopt_volume
        if target.is_file():
            adopt_volume(d)
            return True
        inspect_views(d)
    if target.is_file():return True
    args=['node','pipeline/studio.mjs',who,stage]
    if adapter:
        if os.getenv('THRUM_OFFLINE')=='1':raise ValueError('Studio submissions are disabled offline.')
        run(*args,adapter.resolve(),paid=True)
        return True
    print('Studio handoff in',d,flush=True)
    run(*args)
    print('Use the connected Studio account and save the default GLB to',target)
    if stage=='hair':
        print('Then repeat create with --hair-study or run thrum.py studio',who,'--stage hair to record it.')
    return False

def angles(who):
    from portrait_capture import local_atlas, is_photo
    d=SOURCES/who
    need(d,['target.glb','front.png'])
    pipeline('register',who,paid=True)
    pipeline('views',who)
    # First bake supplies the unmodified UV template and the initial comparator.
    if not (d/'scan/template.png').exists():
        pipeline('build',who,'--guide-only')
        pipeline('uv_capture',who)
    pipeline('views',who,'--generate',paid=True)
    pipeline('side_normals',who,paid=True)
    if local_atlas(recipe(d)):
        if not (d/'scan/directUV.png').exists():
            pipeline('registered_atlas',who,'--install')
    else:
        pipeline('uv_capture',who,'--generate',paid=True)
    if is_photo(recipe(d)):
        pipeline('fit_capture',who,'measure')
    check_captures(d)

def fit_capture(who,plan=False):
    d=SOURCES/who
    outputs=capture_set.fitted_outputs()
    missing=capture_set.missing_outputs(d)
    print(who, str(len(missing))+' of '+str(len(outputs)), 'additional image outputs missing (excluding retries)', flush=True)
    if plan:
        if missing:print('  '+'\n  '.join(missing))
        pending=[k for k in capture_set.FIT_INPUTS if not (d/k).is_file()]
        if pending:print('Before fitting, complete capture and angles for '+who+'. Missing inputs\n  '+'\n  '.join(pending))
        return
    need(d,capture_set.FIT_INPUTS)
    check_captures(d)
    if not missing and all((d/f).is_file() for f in capture_set.fit_files()):
        return check_captures(d,fitted=True)
    pipeline('fit_capture',who,'neutral','front','speech','teeth','oblique','profile','maps',paid=True)
    pipeline('oral_capture',who,paid=True)
    pipeline('oral_capture',who,'--fields',paid=True)
    pipeline('oral_capture',who,'--macro',paid=True)
    pipeline('bite_views',who,paid=True)
    pipeline('eye_capture',who,paid=True)
    pipeline('crown',who,paid=True)
    pipeline('pinna_capture',who,paid=True)
    check_captures(d,fitted=True)

def fit(who):
    d=SOURCES/who
    recipe(d)
    need(d,['concept.png','front.png','target.glb',*[k+'.points.json' for k in POINTS]])
    check_captures(d,fitted=True)
    pipeline('character_fit',who)

def rebuild(names,render=False,blender=True,hair=None):
    for who in names:
        d=SOURCES/who
        config=recipe(d)
        need(d,['concept.png','target.glb','front.png','mask.png','normal.png','closed.png',
                'compress.png','stretch.png','compress-normal.png','stretch-normal.png',
                *[k+'.points.json' for k in POINTS]])
        if not config.get('faceOnly'):need(d,['weave.png','hairmask.png'])
        if (d/'scan/directUV.png').exists():
            need(d,['scan/'+k+'.png' for k in ANGLES]+['scan/'+k+'-normal.png' for k in ANGLES[1:]])
        fitted=capture_set.full_started(d)
        if capture_set.compact(d):need(d,capture_set.compact_files())
        check_captures(d,fitted=fitted)
        if (d/'hair/scalp-mask.png').is_file() and (
                not (d/'hair.json').is_file() or json.loads((d/'hair.json').read_text()).get('growth',True)):
            from scalp_reference import preserve
            preserve(d,ROOT/'exports'/who/'face.glb')
    pipeline('build',*names,'--bake','--lods',0,1,2)
    if blender:
        pipeline('blender_master')
        pipeline('blender_faces',*names,'--report',ROOT/'exports/blender-check.json',*(['--render'] if render else []))

    if hair:
        pipeline('hair',*names,'--style',hair,*(['--no-blend'] if not blender else []),*(['--render'] if render else []))

def check_grooms(names,report):
    """Run on private candidates as well as local releases. A failed
    intersection or a loose pin stops promotion before the viewer changes."""
    groomed=[name for name in names if (WEB/name/'hair').is_dir() or
             (ROOT/'exports'/name/'hair').is_dir()]
    if not groomed:return
    pipeline('hair',*groomed,'--verify')
    for name in groomed:
        dest=report/'hair'/name
        authored=(ROOT/'exports'/name/'hair/hair.blend').is_file()
        run(PYTHON,'scripts/hair_intersections.py',name,'--strict','--fibres','--cubic',
            *(['--blender'] if authored else []),'--out',dest/'intersections.json')
        run(PYTHON,'scripts/hair_motion.py',name,'--strict','--fibres',
            '--out',dest/'animation.json')
        if (ROOT/'exports'/name/'hair/master.npz').is_file():
            run(PYTHON,'scripts/hair_outfit.py',name,'--variants','--out',dest/'outfit.json')
        if authored:
            run(PYTHON,'scripts/hair_blend_motion.py',name,'--strict','--cubic',
                '--out',dest/'blender-animation.json')


def verify(names,report,jobs=1):
    report.mkdir(exist_ok=True,parents=True)
    assets=[path for who in names for path in [ROOT/'exports'/who/'face.glb',*[WEB/who/f'lod{i}.glb' for i in range(3)]]]
    run('node','scripts/validate.mjs','--out',report/'gltf.json',*assets)
    run('node','--test','tests/studio.test.mjs','tests/performance.test.mjs','tests/portrait.test.mjs',
        'tests/hair.test.mjs','tests/build-guide.test.mjs','tests/beard.test.mjs')
    run(PYTHON,'-m','unittest','discover','-s','tests','-p','test_*.py')
    check_grooms(names,report)
    for who in names:
        if 'beard' in json.loads((WEB/who/'asset.json').read_text()):
            run(PYTHON,'scripts/check_beard.py',WEB/who,'--out',report/'beard'/who/'motion.json')
            run(PYTHON,'scripts/check_beard_runtime.py',WEB/who,'--out',report/'beard'/who/'viewer.json')
    def check_level(level):
        suffix='' if level==0 else f'-lod{level}'
        for test,options,file in [('check_surface',['--all'],'surface'),('check_margins',['--all'],'margins'),
                                  ('check_bite',['--all'],'contacts'),('occlusion',['--all'],'occlusion'),('check_jaw',[],'jaw'),
                                  ('check_eyes',['--step',17],'eye-coverage'),('check_vault',[],'vault')]:
            run(PYTHON,'scripts/'+test+'.py',*names,*options,'--lod',level,'--out',report/(file+suffix+'.json'))
    if jobs==1:
        for level in range(3):check_level(level)
    else:
        # All checks at a given level share one report suffix. Only
        # LOD0 publishes contact measurements back into the viewer.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(check_level,range(3)))
    run(PYTHON,'scripts/audit.py',*names,'--out',report/'asset-audit.json')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='cmd',required=True)
    p=subs.add_parser('init',help='Stage a single concept locally without network work')
    p.add_argument('name',type=identifier)
    p.add_argument('image',type=Path)
    p.add_argument('--recipe',type=Path,default=ROOT/'templates/recipe.json')
    p.add_argument('--photographic',action='store_true',help='Use photographic capture prompts and preserve masked portrait pigment in a fitted bake')
    from hair_config import STYLES
    p=subs.add_parser('hair-review',help='Compare the local viewer groom with the portrait and registered hair views')
    p.add_argument('names',type=identifier,nargs='+')
    p.add_argument('--url',default='http://127.0.0.1:5189/')
    p.add_argument('--out',type=Path,default=ROOT/'.cache/hair-review')
    p=subs.add_parser('hair-roots',help='Render fitted scalp views and inspect the growth boundary')
    p.add_argument('names',type=identifier,nargs='+')
    p.add_argument('--capture',action='store_true',help='Submit a missing 4K close-cut study (paid)')
    p.add_argument('--mask',action='store_true',help='Include a 4K segmentation of that study (paid with --capture)')
    p=subs.add_parser('hair-views',help='Prepare isolated hair views for Studio')
    p.add_argument('names',type=identifier,nargs='+')
    p.add_argument('--capture',action='store_true',help='Submit missing turnaround and requested map images (paid)')
    p.add_argument('--adopt-volume',action='store_true',help='Record a manually saved Studio hair GLB with the current views')
    p.add_argument('--maps',nargs='+',choices=['face','west','back','east'],help='Add two 2K hair maps per view')
    p=subs.add_parser('hair',help='Build editable and real-time hair on existing portraits offline')
    p.add_argument('names',type=identifier,nargs='+')
    p.add_argument('--style',choices=STYLES,help='Override the style in sources/<id>/hair.json')
    p.add_argument('--config',type=Path,help='Use another JSON hair recipe')
    p.add_argument('--from-blend',type=Path,help='Read sculpted guides from a separate artist copy')
    p.add_argument('--render',action='store_true',help='Render a Cycles portrait')
    p.add_argument('--no-blend',action='store_true',help='Build only the guides and viewer GLBs')
    g=p.add_mutually_exclusive_group()
    g.add_argument('--plan',action='store_true',help='Inspect effective recipes and missing prerequisites')
    g.add_argument('--verify',action='store_true',help='Check the last groom against its sources, head and published levels')
    g.add_argument('--refit',action='store_true',help='Fit the existing master groom to a new outfit')
    g.add_argument('--variants',action='store_true',help='Build alternate web hairstyles locally, preserving the published groom')
    p=subs.add_parser('retry',help='Preview the dependency cost of replacing one fitted observation offline')
    p.add_argument('name',type=identifier)
    p.add_argument('file',help='For example performance/full.png')
    p.add_argument('--stage',type=identifier,metavar='NEW_ID',help='Save a separate candidate with the affected captures omitted')
    p=subs.add_parser('review',help='Prepare camera, performance, evidence and geometry checks offline')
    p.add_argument('names',type=identifier,nargs='+')
    p.add_argument('--url',help='Optional local viewer URL for matched WebGL renders')
    p.add_argument('--checks',type=Path,help='Directory written by verify')
    p.add_argument('--decision',type=Path,help='Attach a review decision tied to the input hashes')
    for cmd,help in [('status','Inspect local captures and builds'),
                     ('capture','Generate missing Nano Banana 3 foundation images (paid)'),
                     ('angles','Use the target sculpt to generate registered cameras, normals and UV (paid)'),
                     ('studio','Print a Studio handoff or submit it through a connected adapter (paid)'),
                     ('fit-capture','Collect the additional character fitting images and fields (paid unless --plan)'),
                     ('fit','Solve an editable identity and neutral fit from local observations offline'),
                     ('rebuild','Rebake from cached captures, create GLBs and Blender projects offline'),
                     ('verify','Run local geometry, animation and format validation'),
                     ('create','Run the capture sequence and build, resuming from disk (paid)')]:
        p=subs.add_parser(cmd,help=help)
        p.add_argument('names',type=identifier,nargs='*' if cmd in ['status','rebuild','verify','create'] else '+',
                       default=[] if cmd=='create' else list(NAMES))
        if cmd in ['studio','create']:p.add_argument('--adapter',type=Path,help='Trusted ESM module exporting an authenticated MCP callTool')
        if cmd=='studio':p.add_argument('--stage',choices=['target','retexture','hair'],default='target')
        if cmd=='fit-capture':p.add_argument('--plan',action='store_true',help='List missing captures without making any requests')
        if cmd=='create':
            p.add_argument('--manifest',type=Path,help='Batch JSON with subjects containing id and optional image and recipe paths, relative to the manifest')
            p.add_argument('--max-images',type=int,help='Stop before submitting if the plan requires more image outputs (excludes retries)')
            p.add_argument('--max-studio-jobs',type=int,help='Stop before submitting if the plan requires more Studio jobs (excludes retries)')
            p.add_argument('--photographic',action='store_true',help='Use the photographic profile on new subjects. Includes a concept mask and a local UV bake')
            p.add_argument('--image',type=Path,help='Start from one concept, or confirm the portrait on a resumed run')
            p.add_argument('--recipe',type=Path,help='Optional initial recipe for a single new subject')
            p.add_argument('--plan',action='store_true',help='Print the complete request inventory as JSON without writing or calling providers')
            p.add_argument('--offline',action='store_true',help='Require all observations locally, without running any provider stage')
            p.add_argument('--capture-only',action='store_true',help='Stop after validating source captures. Does not rebuild or publish.')
            p.add_argument('--jobs',type=int,choices=(1,2,3),default=1,help='Concurrent LOD checks')
            g=p.add_mutually_exclusive_group()
            g.add_argument('--skip-retexture',dest='skip_retexture',action='store_true',help='Omit the optional second Studio job')
            g.add_argument('--retexture',dest='skip_retexture',action='store_false',help='Enable the optional second Studio job after skipping it')
            g=p.add_mutually_exclusive_group()
            g.add_argument('--fitted',action='store_true',help=f'Request the additional neutral, expression and oral studies ({len(capture_set.fitted_outputs())} images before retries)')
            g.add_argument('--basic',dest='fitted',action='store_false',help='Use only the foundation studies. Photographic subjects get a compact fit with a shared motion template')
            p.set_defaults(fitted=None,skip_retexture=None)
        if cmd=='create':
            p.add_argument('--hair-mask',action='store_true',help='Request one Nano Banana hair mask if missing (paid)')
            h=p.add_mutually_exclusive_group()
            h.add_argument('--hair-study-rgb',dest='hair_study',action='store_const',const='rgb',
                           help='Request the turnaround and Studio volume without depth and normal estimates (paid)')
            h.add_argument('--hair-study',action='store_true',help='Request missing hair views, normal/depth maps and Studio volume (paid)')
            p.set_defaults(hair_study=False)
            p.add_argument('--hair-roots',action='store_true',help='Request a close-cut sheet and mask on the built head (two 4K outputs, paid)')
        if cmd in ['rebuild','create']:
            p.add_argument('--hair',choices=('recipe',*STYLES),help='Build hair after the face. recipe reads sources/<id>/hair.json')
            p.add_argument('--render',action='store_true',help='Also render headless Cycles previews')
            p.add_argument('--no-blend',action='store_true',help='Skip editable Blender files')
        if cmd=='verify':
            p.add_argument('--out',type=Path,default=ROOT/'exports/checks')
            p.add_argument('--jobs',type=int,choices=(1,2,3),default=1,
                           help='Run checks for separate detail levels concurrently')
    o=parser.parse_args()
    if o.cmd=='hair-review':
        return run(PYTHON,'scripts/hair_review.py',*o.names,'--url',o.url,'--out',o.out.resolve())
    if o.cmd=='hair-roots':
        return pipeline('hair_growth',*o.names,*(['--capture'] if o.capture else []),
                        *(['--mask'] if o.mask else []),paid=o.capture)
    if o.cmd=='hair-views':
        return pipeline('hair_reference',*o.names,*(['--capture'] if o.capture else []),
                        *(['--adopt-volume'] if o.adopt_volume else []),
                        *(['--maps',*o.maps] if o.maps else []),paid=o.capture)
    if o.cmd=='hair':
        from hair import config,saved_config
        names=capture_set.roster(o.names)
        if o.verify or o.variants:
            action='--verify' if o.verify else '--variants'
            if o.style or o.config or o.from_blend or o.render or o.no_blend:
                raise ValueError('Use '+action+' by itself on an existing groom.')
            return pipeline('hair',*names,action)
        if o.refit and (o.from_blend or o.config or o.style):
            raise ValueError('Refit uses the existing master and recipe')
        if o.from_blend and len(names)!=1:raise ValueError('Choose a single portrait with --from-blend')
        if o.render and o.no_blend:raise ValueError('Remove --no-blend to render hair')
        plans=[]
        for name in names:
            d=SOURCES/name
            needed=[d/f for f in ('concept.png','concept.points.json','target.glb','sculpt.points.json')]
            needed.extend([ROOT/'exports'/name/f for f in ('face.glb','face.json')])
            needed.extend([WEB/name/f for f in ('asset.json','lod0.glb','lod1.glb','lod2.glb')])
            cfg=saved_config(name) if o.refit else config(d,o.style,o.config)
            if cfg['growth']:
                from hair_growth import required as scalp_files
                needed.extend(scalp_files(d))
            if cfg['volume']:
                from hair_reference import required
                needed.extend(required(d,cfg['maps']))
            plans.append(dict(subject=name,recipe=cfg,mask=(d/'hairmask.png').is_file(),
                              missing=[str(f.relative_to(ROOT)) for f in needed if not f.is_file()]))
        if o.plan:
            print(json.dumps(dict(subjects=plans,imageOutputs=0,studioJobs=0),indent=2))
            return
        if any(p['missing'] for p in plans):raise ValueError('Missing face or hair assets. Inspect hair --plan for the exact files.')
        return pipeline('hair',*names,*(['--refit'] if o.refit else []),*(['--style',o.style] if o.style else []),
            *(['--config',o.config.resolve()] if o.config else []),
            *(['--from-blend',o.from_blend.resolve()] if o.from_blend else []),
            *(['--render'] if o.render else []),*(['--no-blend'] if o.no_blend else []))
    if o.cmd=='init':return init(o)
    if o.cmd=='create':
        from workflow import create
        return create(sys.modules[__name__],o)
    if o.cmd=='retry':
        from retry import plan,stage
        d=SOURCES/o.name
        if not (d/'recipe.json').is_file():raise ValueError('Unknown subject '+o.name)
        record=stage(d,o.file,o.stage) if o.stage else plan(d,o.file)
        print(json.dumps(record,indent=2))
        if o.stage:print('Staged',o.stage,'offline. Preview remaining requests with thrum.py fit-capture',o.stage,'--plan')
        return
    if o.cmd=='review':
        from review import review
        if o.decision and len(o.names)!=1:raise ValueError('A decision must name exactly one subject.')
        reports=[review(SOURCES/who,o.url,o.checks,o.decision) for who in o.names]
        if any(r['state']=='blocked' for r in reports):raise SystemExit(2)
        return
    if o.cmd=='rebuild':return rebuild(o.names,o.render,not o.no_blend,o.hair)
    if o.cmd=='verify':return verify(o.names,o.out.resolve(),o.jobs)
    for who in o.names:
        if o.cmd=='status':status(who)
        elif o.cmd=='capture':capture(who)
        elif o.cmd=='fit-capture':fit_capture(who,o.plan)
        elif o.cmd=='fit':fit(who)
        elif o.cmd=='angles':angles(who)
        elif o.cmd=='studio':studio(who,o.stage,o.adapter)

if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError) as error:raise SystemExit(str(error))
    except subprocess.CalledProcessError as error:raise SystemExit(error.returncode)
