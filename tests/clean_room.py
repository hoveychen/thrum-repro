"""Replay a registered capture under a new ID with the stock recipe only.

Deliberately omit the original body recipe, editor marks, overrides, maps,
identity, caches, posed rig and viewer data. This tests deterministic fitting
on cached observations. It does not evaluate generalisation to an unseen face.
"""
import argparse,hashlib,json,shutil,tempfile,os,sys,subprocess
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import originals,digest,bundled_roster,roster,BASE_ANGLES,BASE_NORMALS,compact
from hair_config import OPTIONS


def copy(work,paths):
    for f in paths:
        path=work/f.relative_to(ROOT)
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,path)


def setup(work):
    for part in ('pipeline','scripts','templates','tests'):
        shutil.copytree(ROOT/part,work/part,ignore=shutil.ignore_patterns('__pycache__','*.blend','*.blend1'))
    copy(work,[ROOT/f for f in ('package.json','thrum.py','web/index.html','web/public/mark.svg')])
    copy(work,[f for f in (ROOT/'web').iterdir() if f.suffix in ('.js','.css')])
    (work/'node_modules').symlink_to(ROOT/'node_modules',target_is_directory=True)


def run(work,*cmd):
    env={'PATH':os.environ['PATH'],'HOME':str(work),'TMPDIR':str(work),'THRUM_OFFLINE':'1','LANG':'en_US.UTF-8'}
    subprocess.run([sys.executable,*map(str,cmd)],cwd=work,env=env,check=True)


def observations(work,ref,subject,basic=False):
    sparse=not basic and compact(ref)
    run(work,'thrum.py','init',subject,ref/'concept.png',*(['--photographic'] if sparse else []))
    d=work/'sources'/subject
    with Image.open(d/'concept.png') as incoming,Image.open(ref/'concept.png') as captured:
        if not np.array_equal(incoming.convert('RGB'),captured.convert('RGB')):
            raise ValueError('Concept pixels changed')
    # Preserve the exact PNG bytes used in the receipts, after comparing pixels.
    for stem in ('concept','front','views','closed','compress','stretch','normal','compress-normal',
                 'stretch-normal','mask','depth','mouth-study','mouth-mask','stroma'):
        for ext in ('.png','.json'):
            f=ref/(stem+ext)
            if f.exists():shutil.copyfile(f,d/f.name)
    for k in ('concept','front','compress','stretch','closed','sculpt'):
        shutil.copyfile(ref/(k+'.points.json'),d/(k+'.points.json'))
    for k in ('target.glb','retexture.glb','face.jpg','east.jpg','west.jpg','back.jpg','mouth-study-input.png'):
        if basic and k=='retexture.glb':continue
        if (ref/k).is_file():shutil.copyfile(ref/k,d/k)
    def base_views():
        for key in BASE_ANGLES:yield ref/'scan'/f'target-{key}.jpg'
        for key in (*BASE_ANGLES,*BASE_NORMALS):
            image=ref/'scan'/f'{key}.png'
            yield image
            if image.with_suffix('.json').is_file():yield image.with_suffix('.json')
    for f in base_views() if basic or sparse else originals(ref):
        if f.name=='overrides.json':continue
        path=d/f.relative_to(ref)
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,path)
    if sparse:
        for key in BASE_ANGLES:
            points=ref/'scan'/(key+'.points.json')
            if points.is_file():shutil.copyfile(points,d/'scan'/points.name)
        for file in ('hairmask.png','hairmask.json'):
            if (ref/file).is_file():shutil.copyfile(ref/file,d/file)
    if (basic or sparse) and (ref/'scan/cameras.json').is_file():
        # Preserve acquisition scale and only the entries for the six guides
        # that a basic capture writes. Fitted obliques must not leak into it.
        cameras=json.loads((ref/'scan/cameras.json').read_text())
        cameras['views']={k:v for k,v in cameras['views'].items() if k in BASE_ANGLES}
        (d/'scan/cameras.json').write_text(json.dumps(cameras,indent=2)+'\n')
    for k in ('directUV.png','directUV.json','template.png','original.jpg',
              'face.jpg','west.jpg','east.jpg','back.jpg','obliqueLeft.jpg','obliqueRight.jpg'):
        if (ref/'scan'/k).is_file():shutil.copyfile(ref/'scan'/k,d/'scan'/k)
    for f in ('identity.json','neutral-fit.json','compact-fit.json','compact-neutral.json','maps','overrides.json'):
        if (d/f).exists():raise ValueError('Prior fit leaked '+f)
    cfg=json.loads((d/'recipe.json').read_text())
    if sparse and cfg.pop('captureProfile',None)!='photographic':raise ValueError('Wrong capture profile')
    cfg['name']=json.loads((work/'templates/recipe.json').read_text())['name']
    if cfg!=json.loads((work/'templates/recipe.json').read_text()):raise ValueError('Recipe differs')
    return d


def create(work,ref,subject,basic=False,hair=None,jobs=1,scalp=False,rgb=False):
    """Exercise the ordinary staging, checks, promotion and published guide."""
    d=observations(work,ref,subject,basic)
    flags=['--basic','--skip-retexture'] if basic else ['--basic' if compact(d) else '--fitted']
    if not basic and not (d/'retexture.glb').exists():flags+=['--skip-retexture']
    if hair=='reference':
        # Only the original observations may cross this boundary. In particular
        # leave the original hair profile, brush edits and solved guides behind.
        from hair_reference import validate
        paths=validate(ref,maps=not rgb)
        if scalp:
            from hair_growth import validate as validate_growth
            paths.extend(validate_growth(ref))
        (d/'hair').mkdir(exist_ok=True)
        for path in paths:
            shutil.copyfile(path,d/path.relative_to(ref))
        if (d/'hair.json').exists():raise ValueError('Prior hair settings leaked')
        flags+=['--hair','recipe','--hair-study-rgb' if rgb else '--hair-study']
        if scalp:flags+=['--hair-roots']
    elif hair:flags+=['--hair',hair]
    run(work,'thrum.py','create',subject,'--offline','--no-blend','--jobs',jobs,*flags)
    read=lambda p:json.loads(p.read_text())
    release=read(work/'exports'/subject/'published.json')
    public=work/'web/public/characters'
    card=next(c for c in read(public/'catalog.json') if c['id']==subject)
    plan=read(work/'exports'/subject/'run.json')['plan']
    keys=[s['id'] for s in card['pipeline']['steps']]
    if keys!=['init',*[s['stage'] for s in plan['stages']]]:raise ValueError('Walkthrough differs from the planned build')
    if plan['imageOutputs'] or plan['studioStages']:raise ValueError('Offline run requested captures')
    if bool(card.get('fitting'))==basic:raise ValueError('Wrong fitting mode')
    hair_info={}
    if hair=='reference':
        from hair_config import settings
        entry=read(work/'exports'/subject/'hair/hair.json')
        expected=settings(dict(style='reference',volume=True,maps=not rgb,growth=scalp))
        profile=card['hair']
        if entry['recipe']!=expected or profile['method']!='multiview' or profile['style']!=hair:
            raise ValueError('Stock multiview recipe changed')
        studies=set(profile['studies'])
        if not {'hair-views','hair-volume','hair-flow','hair-cards'}<=studies:
            raise ValueError('Missing reference evidence')
        maps={'hair-normal','hair-depth'}
        if studies&maps!=(set() if rgb else maps):
            raise ValueError('Unexpected map studies')
        if rgb and any((d/'hair').glob('*-normal.*')):raise ValueError('Dense capture leaked into RGB trial')
        if ('hair-mask' in studies)!=scalp:raise ValueError('Unexpected scalp evidence')
        hair_info=dict(anchors=profile['anchors'],observed=profile['strands']['observed'],
                       strandSHA256=profile['strands']['sha256'],scalp=scalp,
                       recipe=expected,checks=entry['checks'],studies=sorted(studies))
    elif hair:
        if card['hair']['style']!=hair or set(card['hair']['studies'])!={'hair-cards'}:
            raise ValueError('Unexpected hair recipe or observation')
    elif 'hair' in card:raise ValueError('Unexpected groom')
    return dict(conceptHash=digest(ref/'concept.png'),recipeHash=digest(work/'templates/recipe.json'),
                id=subject,faceChannels=release['channels'],triangles=release['triangles'],
                fitting=card['fitting'],style=hair,stages=keys,review=release.get('review'),
                fullVerification=True,offline=True,**({'hair':hair_info} if hair_info else {}))


def solve(work,ref,subject,verify=False,jobs=1):
    d=observations(work,ref,subject)
    run(work,'thrum.py','rebuild',subject,'--no-blend')
    sparse=compact(d)
    spec=json.loads((d/('compact-fit.json' if sparse else 'identity.json')).read_text())
    if spec['subject']!=subject or len(spec['expressions'])!=(4 if sparse else 19):raise ValueError('Incomplete fresh solve')
    if sparse and len(spec.get('inferred',[]))!=15:raise ValueError('Incomplete motion estimates')
    if verify:run(work,'thrum.py','verify',subject,'--out',work/'exports'/subject/'checks','--jobs',jobs)
    else:
        run(work,'scripts/audit.py',subject)
        glbs=[work/'exports'/subject/'face.glb',*sorted((work/'web/public/characters'/subject).glob('lod*.glb'))]
        subprocess.run(['node','scripts/validate.mjs',*glbs],check=True,cwd=work)
    file=work/'exports'/subject/'checks/asset-audit.json' if verify else work/'.cache/asset-audit.json'
    summary=json.loads(file.read_text())[subject]
    index=json.loads((work/'web/public/characters'/subject/'fitting/index.json').read_text())
    return dict(conceptHash=digest(ref/'concept.png'),recipeHash=digest(work/'templates/recipe.json'),
                fittedExpressions=len(spec['expressions']),fittedVertices=len(json.loads((d/('compact-neutral.json' if sparse else 'neutral-fit.json')).read_text())['vertices']),
                triangles=[s['triangles'] for s in summary['levels']],faceChannels=summary['portrait']['channels'],
                fittedCrosscheck=index.get('crosscheck'),fullVerification=verify)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources',nargs='*',default=list(bundled_roster(ROOT)))
    parser.add_argument('--url',help='Also exercise every renamed portrait in the running local viewer')
    parser.add_argument('--keep',action='store_true',help='Retain isolated work directory under .cache for local review')
    parser.add_argument('--verify',action='store_true',help='Also run full glTF, contact and animation validation')
    parser.add_argument('--create',action='store_true',help='Exercise the full staged offline create command and check the guide')
    parser.add_argument('--basic',action='store_true',help='Use only the basic capture set, omitting retexture and the fitted pass. Implies --create')
    parser.add_argument('--hair',choices=OPTIONS,help='Use a local preset or solve a reference from saved observations and stock hair settings. Implies --create')
    parser.add_argument('--hair-roots',action='store_true',help='Include saved scalp observations for an identical fitted head')
    parser.add_argument('--hair-study-rgb',action='store_true',help='With --hair reference omit all dense hair observations')
    parser.add_argument('--jobs',type=int,choices=(1,2,3),default=1,help='Concurrent LOD checks with --verify')
    parser.add_argument('--out',type=Path,default=ROOT/'exports/checks/clean-room.json')
    o=parser.parse_args()
    if o.hair_study_rgb and o.hair!='reference':
        parser.error('--hair-study-rgb needs --hair reference')
    if o.hair_roots and (o.hair!='reference' or o.basic):
        parser.error('--hair-roots needs --hair reference and a fitted head')
    staged=o.create or o.basic or o.hair
    (ROOT/'.cache').mkdir(exist_ok=True)
    work=Path(tempfile.mkdtemp(dir=ROOT/'.cache',prefix='clean-room-'))
    print(work,flush=True)
    try:
        setup(work)
        report={}
        for i,k in enumerate(roster(o.sources)):
            subject=f'portrait{i+1}'
            if staged:
                report[k]=create(work,ROOT/'sources'/k,subject,o.basic,o.hair,o.jobs,o.hair_roots,o.hair_study_rgb)
                print(k,subject,len(report[k]['stages']),'build stages',flush=True)
            else:
                report[k]=solve(work,ROOT/'sources'/k,subject,o.verify,o.jobs)
                print(k,subject,report[k]['fittedVertices'],'fitted vertices,',report[k]['faceChannels'],'controls',flush=True)
        if o.url:
            from urllib.parse import urlparse
            if urlparse(o.url).hostname not in ('127.0.0.1','localhost','::1'):raise ValueError('Local viewer required')
            dest=o.out.parent/(o.out.stem+'-viewer')
            run(work,'scripts/check_cast.py','--url',o.url,'--assets',work/'web/public/characters',
                '--out',dest.resolve(),*([] if o.basic else ['--require-fit']))
            results=json.loads((dest/'cast.json').read_text())
            verified={v['id'] for v in results['cast'] if bool(v.get('fitting'))!=o.basic}
            expected={f'portrait{j+1}' for j in range(len(o.sources))}
            if verified!=expected or results['errors']:raise ValueError('Fresh viewer failed')
            if staged:
                run(work,'scripts/check_pipeline.py','--url',o.url,'--characters',work/'web/public/characters',
                    '--out',dest.resolve()/'pipeline')
            for j,r in enumerate(report.values()):r['viewerVerified']=f'portrait{j+1}'
        o.out.parent.mkdir(exist_ok=True,parents=True)
        o.out.write_text(json.dumps(report,indent=2)+'\n')
        print('Stock recipe clean replay passed',flush=True)
    finally:
        if not o.keep:shutil.rmtree(work)
if __name__=='__main__':main()
