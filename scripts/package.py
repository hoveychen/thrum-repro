"""Write portable, allowlisted archives. No personal Studio IDs or local credentials."""
import argparse,hashlib,json,re,zipfile,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import validate,SHOWCASE,public_receipt,bundled_roster,roster,compact,compact_files
from retry import inputs
OUT=ROOT/'exports'
CAST=bundled_roster(ROOT)
ARCHIVES=('tools','replay','faces','viewer')
# Historical exploratory sheets assume two original IDs and fixed crops.
# Their replacements use the calibrated camera and requested roster.
STUDIES={'captures.py','dental_plates.py','expressions.py','eye_plates.py','outlines.py','smile_compare.py'}
HIDDEN=re.compile(rb'(?:AIza[0-9A-Za-z_-]{30,}|[?&](?:X-Goog-Signature|Signature|X-Amz-Credential|access_token)=|Bearer [A-Za-z0-9_-]{16,})',re.I)
def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def published_checks(root,name,record):
    """Only distribute checks for the exact build in the faces archive."""
    from review import checks
    head=root/'web/public/characters'/name
    folder=root/'exports'/name/'checks'
    if record.get('subject')!=name:
        raise ValueError('Different publication for '+name)
    if not record.get('review'):return []
    audit=json.loads((folder/'asset-audit.json').read_text())
    if set(audit)!={name}:raise ValueError('Unexpected asset audit roster for '+name)
    entries=[audit[name]['portrait'],*audit[name]['levels']]
    sources=[root/'exports'/name/'face.glb',*(head/f'lod{i}.glb' for i in range(3))]
    for entry,path in zip(entries,sources,strict=True):
        if (entry['filename']!=path.relative_to(root).as_posix() or
                entry['sha256']!=record['models'][path.name] or sha(path.read_bytes())!=entry['sha256']):
            raise ValueError('Outdated asset audit for '+name)
    gltf=json.loads((folder/'gltf.json').read_text())
    if set(gltf)!={r['filename'] for r in entries} or any(v['numErrors'] for v in gltf.values()):
        raise ValueError('Missing or unsuccessful glTF validation for '+name)
    reports=checks(root/'sources'/name,folder,head,lambda *_:None)
    if len(reports)!=18 or any(r['state']!='pass' for r in reports.values()):
        raise ValueError('Stale or failed geometry checks for '+name)
    files=['asset-audit','gltf',*reports]
    if 'face.blend' in record['authoring']:
        blender=json.loads((folder/'blender.json').read_text())
        if set(blender)!={name} or not blender[name].get('packed'):
            raise ValueError('Missing Blender round trip for '+name)
        files.append('blender')
    return [folder/(key+'.json') for key in files]

def select(kind,subjects=None):
    if kind not in ARCHIVES:raise ValueError(kind)
    cast=roster(CAST if subjects is None else subjects)
    files={}
    if kind!='tools':files['subjects.json']=(json.dumps({'subjects':cast},indent=2)+'\n').encode()
    def add(src,name=None,replace=None):
        path=ROOT/src
        if not path.is_file() or path.is_symlink():raise ValueError(src)
        key=name or path.relative_to(ROOT).as_posix()
        if key in files:raise ValueError('Two files target '+key)
        if path.name.startswith('.') and path.name not in ('.env.example','.gitignore'):raise ValueError(key)
        if '..' in Path(key).parts or Path(key).is_absolute():raise ValueError(key)
        files[key]=replace if replace is not None else path
    def tree(folder,ext,preview=None):
        for path in sorted((ROOT/folder).rglob('*')):
            if folder=='scripts' and path.name in STUDIES:continue
            if path.is_file() and path.suffix in ext and not path.name.startswith('.'):
                if not any(k in path.parts for k in ('__pycache__','.cache','node_modules')):
                    add(path,preview(path) if preview else None)
    for k in ('LICENSE','templates/LICENSE.ASSETS.md','docs/provenance.md','web/public/THIRD_PARTY.txt'):
        add(k)
    if kind=='viewer':
        site=ROOT/'web/dist'
        if not (site/'characters/catalog.json').exists():raise ValueError('Run npm run build first')
        catalog=json.loads((site/'characters/catalog.json').read_text())
        available={item['id']:item for item in catalog}
        missing=set(cast)-available.keys()
        if missing:raise ValueError('Rebuild the viewer for '+', '.join(sorted(missing)))
        selection=[available[name] for name in cast]
        files['characters/catalog.json']=(json.dumps(selection,indent=2,ensure_ascii=False)+'\n').encode()
        accessories=set()
        for name in cast:
            d=site/'characters'/name
            for file in ('asset.json','lod0.glb'):
                if not (d/file).is_file():raise ValueError(f'Incomplete viewer subject {name} missing {file}')
            hair=available[name].get('hair')
            if hair:
                from hair_config import STYLES
                heads=[sha((d/f'lod{i}.glb').read_bytes()) for i in range(3)]
                for style,profile in [(None,hair),*hair.get('variants',{}).items()]:
                    if style and (style not in STYLES or style!=profile['style']):
                        raise ValueError('Unexpected hair variant for '+name)
                    folder=d/'hair' if not style else d/'hair-styles'/style
                    if heads[0]!=profile['head'] or (profile.get('heads') and heads!=profile['heads']):
                        raise ValueError('Viewer groom and head differ for '+name)
                    from studies import hair_card
                    manifest=folder/'manifest.json'
                    summary=hair_card(json.loads(manifest.read_text()))
                    if summary!={k:v for k,v in profile.items() if k!='variants'}:
                        raise ValueError('Stale groom metadata '+name)
                    accessories.add(manifest)
                    from hair_strands import verify_files
                    accessories.update(verify_files(folder,profile))
                    if 'studies' in profile:
                        from hair_plates import verify as verify_plates
                        accessories.update(verify_plates(folder,profile['studies']))
                    for i in range(3):
                        file=f'lod{i}.glb'
                        if sha((folder/file).read_bytes())!=profile['resources'][file]:
                            raise ValueError('Stale hair level '+name+'/'+file)
                        accessories.add(folder/file)
        for f in site.rglob('*'):
            if not f.is_file() or f.name.startswith('.'):continue
            local=f.relative_to(site)
            if local.parts[0]=='characters' and (len(local.parts)<3 or local.parts[1] not in cast):continue
            if local.parts[0]=='characters' and local.parts[2] in ('hair','hair-styles') and f not in accessories:continue
            if f.suffix not in ('.html','.css','.js','.svg','.png','.jpg','.glb','.json','.txt') and f not in accessories:continue
            add(f,local.as_posix())
        files['START.md']=b"""# Thrum viewer

Extract the archive. From this folder, run the following command and open
http://127.0.0.1:5189/ in a WebGL 2 browser. Choose another port if it is in use.

    python3 -m http.server 5189 --bind 127.0.0.1

Published hair opens automatically. Use Inspect > Hair for style, wind,
inertia, length and the optional close-up fibres. Use Left ear, Right ear,
Crown and Roots to inspect attachments. Choose Full detail at either lower
level to load the highest detail head with individual fibres. Look under
Making of > Hair to compare the scalp fit, cards and original groom.
Drag to orbit. Press O for the turntable, S to compare texture sources,
W to toggle creases and L to rotate the light. The navigation and controls
also work with a pointer. Use Fit to compare references or another rig.\nOpen Making of for the capture and bake evidence. Serve from a site root.
"""
        return files
    add('docs/faces.md')
    add('docs/hair.md')
    if kind=='faces':
        for name in cast:
            folder='exports/'+name+'/'
            meta=json.loads((ROOT/folder/'face.json').read_text())
            extra=[meta[k]['file'] for k in ('strainAtlas','orbitalAtlas') if k in meta]
            if 'lipAtlas' in meta:extra.extend(meta['lipAtlas'][k] for k in ('albedo','normal'))
            publication=ROOT/folder/'published.json'
            record=json.loads(publication.read_text()) if publication.is_file() else {}
            if record and record['models']['face.glb']!=sha((ROOT/folder/'face.glb').read_bytes()):
                raise ValueError(f'Portable head for {name} has changed since create. Verify it and run create --offline again.')
            if record:
                add(folder+'published.json')
                for path in published_checks(ROOT,name,record):add(path)
            for file in ('face.glb','face.json','wrinkles.png','blink.png',*extra):
                if file!=Path(file).name:raise ValueError('Unexpected asset name')
                if record and file!='face.glb' and record['surfaces'].get(file)!=sha((ROOT/folder/file).read_bytes()):
                    raise ValueError(f'Portable surface for {name} has changed since create. Run create --offline again.')
                add(folder+file)
            for file in ('face.blend','preview.png'):
                path=ROOT/folder/file
                if record:
                    if file not in record['authoring']:continue
                    if not path.is_file() or sha(path.read_bytes())!=record['authoring'][file]:
                        raise ValueError('Stale authoring output '+name+'/'+file)
                if path.is_file():add(folder+file)
            runtime=ROOT/'web/public/characters'/name/'hair'
            if (runtime/'manifest.json').is_file():
                from hair import verify
                from hair_config import STYLES
                primary=json.loads((runtime/'manifest.json').read_text())
                for style in (None,*STYLES):
                    if style==primary['style']:continue
                    rel=Path('hair-styles')/style if style else Path('hair')
                    target=runtime.parent/rel
                    if not (target/'manifest.json').is_file():continue
                    groom=verify(name,style)
                    add(Path(folder)/rel/'hair.json')
                    for file in groom['files']:add(Path(folder)/rel/file)
                    for file in ('manifest.json','lod0.glb','lod1.glb','lod2.glb'):add(target/file)
                    from hair_strands import verify_files
                    for file in verify_files(target,groom['runtime']):add(file)
                    from hair_plates import verify as verify_plates
                    for image in verify_plates(target,groom['runtime'].get('studies',{})):add(image)
        for file in ('materials.js','cornea.js','performance.js','oral.js','ocular.js','lash.js','poses.js','studio.js','assets.js','hair.js','strands.js'):
            add('web/'+file)
        for file in ('package.json','package-lock.json'):add(file)
        files['START.md']=b"""# Thrum faces

When included, open exports/<subject>/face.blend in Blender 5.3.
Open exports/<subject>/hair/hair.blend for the same head with editable
guides. Each reviewed publication includes its matching validation
reports in exports/<subject>/checks. The web/public/characters/<subject>/hair GLBs are
accessories in Head bone space. See docs/hair.md for the binding.
Use face.glb for interchange. Each showcase portrait includes twelve animation clips.
Keep face.json and its companion image maps with the portrait to implement
the skin response. See docs/faces.md for the shader contract. The modules
under web/ are reference code. The complete viewer is distributed
separately. See docs/provenance.md for rights and source information.
"""
        return files
    for name in ('thrum.py','.env.example','.gitignore','package.json','package-lock.json','requirements.txt','docs/build.md','docs/verification.md','docs/photographic.md','examples/photographic.json','web/index.html','web/public/mark.svg'):
        add(name)
    if kind=='replay':
        files['examples/replay.json']=(json.dumps({'subjects':[{'id':k} for k in cast]},indent=2)+'\n').encode()
    for skill in ('thrum-face-review','thrum-hair-review'):
        for file in ('SKILL.md','agents/openai.yaml'):
            add('.agents/skills/'+skill+'/'+file)
    for path in (ROOT/'web').iterdir():
        if path.suffix in ('.js','.css'):add(path)
    for folder in ('pipeline','scripts','tests'):
        tree(folder,('.py','.cpp','.mjs','.json'))
    add('scripts/rebuild.html')
    root=ROOT/'templates'
    for p in root.rglob('*'):
        if p.name=='LICENSE.ASSETS.md':continue
        if p.is_file() and p.suffix in ('.json','.obj','.mhw','.gz','.mhmat','.mhclo','.thumb','.target','.png','.blend'):add(p)
    # These kits do not include the local hair review gallery.
    readme=(ROOT/'README.md').read_text()
    readme=re.sub(r' See the \[hair review\]\(proof/58-hair/README.md\)[^.]*\.', '',readme)
    review=(ROOT/'docs/verification.md').read_text()
    files['docs/verification.md']=re.sub(r' The \[example review\]\(../proof/58-hair/README.md\)[^.]*\.', '',review).encode()
    if kind=='tools':
        readme=re.sub(r'^!\[.*\]\(proof/.+\)$','This archive contains the reusable tools and template. Use the build guide to start a new subject.',readme,flags=re.M)
        files['docs/faces.md']=re.sub(r'^!\[.*\]\(\.\./proof/.+\)$','', (ROOT/'docs/faces.md').read_text(),flags=re.M).encode()
        files['README.md']=readme.encode()
        return files
    files['README.md']=readme.replace('## Inspect the characters','**Replay archive** — Complete the local rebuild in this guide before opening the viewer.\n\n## Inspect the characters').encode()
    for name in cast:
        d=ROOT/'sources'/name
        if compact(d):
            missing=[p for p in compact_files() if not (d/p).is_file()]
            if missing:raise ValueError(f'Incomplete compact capture for {name}: {missing}')
            validate(d,fitted=False)
        else:validate(d)
        # Match the allowlist hashed in the review report. Body and wardrobe
        # inputs are optional for a face-only subject.
        for file in sorted(set(inputs(d))):
            if file.name in ('target.json','retexture.json'):
                add(file,replace=public_receipt(file))
            else:
                add(file)
        for extra in ('overrides.json','role.txt','hair.json'):
            if (d/extra).is_file():add(d/extra)
        if (d/'hair.json').is_file():
            from hair import config
            from hair_reference import validate as validate_hair
            recipe=config(d)
            if recipe['growth']:
                from scalp_reference import files as validated_scalp,FILE
                calibration=validated_scalp(d,ROOT/'exports'/name/'face.glb')
                for file in calibration:add(file)
                # The present head may still be at the original registration.
                # Preserve the camera if this bundle is refitted elsewhere.
                reference=d/'hair'/FILE
                if reference.is_file() and reference not in calibration:add(reference)
            if recipe['volume']:
                for file in validate_hair(d,recipe['maps']):
                    if file.name=='volume.json':add(file,replace=public_receipt(file))
                    else:add(file)
    if cast==SHOWCASE:
        for file in ('proof/60-photographic/cast.jpg','proof/57-ren/three-faces.jpg','proof/50-acceptance/texture.jpg','proof/50-acceptance/oblique-color.jpg'):
            if (ROOT/file).is_file():add(file)
    else:
        for path in ('README.md','docs/faces.md'):
            source=files[path]
            body=source.decode() if isinstance(source,bytes) else source.read_text()
            files[path]=re.sub(r'^!\[.*\]\((?:\.\./)?proof/.+\)$','',body,flags=re.M).encode()
    return files

def pack(kind,subjects=None,out=OUT):
    entries=select(kind,subjects)
    digests={}
    dest=out/('thrum-'+kind+'.zip')
    tmp=dest.with_suffix('.zip.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as zip:
        for name,src in sorted(entries.items()):
            raw=src if isinstance(src,bytes) else src.read_bytes()
            if Path(name).suffix in ('.json','.env','.example','.txt','.mjs','.py','.js','.html','.md') and HIDDEN.search(raw):
                raise ValueError('Review required for '+name)
            digests[name]=sha(raw)
            zip.writestr(name,raw)
        zip.writestr('SHA256SUMS',''.join(h+'  '+k+'\n' for k,h in digests.items()))
    with zipfile.ZipFile(tmp) as z:
        if set(z.namelist())!=set(entries)|{'SHA256SUMS'}:raise ValueError('Archive manifest differs')
        for name,expected in digests.items():
            if sha(z.read(name))!=expected:raise ValueError('Archive data differs for '+name)
    tmp.replace(dest)
    print(dest.name,len(entries),'files',round(dest.stat().st_size/1048576,1),'MiB verified',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('kits',nargs='*')
    a.add_argument('--subjects',nargs='+',help='Only include these IDs, in this order. Default is the bundled roster.')
    a.add_argument('--out',type=Path,default=OUT)
    args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for k in args.kits or ARCHIVES:
        if k not in ARCHIVES:raise ValueError('Choose '+', '.join(ARCHIVES))
        pack(k,args.subjects,args.out)
