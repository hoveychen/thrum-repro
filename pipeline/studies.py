"""Publish camera references and swappable head-color studies without private source metadata."""
from base import ROOT
from presenter import publish_process
from PIL import Image,ImageOps
import sys,shutil,json,re

def commit(file,text):
    """Publish a complete manifest, including during simultaneous builds."""
    import os
    pending=file.with_name('.'+file.name+'.'+str(os.getpid()))
    pending.write_text(text)
    pending.replace(file)

def hair_card(groom):
    detail={k:groom[k] for k in ('method','anchors','strands','gather','roughness') if k in groom}
    resources={f'lod{i}.glb':level['sha256'] for i,level in enumerate(groom['levels'])}
    if 'anchors' in groom:
        resources.update({'roots.bin':groom['anchors']['sha256'],'strands.bin':groom['strands']['sha256']})
    return {'style':groom['style'],'wind':groom['wind'],'head':groom['lod0'],
            **({'studies':groom['studies']} if 'studies' in groom else {}),
            **({'attachment':groom['attachment']} if 'attachment' in groom else {}),
            'heads':groom.get('heads'),'ears':groom.get('ears'),
            'color':groom.get('color'),'silver':groom.get('silver',0),
            **detail,'resources':resources,
            'levels':[level['triangles'] for level in groom['levels']]}


def build_route(source,asset,hair):
    """Public description of a fresh equivalent plan, never the private run log."""
    from workflow import schedule
    from portrait_capture import photographic
    plates=(hair or {}).get('studies',{})
    face=bool(asset.get('subject',{}).get('faceOnly'))
    compact=bool(asset.get('motionPrior'))
    fitted=bool(asset.get('fitting')) and not compact
    colored='tripo' in asset.get('surfaces',[])
    mask=bool(face and (hair or 'pigment' in asset) and (source/'hairmask.png').is_file())
    study=False
    if 'hair-volume' in plates:
        study=True if 'hair-normal' in plates and 'hair-depth' in plates else 'rgb'
    roots='hair-mask' in plates
    atlas=source/'scan/directUV.json'
    local=atlas.is_file() and json.loads(atlas.read_text()).get('source')=='local'
    plan=schedule(source,face_only=face,fitted=fitted,retexture=colored,hair=bool(hair),
                  hair_mask=mask,hair_study=study,hair_roots=roots,fresh=True,registered_uv=local,compact=compact)
    origin='portrait'
    receipt=source/'concept.json'
    if receipt.is_file():
        try:
            data=json.loads(receipt.read_text())
            if isinstance(data,dict):
                if 'nano-banana' in str(data.get('model','')).lower():origin='nano'
                elif data.get('source')=='local':origin='import'
        except (OSError,ValueError):
            pass
    # Only public stage keys, output counts and a source category may enter
    # the catalog. An actual run may reuse some or all of these resources.
    steps=[dict(id='init')]
    for row in plan['stages']:
        item=dict(id=row['stage'])
        if row['status']=='studio':item['studio']=1
        if row.get('images'):item['images']=row['images']
        steps.append(item)
    route=dict(version=1,concept=origin,steps=steps)
    if photographic(source):route['photographic']=True
    if local:route['registeredUV']=True
    if compact:route['compact']=True
    if 'pigment' in asset:route['pigment']=asset['pigment'].get('state')=='applied'
    return route


def catalog():
    from capture_set import SHOWCASE,digest
    base=ROOT/'web/public/characters'
    actors=[]
    for path in sorted(base.glob('*/asset.json')):
        name=path.parent.name
        if not re.fullmatch('[a-z][a-z0-9_-]{0,62}',name):continue
        if not (path.parent/'lod0.glb').is_file():continue
        item=json.loads(path.read_text())
        card={'id':name,'name':item['subject']['name'],'fitting':bool(item.get('fitting')),
              'revision':digest(path)}
        hair=path.parent/'hair/manifest.json'
        if hair.is_file():
            groom=json.loads(hair.read_text())
            current=[item.get('resources',{}).get(f'lod{i}.glb') for i in range(3)]
            if groom.get('lod0')==current[0] and groom.get('version')==1 and groom.get('heads',current)==current:
                from hair_config import STYLES
                card['hair']=hair_card(groom)
                for style in STYLES:
                    alt=path.parent/'hair-styles'/style/'manifest.json'
                    if style==groom['style'] or not alt.is_file():continue
                    variant=json.loads(alt.read_text())
                    if (variant.get('style')==style and variant.get('version')==1 and
                            variant.get('lod0')==groom['lod0'] and variant.get('heads')==groom.get('heads') and
                            variant.get('attachment')==groom.get('attachment') and
                            variant.get('growth')==groom.get('growth')):
                        card['hair'].setdefault('variants',{})[style]=hair_card(variant)
        card['pipeline']=build_route(ROOT/'sources'/name,item,card.get('hair'))
        # A display role can change without altering the fitting recipe,
        # regeneration receipts, sampled geometry or expression controls.
        rolefile=ROOT/'sources'/name/'role.txt'
        if rolefile.is_file() and not rolefile.is_symlink():
            label=' '.join(rolefile.read_text(encoding='utf-8').split())
            if label:card['role']=label[:64]
        actors.append(card)
    # Keep the published cast in production order as new subjects are added.
    # Additional private or batch builds follow in deterministic ID order.
    actors.sort(key=lambda c:SHOWCASE.index(c['id']) if c['id'] in SHOWCASE else len(SHOWCASE))
    index=base/'catalog.json'
    text=json.dumps(actors,indent=2,ensure_ascii=False)+'\n'
    if not index.exists() or index.read_text()!=text:commit(index,text)

def resources(folder):
    """Pin each render input to the metadata that describes its UV layout."""
    from capture_set import digest
    names=['wrinkles.png','blink.png','labial.png','labial-n.png','strain.png','orbital.png',
           'surfaces/combined.jpg','surfaces/combined-lod1.jpg','surfaces/combined-lod2.jpg',
           'lod0.glb','lod1.glb','lod2.glb','beard.bin']
    return {f:digest(folder/f) for f in names if (folder/f).is_file()}


def publish(who):
    src=ROOT/'sources'/who
    folder=ROOT/'web/public/characters'/who
    folder.mkdir(exist_ok=True,parents=True)
    references=[]
    for k in ('concept','front','compress','stretch','closed','west','east','back','obliqueLeft','obliqueRight'):
        source=src/(k+'.png') if (src/(k+'.png')).exists() else src/'scan'/(k+'.png')
        if not source.exists():continue
        references.append(k)
        im=Image.open(source).convert('RGB')
        im.thumbnail((896,896),Image.Resampling.LANCZOS)
        im.save(folder/(k+'.jpg'),quality=92,subsampling=0)
        if k=='concept':
            ImageOps.fit(im,(128,128),bleed=.164,centering=(.5,.4)).save(folder/'thumb.jpg',quality=93)
    charts={
        'combined':src/'maps/skin.jpg','original':src/'scan/original.jpg',
        'direct':src/'scan/directUV.png','views':src/'scan/projection.jpg',
        'first':src/'scan/tripo-first.jpg', 'tripo':src/'scan/retexture.jpg'
    }
    out=folder/'surfaces'
    out.mkdir(exist_ok=True)
    keys=[]
    sizes={}
    for key,file in charts.items():
        if not file.exists():continue
        if key=='tripo' and not (src/'retexture.glb').exists():continue
        target=out/(key+'.jpg')
        if not target.exists() or file.stat().st_mtime>target.stat().st_mtime:
            if file.suffix=='.jpg':shutil.copyfile(file,target)
            else:
                im=Image.open(file).convert('RGB')
                im.save(target,quality=95,subsampling=0)
        if key=='combined':
            with Image.open(file) as im:
                sizes['0']=im.width
                for level in (1,2):
                    small=out/f'combined-lod{level}.jpg'
                    dim=im.width//2**level
                    sizes[str(level)]=dim
                    if not small.exists() or file.stat().st_mtime>small.stat().st_mtime:
                        im.resize((dim,dim),Image.Resampling.LANCZOS).save(small,quality=93,subsampling=0)
        keys.append(key)
    metadata=dict(surfaces=keys,sizes=sizes,references=references,resources=resources(folder))
    publish_process(who,metadata)
    return metadata

def refresh(who):
    updates=publish(who)
    manifest=ROOT/'web/public/characters'/who/'asset.json'
    if manifest.exists():
        info=json.loads(manifest.read_text())
        info.update(updates)
        commit(manifest,json.dumps(info,indent=2))
    return updates

if __name__=='__main__':
    for w in sys.argv[1:]:print(w,refresh(w))
