"""Prepare an offline review of an arbitrary subject. A review never edits a rig."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from urllib.parse import urlparse
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps,UnidentifiedImageError
import capture_set as cs
from retry import inputs,photo


def write(path,record):
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


def fingerprint(d):
    files=set(inputs(d))
    if (d/'overrides.json').is_file():files.add(d/'overrides.json')
    hashes={p.relative_to(d).as_posix():cs.input_digest(p) for p in sorted(files)}
    key=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    return key,hashes


def grid(dest,d,tiles,columns=4,size=(268,268)):
    """Use whole images with bars. Never center crop away a bad silhouette."""
    width,height=size
    w,h=width+7,height+31
    page=Image.new('RGB',(columns*w+6,((len(tiles)+columns-1)//columns)*h+6),'#161c20')
    pen=ImageDraw.Draw(page)
    font=ImageFont.load_default(size=14)
    for i,(name,rel) in enumerate(tiles):
        x,y=6+w*(i%columns),6+h*(i//columns)
        pen.text((x+3,y+1),name,fill='#dededf',font=font)
        try:
            with Image.open(d/rel) as im:
                thumb=ImageOps.contain(im.convert('RGB'),size,Image.Resampling.LANCZOS)
                page.paste(thumb,(x+(width-thumb.width)//2,y+22+(height-thumb.height)//2))
        except (OSError,ValueError,UnidentifiedImageError):
            pen.text((x+10,y+height//2),'Missing or unreadable',fill='#f8b191',font=font)
    page.save(dest,quality=94,subsampling=0)


def plates(out,d,compact=False):
    cameras=cs.BASE_ANGLES if compact else cs.CAMERAS
    grid(out/'cameras.jpg',d,[('Concept','concept.png'),('Neutral','front.png'),
         ('Sculpt guide','scan/target-face.jpg'),('Frontal normals','normal.png')]+
         [(k,'scan/'+k+'.png') for k in cameras])
    if compact:
        grid(out/'performance.jpg',d,[(k,photo(k)) for k in COMPACT_POSES],2,(415,415))
        grid(out/'anatomy.jpg',d,[(k,k+'.png') for k in ('mouth-study','mouth-mask','stroma')],3,(365,365))
        grid(out/'fields.jpg',d,[(k,k+'.png') for k in ('front','mask','depth','normal')]+
             [(k+suffix,'scan/'+k+suffix+'.png') for k in cameras if k!='face' for suffix in ('','-normal')],
             2,(315,315))
        return
    poses=['neutral','blink','compress','stretch',*cs.FRONT,*cs.SPEECH]
    grid(out/'performance.jpg',d,[(k,photo(k)) for k in poses],5,(238,238))
    grid(out/'anatomy.jpg',d,[(k,photo(k)) for k in (
            'mouth-study','arches','eyes','lips-0','rim-oblique','rim-profile')],3,(365,365))
    grid(out/'fields.jpg',d,[(k+'  /  '+field,'scan/'+k+suffix+'.png') for k in cs.CAMERAS
         for field,suffix in [('Colour',''),('Regions','-mask'),('Depth','-depth'),('Normals','-normal')]],4,(182,182))


def camera_notes(index,issues):
    rows={}
    for k,item in index.get('scans',{}).items():
        photo='front' if k=='front' else 'scan/'+k
        row={key:item.get(key) for key in ('role','contourMeanMm','calibratedDeg','depthConfidence','relativeDepthMm','sites')}
        rows[k]=row
        if row['depthConfidence'] is not None and row['depthConfidence']<.55:
            f='depth.png' if k=='front' else photo+'-depth.png'
            issues('inspect',f,'Weak relative depth agreement. Compare the normal map and silhouette before relying on depth.',row['depthConfidence'])
        if (row['contourMeanMm'] or 0.)>3. or (row['calibratedDeg'] or 0.)>25.:
            issues('inspect',photo+'.png','Inspect silhouette, yaw and camera normal alignment.',row)
    progress=index.get('crosscheck',[])
    if len(progress)==2:
        for key in ('contourMeanMm','landmarksMm','normalDeg'):
            if progress[1][key]>progress[0][key]+.05:
                issues('inspect','fitting/index.json','Residual grew on the reserved 47 degree views.',{key:[v[key] for v in progress]})
    return dict(cameras=rows,crosscheck=progress)


def motion_notes(identity,index,issues):
    result={}
    for key,s in identity.get('expressions',{}).items():
        item=index.get('metrics',{}).get(key,{})
        row=dict(alignmentMm=s.get('alignmentMm'),mouthGapMm=s['mouth'].get('aperture'))
        if (row['alignmentMm'] or 0)>2.25:
            issues('inspect',photo(key),'Pose drift at stable face landmarks. Check framing and likeness.',row['alignmentMm'])
        if item.get('frames'):
            goal=np.array([v if v is not None else np.nan for v in item['target']])
            actual=np.array(item['frames'][-1][:len(goal)])
            row['errorMm']={field:round(float(n),3) for field,n in zip(
                ('opening','upperEnamel','lowerEnamel','upperLip','lowerLip'),actual-goal) if np.isfinite(n)}
            if key not in ('blink','compress') and item['coverage']<.45:
                message='Compare the landmark estimate with the photographed lip edge.' if identity.get('captureMode')=='compact' else 'Inspect the mask in this cell.'
                issues('inspect',photo(key),'Sparse lip observations. '+message,item['coverage'])
            difference=any(abs(v)>1.5 for v in row['errorMm'].values())
            source_gap=key=='F' and (item['target'][2] or 0.)>.9
            if key=='F':
                test=index.get('contact') or {}
                motion=test.get('labiodental') if test.get('glb')==index.get('glb') else None
                if motion:row['labiodental']=motion
                if source_gap:
                    issues('inspect',photo(key),'Lower teeth show in the F reference. The rig uses the fitted incisor edge to guide the lower lip. Compare the labelled image, the fitted pose and the measured gap.',row['errorMm'])
            if difference and not source_gap and key not in ('blink','compress'):
                issues('inspect',photo(key),'Rendered mouth differs from the labelled study. Check visible teeth and lip boundaries.',row['errorMm'])
        result[key]=row
    return result


def tooth_notes(d,issues):
    from enamel import measure
    try:observed=measure(SimpleNamespace(d=d,cfg=json.loads((d/'recipe.json').read_text())))
    except (ValueError,KeyError,IndexError,OSError) as exc:
        issues('blocked','mouth-mask.png','Cannot measure the macro study. '+str(exc))
        return {}
    result={}
    for side in (-1,1):
        for i in range(3):
            key=('UR' if side<0 else 'UL')+str(i+1)
            result[key]=observed.get((side,i),{}).get('source','prior')
    if set(result.values())!={'mouth-study'}:
        issues('inspect','mouth-mask.png','Confirm the source of each substituted upper crown.',result)
    return result


def checks(d,root,folder,issues):
    tests={'eye-coverage':('samples','flags'),'surface':('poses','flags'),
           'contacts':('poseCount','intersections'),'margins':('poseCount','intersections'),
           'occlusion':('poseCount','projectedOverlapMm2'),'jaw':('samples','flags')}
    result={}
    for lod in range(3):
        model=folder/f'lod{lod}.glb'
        if not model.is_file():continue
        sha=cs.digest(model)
        suffix=f'-lod{lod}' if lod else ''
        for test,(size,err) in tests.items():
            name=test+suffix
            path=root/(name+'.json')
            if test=='contacts' and not lod and not path.exists():path=folder/'fitting/contact.json'
            record=json.loads(path.read_text()).get(d.name,{}) if path.is_file() else {}
            if path.name=='contact.json' and path.is_file():record=json.loads(path.read_text())
            if not record or record.get('glb')!=sha:
                result[name]={'state':'stale' if record else 'missing'}
                continue
            failed=record.get(err) or record.get('proximal',{}).get('intersections') or record.get('tongueOverEnamelMm2')
            if test=='contacts':
                from corner_check import lining_problem
                other=root/('occlusion'+suffix+'.json')
                occluded=json.loads(other.read_text()).get(d.name,{}) if other.is_file() else {}
                if occluded.get('glb')!=sha:
                    failed='Missing or stale profile support report'
                else:
                    failed=failed or lining_problem(record.get('sweptLining'),occluded.get('corners'))
                speech=record.get('labiodental',{})
                if speech.get('flagged'):failed='Lip intersects the arch during F'
                if speech.get('inspect'):
                    issues('inspect',path.name,'Check the lip roll, arch and F timing. Inspect both depth and tooth visibility.',speech)
            if test=='surface':
                from corner_check import valid_pressure
                if not valid_pressure(record.get('sweptSpeech')):failed=failed or 'Missing or failed lip pressure sweep'
            if test=='occlusion':
                from corner_check import valid_corners
                cheek=record.get('cheeks',{})
                if not cheek.get('samples') or 'failures' not in cheek:failed='Missing oblique cheek measurement'
                elif cheek['failures']:failed=cheek['failures']
                elif not valid_corners(record.get('corners',{})):failed='Missing or failed lip corner sweep'
            if err not in record or not record.get(size):failed='Invalid test record'
            if failed:issues('blocked',path.name,'Deterministic mesh test failed. Fix the shared solver or inputs and rerun verify.',str(failed)[:240])
            result[name]=dict(state='fail' if failed else 'pass',samples=record.get(size),glb=sha)
    return result


FRONT_POSES=['neutral','closedSmile','gentle','full','laugh','stretch','compress','anger','blink','surprise','jaw','pucker']
COMPACT_POSES=['neutral','stretch','compress','blink']


def appearance(root,public):
    """External pose layers and runtime code can change with identical GLB bytes."""
    files=[public/f for f in ('asset.json','wrinkles.png','blink.png','labial.png','labial-n.png',
                               'orbital.png','strain.png','surfaces/combined.jpg')]
    files+=[root/'web'/f for f in ('materials.js','assets.js','studio.js','performance.js','poses.js',
                                   'oral.js','cornea.js','lash.js','ocular.js')]
    files+=[root/'scripts'/f for f in ('matched.py','check_creases.py','check_forehead.py','check_scalp.py',
                                       'check_pinna.py','shadow_edges.py','mouth_sequence.py','check_oral_material.py',
                                       'check_corner_light.py')]
    return {f.relative_to(root).as_posix():cs.digest(f) for f in files if f.is_file()}


def checked_detail(shots,name,poses=FRONT_POSES):
    """Only reuse matched frames that still belong to this evidence directory."""
    if not (shots/'creases.json').exists():return None
    data=json.loads((shots/'creases.json').read_text())
    if set(data.get('poses',{}))!=set(poses):return None
    for key in poses:
        pair=[shots/'front'/f'{name}-face-{key}-{ext}' for ext in ('ref.jpg','Beauty.png')]
        if not all(p.is_file() for p in pair) or data['poses'][key].get('images')!=[cs.digest(p) for p in pair]:return None
    return data


def check_brow(shots,name):
    report=shots/'forehead.json'
    if not report.is_file():return
    data=json.loads(report.read_text())
    # Only open paths constructed from the registered subject and
    # supported study keys. A saved report cannot name arbitrary files.
    files={p.relative_to(shots).as_posix():p for folder,pattern in (
        ('forehead',name+'-forehead-*.png'),('forehead',name+'-forehead-*-ref.jpg'),
        ('front',name+'-face-neutral-*.*')) for p in (shots/folder).glob(pattern)}
    if not files or not data.get('motion'):return
    actual={key:cs.digest(path) for key,path in files.items() if not path.is_symlink()}
    if data.get('files')==actual:return data


TURN_POSES=('smile.7','gentle','full','laugh','stretch','E','A','opening.16','jaw')
TURN_ANGLES=(-90,-75,-47,47,75,90)


def mouth_evidence(shots,name,mesh):
    """Re-use a side plate only with the recorded head and all frames."""
    from corner_check import exposure_tag
    from corner_profile import CAMERAS
    folder=shots/'corners'
    index=folder/(name+'.json')
    if not index.is_file():return
    data=json.loads(index.read_text())
    if data.get('subject')!=name or data.get('mesh')!=mesh or data.get('mode')!='Beauty':return
    meter=folder/'exposure.json'
    if not meter.is_file():return
    photometry=json.loads(meter.read_text()).get(name,{})
    if (photometry.get('mesh')!=mesh or photometry.get('subject')!=name or
            photometry.get('sequence')!=cs.digest(index)):return
    tiles=[]
    for pose in TURN_POSES:
        entry=data.get('poses',{}).get(pose,{})
        frames={row['yaw']:row for row in entry.get('frames',[])}
        for angle in TURN_ANGLES:
            path=folder/f'{name}-{pose}-{angle}.png'
            row=frames.get(angle,{})
            if (row.get('file')!=path.name or not path.is_file() or
                    row.get('sha256')!=cs.digest(path)):return
            if pose in ('gentle','full','laugh','stretch','jaw'):
                tag=exposure_tag(pose,angle)
                light=photometry.get('views',{}).get(tag,{})
                if light.get('frame')!=row['sha256'] or light.get('yaw')!=angle or light.get('pose')!=pose:return
                if (entry.get('source')!='capture' or angle not in CAMERAS.values()) and light.get('ref') is not None:return
            kind='estimate' if entry['source']=='prior' else 'render'
            tiles.append((f'{pose}   {angle:+d}°   {kind}',path.name))
    grid(folder/'turns-comparison.jpg',folder,tiles,len(TURN_ANGLES),(304,187))
    return index


def render(root,d,url,out,compact=False):
    base=urlparse(url)
    if base.scheme!='http' or base.hostname not in ('127.0.0.1','localhost','::1') or base.username or base.password:
        raise ValueError('Use the local viewer URL')
    for view,poses,fields,w,h in (
        ('front',FRONT_POSES,['face'],830,1038),
        ('front',['neutral','full','jaw','blink','stretch','laugh','gentle'],['mouth','eyes'],840,480),
        ('oblique',['neutral','full','jaw'],['face'],752,940),
        ('profile',['neutral','full','jaw'],['face'],752,940)):
        if compact:poses=COMPACT_POSES if view=='front' else ['neutral']
        cmd=[sys.executable,'scripts/matched.py','--names',d.name,'--url',url,'--local-assets',
             '--out',str(out/view),'--reference',view,'--poses',*poses,'--views',*fields,'--width',str(w),
             '--height',str(h),'--plate','350','--mode','Beauty','Albedo','Clay']
        subprocess.run(cmd,cwd=root,check=True,env={**os.environ,'THRUM_OFFLINE':'1'})
    for task in (
        ['scripts/check_oral_material.py',d.name,'--dir',str(out/'front')],
        ['scripts/mouth_sequence.py',d.name,'--url',url,'--out',str(out/'corners'),
         '--poses',*TURN_POSES,'--angles',*map(str,TURN_ANGLES)],
        ['scripts/check_corner_light.py',d.name,'--dir',str(out/'corners')]):
        subprocess.run([sys.executable,*task],cwd=root,check=True,env={**os.environ,'THRUM_OFFLINE':'1'})
    cmd=[sys.executable,'scripts/matched.py','--names',d.name,'--url',url,'--local-assets',
         '--out',str(out/'forehead'),'--views','forehead','--width','960','--height','446',
         '--poses','neutral','surprise','stretch','compress','anger','--plate','326',
         '--mode','Beauty:Amount=0','Beauty:Amount=0.25','Beauty:Amount=0.5','Beauty:Amount=0.75','Beauty']
    if not compact:subprocess.run(cmd,cwd=root,check=True,env={**os.environ,'THRUM_OFFLINE':'1'})
    scans=[side+str(angle) for side in ('left','right') for angle in (10,20,88,145)]
    for cmd in (
        ['scripts/check_forehead.py',str(out),'--subjects',d.name,'--review'],
        ['scripts/check_scalp.py','--names',d.name,'--url',url,'--local-assets','--out',str(out/'pinna'),
         '--probe-shadows','--keys',*scans,'--mode','Beauty','Clay','Albedo','Tangent','--width','668'],
        ['scripts/check_pinna.py',str(out/'pinna'),'--subjects',d.name]):
        if compact and cmd[0]=='scripts/check_forehead.py':continue
        subprocess.run([sys.executable,*cmd],cwd=root,check=True,env={**os.environ,'THRUM_OFFLINE':'1'})


def ear_notes(shots,d,record,out,issue):
    path=shots/'pinna'/'ears.json'
    if not path.is_file():return
    folder=path.parent/d.name
    data=json.loads(path.read_text()).get(d.name,{})
    keys={side+str(angle) for side in ('left','right') for angle in (10,20,88,145)}
    expected={f'{key}-{kind}.png' for key in keys for kind in ('Tangent','Albedo')}
    actual={p:cs.digest(folder/p) for p in sorted(expected)
            if (folder/p).is_file() and not (folder/p).is_symlink()}
    if data.get('glb')!=record['glb'] or len(expected)!=len(actual) or data.get('files')!=actual:
        issue('pending','pinna','Ear views changed or are missing. Re-run review with --url.')
        return
    from shadow_review import shots as shadow_shots,flags
    frames={f'{view}-{mode}.png' for view in shadow_shots() for mode in ('lit','clear')}
    signed={p:cs.digest(folder/p) for p in sorted(frames)
            if (folder/p).is_file() and not (folder/p).is_symlink()}
    probes=data.get('shadows',{})
    if len(signed)!=len(frames) or data.get('shadowFiles')!=signed or set(probes)!=set(shadow_shots()):
        issue('pending','pinna','Lit ear pairs changed or are missing. Re-run review with --url.')
        return
    for message in flags(probes):
        issue('inspect','pinna',message+'. Compare the lit view against the clear view.',probes)
    record['ears']=path.relative_to(out).as_posix()
    record['plates'].append((folder/'comparison.jpg').relative_to(out).as_posix())
    for key,areas in data.get('views',{}).items():
        if key not in keys:continue
        for zone,m in areas.items():
            value=m['normal']['peak']
            # Inspection triggers, not a classifier of naturally sharp ears.
            if zone=='upperJoin' and key.endswith(('10','20')) and value>24.:
                issue('inspect','scan/ears.png','Check the upper attachment for a second ridge in '+key+'.',m)
            if zone in ('back','below') and key.endswith('145') and value>10.:
                issue('inspect','scan/ears.png','Check for a repeated projection on the skin behind the ear in '+key+'.',m)


def decision(out,record,data):
    if data.get('subject')!=record['subject'] or data.get('evidence')!=record['evidence']:
        raise ValueError('Decision belongs to another capture set or build')
    key=data.get('observation')
    if key not in record['images'] or data.get('sha256')!=record['images'][key]:
        raise ValueError('Decision needs an exact observation filename and its current digest')
    if data.get('action') not in ('retain','replace','escalate'):
        raise ValueError('Unknown review action')
    if not isinstance(data.get('reason'),str) or not data['reason'].strip() or len(data['reason'])>1200:
        raise ValueError('Record a short visual reason')
    if set(data)!={'subject','evidence','observation','sha256','action','reason'}:
        raise ValueError('Unknown review decision fields')
    key=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    path=out/'decisions'/(key+'.json')
    path.parent.mkdir(exist_ok=True,parents=True)
    write(path,data)
    return key


def review(d,url=None,check_root=None,attach=None):
    """Distinguish a missing verification run, a failing test and a judgement call."""
    if not (d/'recipe.json').is_file():raise ValueError('Unknown subject '+d.name)
    root=d.parents[1]
    out=root/'exports'/d.name/'review'
    out.mkdir(exist_ok=True,parents=True)
    public=root/'web/public/characters'/d.name
    model=public/'lod0.glb'
    manifest=public/'fitting/index.json'
    build=cs.digest(model) if model.is_file() else None
    key,hashes=fingerprint(d)
    image_hashes={k:v for k,v in hashes.items() if k.endswith(('.png','.jpg'))}
    surface=appearance(root,public)
    ticket=json.dumps([key,build,surface],sort_keys=True).encode()
    record=dict(format=2,subject=d.name,inputs=key,glb=build,images=image_hashes,appearance=surface,
                evidence=hashlib.sha256(ticket).hexdigest(),
                issues=[],paidOutputsMissing=cs.missing_outputs(d))
    def issue(severity,path,reason,value=None):
        entry=dict(severity=severity,path=path,reason=reason)
        if value is not None:entry['value']=value
        record['issues'].append(entry)
    base=['concept.png','front.png','target.glb','stretch.png','compress.png','closed.png',
          'normal.png','mask.png','depth.png','mouth-study.png','mouth-mask.png','scan/directUV.png',
          'compress-normal.png','stretch-normal.png','stroma.png','sculpt.points.json']
    from portrait_capture import use_pigment
    cfg=json.loads((d/'recipe.json').read_text())
    compact=cs.compact(d)
    if use_pigment(cfg):base.append('hairmask.png')
    if compact:
        record['captureMode']='compact'
        record['optionalFullCapture']=record.pop('paidOutputsMissing')
        required=cs.compact_files()
        record['paidOutputsMissing']=[p for p in sorted(set(base+list(cs.FIT_INPUTS))) if not (d/p).is_file() and p.endswith('.png') and not p.endswith('directUV.png')]
    else:required=cs.fit_files()
    missing=sorted(p for p in set(base+required) if not (d/p).is_file())
    if missing:issue('blocked','sources','Required inputs are missing.',missing)
    try:
        # Import starts no service or detector. Invalid receipts are a hard stop.
        from thrum import check_captures
        check_captures(d,fitted=not missing and not compact)
    except (ValueError,OSError,KeyError,TypeError) as exc:
        issue('blocked','sources','Capture provenance failed. '+str(exc).replace(str(d)+'/',''))
    seen={}
    for rel in ['front.png','closed.png','compress.png','stretch.png',*(photo(k) for k in cs.STILLS),
                *('scan/'+k+'.png' for k in cs.CAMERAS)]:
        digest=hashes.get(rel)
        if not digest:continue
        if digest in seen:issue('inspect',rel,'Identical bytes in distinct captures. Compare the intended poses.',seen[digest])
        seen[digest]=rel
    if not missing and not compact:
        record['crowns']=tooth_notes(d,issue)
    identity=d/('compact-fit.json' if compact else 'identity.json')
    if manifest.is_file() and identity.is_file():
        idx=json.loads(manifest.read_text())
        spec=json.loads(identity.read_text())
        if idx['glb']!=build:issue('blocked','fitting/index.json','The comparison uses another mesh. Rebuild first.')
        record['projection']=camera_notes(idx,issue)
        record['motion']=motion_notes(spec,idx,issue)
        if compact:
            from compact_fit import TEMPLATE,read_prior
            inferred=list(read_prior()['motion'])
            if (set(record['motion'])!=set(COMPACT_POSES) or set(idx.get('metrics',{}))!=set(COMPACT_POSES) or
                set(idx.get('captures',{}))!=set(COMPACT_POSES) or spec.get('inferred')!=inferred or
                spec.get('priorSha256')!=cs.digest(TEMPLATE) or
                set(idx.get('scans',{}))!=set(cs.BASE_ANGLES)|{'front'}):
                issue('blocked',identity.name,'Inconsistent compact fit, cameras or motion template.')
            record['motionPrior']={k:spec.get(k) for k in ('observed','inferred','priorSha256')}
            issue('inspect',identity.name,'Only four poses have images. Inspect inferred speech, jaw excursion and smiles in motion.',inferred)
        elif len(record['motion'])!=19:issue('blocked','identity.json','Incomplete performance solve')
    elif manifest.is_file():
        issue('blocked',identity.name,'Missing solve for the exported comparisons.')
    if not build or not manifest.is_file():
        issue('pending','build','Offline rebuild needed for geometric comparison.')
    elif (public/'asset.json').is_file():
        asset=json.loads((public/'asset.json').read_text())
        if compact and asset.get('motionPrior')!=record.get('motionPrior'):
            issue('blocked','asset.json','Motion template differs from the solve.')
        if 'pigment' in asset:
            record['pigment']=asset['pigment']
            if asset['pigment'].get('state')!='applied':
                issue('inspect','concept.png','Masked pigment unavailable. Check framing, coverage and alignment.',asset['pigment'].get('state'))
        receipt=asset.get('captureDigest')
        row=(asset.get('lipAtlas') or {}).get('voiceRow') or {}
        for study,score in row.get('fallback',{}).items():
            issue('inspect',photo(study),'Speech lip chart uses the base blend. Check the source mask and the open lip edge.',score)
        if not receipt:issue('pending','asset.json','Build predates recorded evidence. Rebuild to bind it.')
        elif receipt!=key:issue('blocked','asset.json','Source inputs changed after this bake. Rebuild before judging it.')
    if check_root is None:
        candidates=[root/'exports'/d.name/'checks',root/'exports/checks'/d.name,root/'exports/checks']
        check_root=next((x for x in candidates if (x/'surface.json').is_file()),candidates[-1])
    record['geometry']=checks(d,check_root,public,issue)
    if build and (len(record['geometry'])!=18 or any(v['state'] in ('missing','stale') for v in record['geometry'].values())):
        issue('pending','checks','Run verify or supply its --checks directory. Only results bound to each exact GLB count.')
    record['state']=next((s for s in ('blocked','pending','inspect') if any(r['severity']==s for r in record['issues'])),'checked')
    plates(out,d,compact)
    record['plates']=['cameras.jpg','performance.jpg','anatomy.jpg','fields.jpg']
    if not missing and record['state']!='blocked' and not compact:
        from oral_labels import audit
        record['mouthRepairs']=audit(d/'performance',out/'mouth-labels.jpg')
        if record['mouthRepairs']:record['plates'].append('mouth-labels.jpg')
    shots=out/'matched'/record['evidence']
    poses=COMPACT_POSES if compact else FRONT_POSES
    if url and record['state']!='blocked' and build:
        render(root,d,url,shots,compact)
        cmd=[sys.executable,'scripts/check_creases.py',d.name,'--folder',str(shots/'front'),
             '--poses',*poses,'--out',str(shots/'creases.json')]
        subprocess.run(cmd,cwd=root,check=True,env={**os.environ,'THRUM_OFFLINE':'1'})
    detail=checked_detail(shots,d.name,poses)
    if detail is None and (shots/'creases.json').exists():
        issue('pending','matched','The matched frames are incomplete or changed. Re-run review with --url.')
    if detail is not None:
        record['detail']=(shots/'creases.json').relative_to(out).as_posix()
        index=mouth_evidence(shots,d.name,build)
        if index is None:
            issue('pending','matched','Missing or stale mouth corner renders. Re-run review with --url.')
        else:
            record['mouthCorners']=index.relative_to(out).as_posix()
            record['cornerExposure']=(index.parent/'exposure.json').relative_to(out).as_posix()
        material=shots/'front'/'oral-material.json'
        if material.is_file():
            record['oralMaterial']=material.relative_to(out).as_posix()
        record['plates']+=[p.relative_to(out).as_posix() for p in sorted(shots.glob('*/*-comparison.jpg'))]
        for pose,item in detail['poses'].items():
            for zone,m in item['measurements'].items():
                strong=m['unit']=='contrast' and m['source']>.16 and m['absError']>.15
                fine=m['unit']=='p99' and m['source']>22. and m['render']<m['source']*.62
                band=m['unit']=='log std × 100' and m['absError']>2.2 and m['absError']>.27*m['source']
                if strong or fine or band:
                    issue('inspect',photo(pose),'Check the rendered crease or surface detail at '+zone+'.',m)
        for change in detail.get('transitions',[]):
            if change['inspect']:
                issue('inspect',photo(change['end']),'Compare '+change['zone']+' movement from '+change['start']+' to '+change['end']+'.',change)
    ear_notes(shots,d,record,out,issue)
    brow=check_brow(shots,d.name)
    if brow is None and (shots/'forehead.json').is_file():
        issue('pending','forehead','The forehead frames changed or are missing. Re-run review with --url.')
    if brow:
        record['forehead']=(shots/'forehead.json').relative_to(out).as_posix()
        src,actual=[brow['portrait'][m]['crown'] for m in ['ref','Beauty']]
        if src and actual and actual['cluster95']>max(2.5,1.88*src['cluster95']):
            issue('inspect','scan/crown.png','Check the frontal crown for repeated streaks in all projected cameras.',
                  dict(source=src,render=actual))
        for key,rows in brow['motion'].items():
            splits=[row for row in rows if row['doubleAt']]
            if splits:issue('inspect',photo(key),'Check for a double image through moving forehead folds.',splits)
    if attach:decision(out,record,json.loads(attach.read_text()))
    record['decisions']=[]
    for f in sorted((out/'decisions').glob('*.json')):
        data=json.loads(f.read_text())
        if data['evidence']==record['evidence']:record['decisions'].append(f.stem)
    record['state']=next((s for s in ('blocked','pending','inspect') if any(r['severity']==s for r in record['issues'])),'checked')
    write(out/'review.json',record)
    print(d.name,record['state'],len(record['issues']),'findings',out/'review.json',flush=True)
    return record

