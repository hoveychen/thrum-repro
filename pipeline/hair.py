"""Offline build and publication of a head-local groom, independent of the face budget."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from base import ROOT
from capture_set import digest, input_digest, roster
from exported import parse, joint_origins
from hair_config import settings, STYLES
from workflow import read, write, lock


def config(d, style=None, override=None):
    path = override or d/'hair.json'
    values = read(path) if override or path.is_file() else {}
    settings(values)
    values.setdefault('growth',(d/'hair/scalp-mask.png').is_file())
    if style and style != 'recipe':
        if values.get('style') != style:
            values = {**values, 'style':style, 'volume':False, 'maps':False}
    return settings(values)


def saved_config(name):
    """Refits keep custom profiles and style overrides from the saved master."""
    record=read(ROOT/'exports'/name/'hair/hair.json')
    if 'master' not in record:
        raise ValueError('Build a master groom before refitting')
    return settings(record['recipe'])


def sources(d, folder, public, cfg):
    paths = [d/f for f in ('concept.png', 'concept.points.json', 'target.glb', 'sculpt.points.json')]
    paths += [folder/'face.glb',folder/'face.json',public/'asset.json',*(public/f'lod{i}.glb' for i in range(3))]
    if cfg['growth']:
        from scalp_reference import files as validate_growth
        paths.extend(validate_growth(d,folder/'face.glb'))
    if (d/'hairmask.png').is_file():
        paths.append(d/'hairmask.png')
    if cfg['volume']:
        from portrait_capture import photographic
        if photographic(d):paths.append(d/'recipe.json')
        from hair_reference import validate
        paths.extend(validate(d, cfg['maps']))
    result = {p.relative_to(ROOT).as_posix():input_digest(p) for p in paths}
    for path in (d/'concept.png', d/'target.glb', d/'hairmask.png'):
        if not path.is_file():
            continue
        receipt = path.with_suffix('.json')
        info = read(receipt) if receipt.is_file() else {}
        if info.get('sha256') and info['sha256'] != digest(path):
            raise ValueError(f'Changed capture {path.name}. Check its receipt.')
        if path.name == 'hairmask.png':
            ref = info.get('inputs', {}).get('concept.png')
            if ref and ref != digest(d/'concept.png'):
                raise ValueError('Hair mask belongs to another portrait')
    if read(d/'concept.points.json')['sha256'] != digest(d/'concept.png'):
        raise ValueError('Stale concept landmarks')
    return result


def compatibility(s, path):
    """The portrait and the viewer have different origins but identical head-local positions."""
    head = joint_origins(path, ('Head',))['Head']
    v, tri, _ = dict(parse(path, ('Face',), neutral=True))['Face']
    local = s.v*.001+s.eye-s.head
    if not np.array_equal(tri, s.tri) or not np.allclose(v-head, local, atol=1e-6):
        raise ValueError('Viewer and portable face differ. Rebuild the face before grooming.')


def checks(s, g):
    roots = (s.v[s.tri[g.triangle]]*g.bary[:, :, None]).sum(1)
    drift = np.max(np.linalg.norm(roots-g.points[:, 0], axis=1))
    steps = np.linalg.norm(np.diff(g.points, axis=1), axis=-1)
    if not np.isfinite(g.points).all() or drift > .001 or np.min(g.bary) < -.0001:
        raise ValueError('Invalid or unbound guides')
    if steps.sum(1).min() < .15 or steps.max() > 36:
        raise ValueError('Collapsed or stretched lock')
    from hair_segments import subdivide
    margin=s.ears.distance_at(s.tri,g.triangle,g.bary)
    if s.ears.pinna[g.triangle].any() or margin.min()<2.75:
        raise ValueError('Guide rooted in the excluded ear region')
    hits=s.collider.trace(subdivide(g.points,4))
    if np.any(hits>=0) or np.any(s.collider.curves(g.points)[0]>=0):
        raise ValueError('Groom intersects the head between control points')
    return dict(guides=len(roots), samples=g.points.shape[1], maxRootErrorMm=float(drift),
                minEarMarginMm=round(float(margin.min()),3),headCrossings=int((hits>=0).sum()),
                lengthMm=np.percentile(steps.sum(1), [0, 50, 100]).round(3).tolist(),
                boundsMm=[a(g.points, axis=(0, 1)).round(2).tolist() for a in (np.min, np.max)])


def edited(s, g, file):
    """Accept only native, fixed-topology brush edits. Do not execute embedded scripts."""
    from hair_blender import bpy
    bpy.ops.wm.open_mainfile(filepath=str(file.resolve()), load_ui=False, use_scripts=False)
    guide = bpy.data.objects.get('Groom Guides')
    if guide is None or guide.type != 'CURVES' or guide.get('headDigest') != s.face_hash:
        raise ValueError('Choose a Thrum guide file for this face')
    data = guide.data
    if len(data.curves) != len(g.points) or any(c.points_length != g.points.shape[1] for c in data.curves):
        raise ValueError('Guide topology changed. Keep the original curve and point counts.')
    xyz = np.empty_like(g.points, dtype='f')
    data.position_data.foreach_get('vector', xyz.ravel())
    points = (xyz[..., [0, 2, 1]]*[1, 1, -1]-s.eye)*1000
    if np.max(np.linalg.norm(points[:, 0]-g.points[:, 0], axis=1)) > .15:
        raise ValueError('Guide roots changed. Restore the original seed, settings and root positions.')
    g.points[:, 1:] = points[:, 1:]
    # Read the saved artist trim at this frame. Wind and Sway belong to
    # animation and must never leak into the neutral guide positions.
    strands = bpy.data.objects.get('Render Strands')
    controls = strands.modifiers.get('Groom • cut and motion') if strands else None
    trim = 1.
    if controls:
        key = controls.node_group.interface.items_tree['Length'].identifier
        inputs = getattr(getattr(controls,'properties',None),'inputs',None)
        trim = float(getattr(inputs,key).value if inputs is not None else controls[key])
    if not .1-1.e-6<=trim<=1.:
        raise ValueError('Invalid saved hair trim')
    if trim<.99999:
        from hair_guides import sample
        g.points = sample(g.points,trim*np.linspace(0,1,g.points.shape[1]))
        g.release=np.minimum(1.,g.release/trim)
        g.soft *= trim**1.56
    return trim


def verify_assets(folder, public, body=None):
    record = read(folder/'hair.json')
    if not {'guides.npz', 'fibres.png', 'roots.png'} <= set(record['files']) <= {'master.npz', 'guides.npz', 'fibres.png', 'roots.png', 'hair.blend', 'portrait.png'}:
        raise ValueError('Unexpected hair package contents')
    if (('master' in record)!=('master.npz' in record['files']) or
            (record['runtime'].get('strands',{}).get('format')==2 and 'master' not in record)):
        raise ValueError('Missing master groom or its measurements')
    if record['files'] != {f:digest(folder/f) for f in record['files']}:
        raise ValueError('Groom authoring files changed')
    if record['runtime'] != read(public/'manifest.json'):
        raise ValueError('Mismatched groom manifest')
    from hair_strands import verify_files
    verify_files(public,record['runtime'])
    if 'anchors' in record['runtime']:
        count=record['runtime']['anchors']['strands']
        if record.get('authoring',{}).get('strands',count)!=count:
            raise ValueError('Blender and web strand counts disagree')
    if 'studies' in record['runtime']:
        from hair_plates import verify as verify_plates
        verify_plates(public,record['runtime']['studies'])
    if ('authoring' in record)!=('hair.blend' in record['files']):
        raise ValueError('Missing editable groom scene or Blender check')
    levels = record['runtime']['levels']
    if len(levels) != 3 or not levels[0]['triangles'] > levels[1]['triangles'] > levels[2]['triangles']:
        raise ValueError('Expected three decreasing hair budgets')
    for i, level in enumerate(levels):
        file = public/f'lod{i}.glb'
        if digest(file) != level['sha256']:
            raise ValueError('Changed groom GLB')
        parts = dict(parse(file, ('Locks', 'Undercoat')))
        v, tri, morphs = parts['Locks']
        base = len(parts['Undercoat'][1]) if 'Undercoat' in parts else 0
        stride = 2*(level['segments']+1)
        if base != level.get('undercoat', 0) or len(tri)+base != level['triangles'] or len(v) != level['cards']*stride:
            raise ValueError('Unexpected hair card layout')
        if body is not None:
            head=body/f'lod{i}.glb'
            if digest(head)!=record['runtime']['heads'][i]:
                raise ValueError('Mismatched head on groom level '+str(i))
            if record['runtime'].get('attachment')=='triangle':
                from hair_skin import verify as check_skin
                check_skin(file,head,parts,stride)
        if set(morphs) != {'Sway', 'GustSin', 'GustCos'}:
            raise ValueError('Missing motion controls')
        for delta in morphs.values():
            if np.any(delta.reshape(-1, stride, 3)[:, :2]) or not np.isfinite(delta).all():
                raise ValueError('Moving or invalid ribbon roots')
    return record


def verify(name,variant=None):
    """Recheck a published companion against the portable head and its receipts."""
    from hair_guides import Locks
    from hair_fit import Scalp
    d = ROOT/'sources'/name
    folder = ROOT/'exports'/name
    public = ROOT/'web/public/characters'/name
    relative = Path('hair-styles')/variant if variant else Path('hair')
    record = verify_assets(folder/relative,public/relative,public)
    cfg = settings(record['recipe'])
    if record['subject']!=name or record['inputs']!=sources(d,folder,public,cfg):
        raise ValueError('The groom belongs to different inputs. Rebuild '+name+' hair.')
    if record['runtime']['lod0']!=digest(public/'lod0.glb'):
        raise ValueError('The viewer head changed')
    if record.get('profile')!=(digest(d/'hair.json') if (d/'hair.json').exists() else None):
        raise ValueError('Hair recipe changed since the build')
    if variant and cfg['style']!=variant:
        raise ValueError('Mislabeled style variant')
    with np.load(folder/relative/'guides.npz',allow_pickle=False) as data:
        g = Locks(**data)
    scalp = Scalp(d,folder/'face.glb',cfg,load_volume=False)
    if 'palette' in record['reference']:
        if (record['reference']['palette']!=scalp.photo.get('palette') or
                record['runtime']['silver']!=scalp.cfg['silver'] or
                record['runtime']['color']!='#'+bytes(scalp.rgb).hex()):
            raise ValueError('Automatic hair colour no longer matches the reference')
    compatibility(scalp,public/'lod0.glb')
    if 'master' in record:
        with np.load(folder/relative/'master.npz',allow_pickle=False) as data:
            master=Locks(**data)
        if (checks(scalp,master)!=record['master'] or master.points.shape!=g.points.shape or
            not np.array_equal(master.triangle,g.triangle) or not np.array_equal(master.bary,g.bary)):
            raise ValueError('Inconsistent master groom or bindings')
    if checks(scalp,g)!=record['checks']:
        raise ValueError('Inconsistent guide measurements')
    if 'anchors' in record['runtime']:
        from hair_strands import verify as check_strands
        check_strands(scalp,g,public/relative,record['runtime'])
    print(name, cfg['style'], len(g.points),'guides, three checked levels,',
          record['runtime'].get('anchors',{}).get('strands',record.get('authoring',{}).get('strands',0)),
          'individual strands',flush=True)
    return record


def build(name, cfg, blender=True, preview=False, sculpt=None,variant=False,refit=False):
    from hair_guides import Locks,master_guides,define_locks
    from hair_drape import dress
    from hair_fit import Scalp
    from hair_cards import atlas, build_level, root_map
    from studies import catalog
    d = ROOT/'sources'/name
    folder = ROOT/'exports'/name
    public = ROOT/'web/public/characters'/name
    relative = Path('hair-styles')/cfg['style'] if variant else Path('hair')
    protect_edit(folder/relative)
    profile = digest(d/'hair.json') if (d/'hair.json').is_file() else None
    inputs = sources(d, folder, public, cfg)
    if sculpt and sculpt.resolve().is_relative_to((folder/relative).resolve()):
        raise ValueError('Save artist edits outside the generated hair directory before rebuilding')
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache', prefix='groom-'+name+'-') as tmp:
        staging = Path(tmp)
        local, web = staging/'local', staging/'web'
        local.mkdir()
        web.mkdir()
        s = Scalp(d, folder/'face.glb', cfg)
        s.face_hash = digest(folder/'face.glb')
        compatibility(s, public/'lod0.glb')
        previous=None
        if refit:
            previous=read(folder/relative/'hair.json')
            keep=lambda items:{k:v for k,v in items.items() if not k.startswith('web/public/characters/')}
            master_file=folder/relative/'master.npz'
            if (previous['subject']!=name or previous['recipe']!=cfg or previous.get('profile')!=profile
                    or keep(previous['inputs'])!=keep(inputs)
                    or 'master' not in previous or previous['files'].get('master.npz')!=digest(master_file)):
                raise ValueError('Refit requires the same portrait, observations, recipe and saved master')
            with np.load(master_file,allow_pickle=False) as data:
                master=Locks(**data)
            if checks(s,master)!=previous['master']:raise ValueError('The master guides changed')
            if s.volume:
                # These diagrams describe the observed gather before wardrobe fitting.
                # A new viewer export may have dropped the previous study directory.
                from hair_plates import verify as verify_plates
                saved=previous['runtime'].get('studies',{})
                diagrams={k:saved[k] for k in ('hair-section','hair-wrap','hair-turns') if k in saved}
                if diagrams and not (public/relative/'study').exists():
                    s.volume.reconstruct(s)
                    diagrams={}
                plate_files=verify_plates(public/relative,diagrams)
                s.volume.stats=previous['volume']
            s.lock_fit=previous.get('locks',{})
        else:
            master=define_locks(s,master_guides(s))
        record = dict(version=1, subject=name, inputs=inputs, recipe=cfg, profile=profile, color=s.rgb, tripo=s.sculpt,
                      reference=s.photo, eyeMeters=s.eye.tolist(), headMeters=s.head.tolist())
        if s.volume:
            record['volume'] = s.volume.stats
        if previous:
            for field in ('artistLength','sculptSHA256'):
                if field in previous:record[field]=previous[field]
        if sculpt:
            record['artistLength'] = edited(s, master, sculpt)
            record['sculptSHA256'] = digest(sculpt)
        s.master=master
        record['master']=checks(s,master)
        record['locks']=getattr(s,'lock_fit',{})
        np.savez_compressed(local/'master.npz',**vars(master))
        g=dress(s,master)
        record['drape']=getattr(s,'drape',{})
        print(name,'outfit fit',record['drape'],flush=True)
        record['checks'] = checks(s, g)
        if s.contacts:
            from hair_contact import report
            record['clearance'] = report(s,g)
        print(name, cfg['style'], record['checks'], flush=True)
        np.savez_compressed(local/'guides.npz', **vars(g))
        texture = local/'fibres.png'
        atlas(s, g, texture)
        root_map(s, g, local/'roots.png')
        files = [web/f'lod{i}.glb' for i in range(3)]
        levels = []
        for i, file in enumerate(files):
            level=s if not i else s.for_level(public/f'lod{i}.glb')
            stats = build_level(level, g, texture, file, i)
            levels.append({**stats, 'sha256':digest(file)})
        subprocess.run(['node', 'scripts/validate.mjs', '--out', str(staging/'gltf.json'), *files],
                       check=True, cwd=ROOT)
        record['validation'] = {Path(k).name:v for k, v in read(staging/'gltf.json').items()}
        record['runtime'] = dict(version=1, style=cfg['style'], wind=cfg['wind'], levels=levels,
                                 parent='Head', attachment='triangle', lod0=digest(public/'lod0.glb'),
                                 heads=[digest(public/f'lod{i}.glb') for i in range(3)],
                                 ears=(s.ears.bounds.mean(1)*.001).round(6).tolist(),
                                 growth=inputs.get((d/'hair/scalp-mask.png').relative_to(ROOT).as_posix()),
                                 color='#'+bytes(s.rgb).hex(), silver=s.cfg['silver'],roughness=s.cfg['roughness'])
        from hair_strands import build as make_strands,write_roots,write_strands,verify as check_strands
        cloud=make_strands(s,g)
        record['runtime'].update(method='multiview' if s.volume else 'preset',
                                 anchors=write_roots(s,g,cloud,web),strands=write_strands(s,g,cloud,web))
        if s.volume:
            groups=[x for x in s.volume.stats.get('gatheredRegions',[]) if 'neck' in x]
            if groups:
                focus=max(groups,key=lambda x:x['neck']['guides'])
                center=np.array(focus['centerMm'])
                delta=center-s.center
                record['runtime']['gather']=dict(center=(center*.001).tolist(),
                    yaw=round(float(np.arctan2(delta[0],delta[2])),4),radius=focus['radiusMm']*.001)
        check_strands(s,g,web,record['runtime'])
        if not variant:
            from hair_plates import publish
            studies=publish(d,folder/'face.glb',s,g,local,web,cloud)
            if refit and s.volume:
                for file in plate_files:
                    shutil.copyfile(file,web/'study'/file.name)
                studies.update(diagrams)
            record['runtime']['studies']=studies
        write(web/'manifest.json', record['runtime'])
        if blender:
            from hair_blender import project
            record['authoring'] = project(folder, local, s, g, preview,cloud)
        elif not variant and (folder/'hair/hair.json').is_file():
            # A runtime refresh can keep an exactly matching scene and portrait.
            previous = read(folder/'hair/hair.json')
            if ('authoring' in previous and previous['runtime'].get('attachment')=='triangle'
                    and previous['recipe'] == cfg and previous['inputs'] == inputs
                    and all(previous['runtime'].get(k)==record['runtime'][k] for k in ('color','silver'))
                    and previous['runtime'].get('anchors')==record['runtime']['anchors']
                    and previous['runtime'].get('strands')==record['runtime']['strands']
                    and all(previous['files'].get(f)==digest(local/f) for f in ('master.npz','guides.npz','roots.png'))):
                for f in ('hair.blend', 'portrait.png'):
                    if f in previous['files']:
                        shutil.copyfile(folder/'hair'/f, local/f)
                record['authoring'] = previous['authoring']
        record['files'] = {f.name:digest(f) for f in sorted(local.iterdir())}
        write(local/'hair.json', record)
        verify_assets(local, web, public)
        if (sources(d, folder, public, cfg) != inputs or
                profile != (digest(d/'hair.json') if (d/'hair.json').is_file() else None)):
            raise ValueError('Head inputs changed during grooming')
        with lock(ROOT, '_catalog'):
            for dest in (folder/relative,public/relative):
                dest.parent.mkdir(parents=True,exist_ok=True)
            install(staging, folder/relative, public/relative, catalog)
        url='?c='+name+'&hair=1&shot=Portrait'
        print(name, 'hair published', url+('&style='+cfg['style'] if variant else ''), flush=True)


def install(staging, folder, public, refresh):
    """Roll both directories back if publishing either half or the catalog fails."""
    protect_edit(folder)
    moves = []
    try:
        for key, dest in [('local', folder), ('web', public)]:
            old = staging/(key+'-old')
            src = staging/key
            moves.append((src, dest, old))
            if dest.exists():
                dest.replace(old)
            src.replace(dest)
        refresh()
    except BaseException:
        for src, dest, old in reversed(moves):
            if not src.exists() and dest.exists():
                dest.replace(src)
            if old.exists():
                old.replace(dest)
        raise


def protect_edit(folder):
    """Keep local artist edits out of the generated directory replacement."""
    if not folder.exists():
        return
    manifest = folder/'hair.json'
    files = read(manifest).get('files',{}) if manifest.is_file() else {}
    for path in folder.iterdir():
        if path.name in ('.DS_Store','hair.json') and path.is_file() and not path.is_symlink():
            continue
        if path.is_symlink() or not path.is_file() or files.get(path.name)!=digest(path):
            raise ValueError('Edited or extra file at '+str(path)+'. Move it outside the generated folder. '
                             'Use --from-blend to apply guide edits.')


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('names', nargs='+')
    a.add_argument('--style', choices=(*STYLES, 'recipe'))
    a.add_argument('--config', type=Path)
    a.add_argument('--from-blend', type=Path)
    a.add_argument('--no-blend', action='store_true')
    a.add_argument('--render', action='store_true')
    a.add_argument('--verify', action='store_true')
    a.add_argument('--refit',action='store_true')
    a.add_argument('--variants', action='store_true')
    args = a.parse_args()
    for name in roster(args.names):
        with lock(ROOT, name):
            if args.verify:
                verify(name)
                for style in STYLES:
                    if (ROOT/'web/public/characters'/name/'hair-styles'/style/'manifest.json').is_file():
                        verify(name,style)
            elif args.variants:
                # Use the last published pigment and guide policy. Regional
                # cuts and a measured envelope belong to that hairstyle only.
                primary=verify(name)
                base={**primary['recipe'],**{k:primary['runtime'][k] for k in ('color','silver')}}
                for style in STYLES:
                    if style==base['style']:
                        continue
                    cfg=settings({**base,'style':style,'volume':False,'maps':False,
                                  'sides':1.,'nape':1.,'cut':1.,'tuck':0.})
                    build(name,cfg,blender=False,variant=True)
            else:
                cfg = saved_config(name) if args.refit else config(ROOT/'sources'/name, args.style, args.config)
                build(name, cfg, not args.no_blend, args.render, args.from_blend,refit=args.refit)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
