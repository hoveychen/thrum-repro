"""Rebuild our own local replay distribution with no capture credentials or old bakes.

Run from the original authoring tree after packaging. This executes the code
bundled by scripts/package.py, so only use an archive you built yourself.
"""
import argparse, hashlib, json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'exports'
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import bundled_roster,compact

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def assets(location,cast):
    paths=[k for name in cast for k in [f'exports/{name}/face.glb',
           *(f'web/public/characters/{name}/lod{i}.glb' for i in range(3))]]
    return {p:digest(location/p) for p in paths}

def performance_files(location,cast):
    """Include the skin and motion data that live outside the GLB."""
    result={}
    for name in cast:
        web=location/'web/public/characters'/name
        face=location/'exports'/name
        manifest=face/'face.json'
        spec=json.loads(manifest.read_text())
        maps=['wrinkles.png','blink.png']
        for field in ('orbitalAtlas','strainAtlas'):
            if field in spec:maps.append(spec[field]['file'])
        if 'lipAtlas' in spec:maps.extend(spec['lipAtlas'][k] for k in ('albedo','normal'))
        for key in maps:
            if key!=Path(key).name or not key.endswith('.png'):raise ValueError('Bad map path')
            checksum=digest(face/key)
            if checksum!=digest(web/key):raise ValueError(f'Portable and viewer maps differ for {name} {key}')
            result[(face/key).relative_to(location).as_posix()]=checksum
        metadata=[manifest,web/'asset.json']
        if json.loads((web/'asset.json').read_text()).get('fitting'):
            src=location/'sources'/name
            calibration=('compact-fit.json','compact-neutral.json') if compact(src) else ('identity.json','neutral-fit.json')
            metadata.extend([*(src/k for k in calibration),web/'fitting/index.json'])
        for path in metadata:
            doc=json.loads(path.read_text())
            canonical=json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
            result[path.relative_to(location).as_posix()]=hashlib.sha256(canonical).hexdigest()
    return result

def main():
    (ROOT/'.cache').mkdir(exist_ok=True)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=OUT/'thrum-replay.zip')
    parser.add_argument('--jobs',type=int,choices=(1,2,3),default=1,help='Concurrent LOD checks')
    parser.add_argument('--out',type=Path,default=OUT/'checks/replay.json')
    args=parser.parse_args()
    kit=args.archive
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache',prefix='replay-') as name:
        work=Path(name)
        with zipfile.ZipFile(kit) as z:
            for path in z.namelist():
                parts=Path(path).parts
                if Path(path).is_absolute() or any(p in ('.env','.cache','..','node_modules') for p in parts):
                    raise ValueError(f'Unexpected path {path}')
            z.extractall(work)
        sums=(work/'SHA256SUMS').read_text().splitlines()
        names={p.relative_to(work).as_posix() for p in work.rglob('*') if p.is_file()}
        if {line.split('  ',1)[1] for line in sums}!=names-{'SHA256SUMS'}:raise ValueError('Incomplete manifest')
        for line in sums:
            expected,file=line.split('  ',1)
            if digest(work/file)!=expected:
                raise ValueError('Bad SHA-256 for '+file)
        cast=bundled_roster(work)
        if {p.name for p in (work/'sources').iterdir()}!=set(cast):raise ValueError('Unexpected source data')
        (work/'node_modules').symlink_to(ROOT/'node_modules',target_is_directory=True)
        env={'PATH':os.environ['PATH'],'HOME':name,'TMPDIR':name,'THRUM_OFFLINE':'1','LANG':'en_US.UTF-8'}
        publication={}
        groom_matches={}
        for name in cast:
            sparse=compact(work/'sources'/name)
            flags=['--basic' if sparse else '--fitted','--offline','--jobs',str(args.jobs),'--no-blend']
            has_hair=(work/'sources'/name/'hair.json').is_file()
            if has_hair:flags+=['--hair','recipe']
            if not (work/'sources'/name/'retexture.glb').is_file():flags.append('--skip-retexture')
            command=[sys.executable,'-u','thrum.py','create',name,*flags]
            plan=json.loads(subprocess.check_output([*command,'--plan'],cwd=work,env=env))
            if plan['imageOutputs'] or plan['studioJobs'] or not plan['subjects'][0]['offlineReady']:
                raise ValueError(f'Incomplete offline package for {name}')
            subprocess.run(command,cwd=work,env=env,check=True)
            out=work/'exports'/name
            if has_hair:
                subprocess.run([sys.executable,'thrum.py','hair',name,'--verify'],cwd=work,env=env,check=True)
                base=Path('web/public/characters')/name/'hair'
                plates={p.name for root in (ROOT,work) for p in (root/base/'study').glob('*.jpg')}
                for file in [*(f'exports/{name}/hair/{k}' for k in ('guides.npz','roots.png','fibres.png')),
                             *((base/f'lod{i}.glb').as_posix() for i in range(3)),
                             *((base/file).as_posix() for file in ('roots.bin','strands.bin','manifest.json')),
                             *((base/'study'/k).as_posix() for k in sorted(plates))]:
                    groom_matches[file]=all((root/file).is_file() for root in (ROOT,work)) and digest(ROOT/file)==digest(work/file)
            run=json.loads((out/'run.json').read_text())
            receipt=json.loads((out/'published.json').read_text())
            if run['state']!='published' or run['result']!=receipt or receipt['expressions']!=(4 if sparse else 19):
                raise ValueError('Incomplete publication '+name)
            report=json.loads((out/'review/review.json').read_text())
            if sparse and len(report.get('motionPrior',{}).get('inferred',[]))!=15:
                raise ValueError('Missing motion estimates '+name)
            if report['evidence']!=receipt['evidence'] or receipt['review'] not in ('checked','inspect'):
                raise ValueError('Inconsistent reviewed build '+name)
            publication[name]=dict(review=receipt['review'],expressions=receipt['expressions'],
                                   imageOutputs=plan['imageOutputs'],studioJobs=plan['studioJobs'],
                                   evidence=receipt['evidence'],geometryChecks=len(report['geometry']))
        index=json.loads((work/'web/public/characters/catalog.json').read_text())
        original_catalog={row['id']:row for row in json.loads((ROOT/'web/public/characters/catalog.json').read_text())}
        guides={row['id']:row['pipeline']==original_catalog[row['id']]['pipeline'] for row in index}
        if not all(guides.values()):raise ValueError('Replayed build guide differs from the original')
        if {c['id'] for c in index if c['fitting']}!=set(cast):
            raise ValueError('Unexpected registered cast')
        original,new=assets(ROOT,cast),assets(work,cast)
        if set(original)!=set(new) or len(new)!=4*len(cast):
            raise ValueError('Expected a portrait and three character files per subject')
        matches={k:new[k]==original[k] for k in original}
        expected=performance_files(ROOT,cast)
        ancillary=performance_files(work,cast)
        consistent={path:ancillary.get(path)==expected.get(path) for path in sorted(ancillary.keys()|expected.keys())}
        report={'subjects':cast,'archive':kit.name,'archiveSHA256':digest(kit),'filesChecked':len(sums),
                'publication':publication,'rebuilt':new,'matches':matches,'hairMatches':groom_matches,'guideMatches':guides,
                'sidecars':ancillary,'sidecarMatches':consistent,
                'sidecarMethod':'SHA-256 of PNG bytes and canonical JSON. Portable and viewer maps must agree.'}
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(report,indent=2)+'\n')
        print('Rebuilt and verified',len(matches),'GLBs. Byte matches',sum(matches.values()),'of',len(matches))
        print('Performance maps and metadata',sum(consistent.values()),'of',len(consistent))
        if groom_matches:print('Hair assets',sum(groom_matches.values()),'of',len(groom_matches))
        if not all(matches.values()) or not all(consistent.values()) or not all(groom_matches.values()):
            print('Different outputs:',[k for k,v in {**matches,**consistent,**groom_matches}.items() if not v])
            raise SystemExit('Replayed assets differ')

if __name__=='__main__':
    main()
