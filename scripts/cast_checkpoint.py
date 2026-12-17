"""Cross-check the exported levels and their archived corner comparisons."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import digest
from corner_check import valid_corners,valid_lining
from workflow import write


def read(path):
    return json.loads(path.read_text())


def level(name,lod,earlier,out):
    base=ROOT/'exports'/name
    suffix=f'-lod{lod}' if lod else ''
    def file(kind):
        return base/'checks'/f'{kind}{suffix}.json'
    glb=f'lod{lod}.glb'
    mesh=digest(ROOT/'web/public/characters'/name/glb)
    versions=read(out/f'compare-published-{name}-{lod}.json')['versions']
    before,after=versions['Before'],versions['After']
    reports=[read(file(kind))[name] for kind in ('occlusion','contacts','surface')]
    occlusion,contacts,surface=reports
    if (mesh!=read(base/'published.json')['models'][glb] or mesh!=after['mesh']
            or any(r['glb']!=mesh for r in reports)
            or before['mesh']!=read(earlier)[name]['glb']
            or before['report']!=digest(earlier) or after['report']!=digest(file('occlusion'))):
        raise ValueError(f'{name} {glb} has inconsistent evidence')
    corners=occlusion['corners']
    sweep=contacts['sweptLining']
    if (not valid_corners(corners) or corners['failures'] or not valid_lining(sweep,corners)
            or surface['flags'] or contacts['intersections']):
        raise ValueError(f'{name} {glb} failed checks')
    speech=surface['sweptSpeech']
    return dict(mesh=mesh,level=lod,projections=corners['samples'],
                earlierFailures=len(read(earlier)[name]['failures']),failures=len(corners['failures']),
                gapMm=[v['registeredSide']['gapMAEMm'] for v in (before,after)],
                speechIntervals=speech['intervals'],speechPaths=speech['paths'],
                liningIntervals={k:x['intervals'] for k,x in sweep['controls'].items()},
                liningFlags=sweep['flagged'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--dir',required=True,type=Path)
    args=parser.parse_args()
    result={}
    for name in args.names:
        rows=[level(name,i,args.dir/f'before-{i}.json',args.dir) for i in range(3)]
        result[name]=dict(target=read(args.dir/f'compare-published-{name}-0.json')['target'],levels=rows)
        print(name,rows[0]['gapMm'],[r['earlierFailures'] for r in rows],[r['failures'] for r in rows])
    write(args.dir/'checkpoint.json',result)
