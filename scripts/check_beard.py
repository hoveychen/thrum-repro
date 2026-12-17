"""Audit the entire facial hair layer against a published or private head."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from beard_motion import Anatomy,inspect,tracks,schedule_id,stride
from capture_set import digest
from workflow import write


def audit(folder,report,margin=0.):
    file=folder/('preview.json' if (folder/'preview.json').is_file() else 'asset.json')
    info=json.loads(file.read_text())
    path=folder/'beard.bin'
    mesh=folder/'lod0.glb'
    meta=info['beard']
    if digest(path)!=meta['sha256'] or digest(mesh)!=meta['mesh']:
        raise ValueError('Different head or facial hair stream')
    rows=np.fromfile(path,dtype='<f4').reshape(meta['count'],stride(meta['format']))
    model=Anatomy(mesh,info['pupilSpanMm']/info['ipd'])
    cases=tracks(info.get('subject',{}).get('performance')!='quiet' if
                 isinstance(info.get('subject'),dict) else True)
    failed,data=inspect(model,rows,cases,margin=margin,version=meta['format'])
    data.update(sha256=digest(path),mesh=digest(mesh),schedule=schedule_id(cases),
                stage=info.get('stage','showcase candidate'))
    write(report,data)
    print(report,data['shaftIntervals'],'shaft intervals,',data['flaggedRoots'],'roots flagged,',
          data['contacts'],'contacts')
    return not failed.any()


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('folder',type=Path)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--margin',type=float,default=0.)
    args=a.parse_args()
    if not audit(args.folder,args.out,args.margin):raise SystemExit(1)
