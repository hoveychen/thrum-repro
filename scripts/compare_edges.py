"""Audit portrait edges from two matched hair_transmission runs.

Use the original foregrounds and the landmark carrier with no hair.
A foreground, background or camera substitution invalidates the pair.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import digest
from hair_edge import measure,residual,source
from workflow import write


def verify_light(path,expected):
    if digest(path)!=expected:raise ValueError('Foreground changed '+str(path))
    light=path.with_name(path.stem+'-light.png')
    with Image.open(path) as raw:
        frame=raw.convert('RGBA')
    background=Image.new('RGBA',frame.size,'#edebe6')
    background.alpha_composite(frame)
    with Image.open(light) as displayed:
        if not np.array_equal(displayed.convert('RGB'),background.convert('RGB')):
            raise ValueError('Background or composite changed '+str(light))
    return light


def sample(folder,name):
    report=json.loads((folder/'transmission.json').read_text())
    if report['subject']!=name:raise ValueError('Mismatched subject')
    mode='cards' if report['lod'] else 'all'
    angles=list(dict.fromkeys(r['angle'] for r in report['views']))
    if 0. not in angles:raise ValueError('Missing front camera')
    idx=angles.index(0.)
    rows=[r for r in report['views'] if r['angle']==0. and r['mode']==mode]
    if len(rows)!=1:raise ValueError('Expected one frontal groom')
    row=rows[0]
    bare=verify_light(folder/f'{idx}-bare.png',row['bare'])
    frame=verify_light(folder/f'{idx}-{mode}.png',row['sha256'])
    framing={k:report[k] for k in ('size','wind','light','lod','lensMm','mask')}
    assets={k:report[k] for k in ('head','cards','strands')}
    assets.update(foreground=row['sha256'],bare=row['bare'])
    return framing,assets,measure(frame,bare),measure(frame,bare,contour=True)


def compare(name,archive,current,before,after):
    a=archive/'sources'/name
    b=current/'sources'/name
    if not (b/'hairmask.png').is_file():return dict(reason='No registered portrait hair mask')
    files=('concept.png','concept.points.json','hairmask.png')
    hashes={k:digest(b/k) for k in files}
    if any(hashes[k]!=digest(a/k) for k in files):raise ValueError('The hair reference has changed')
    photo=source(b)
    if not any(photo.values()):return dict(reason='Insufficient contrast or visible background')
    reference=source(b,contour=True)
    records=[sample(d/name,name) for d in (before,after)]
    if records[0][0]!=records[1][0]:raise ValueError('Inconsistent comparison cameras or masks')
    for root,(_,assets,_,_) in zip((archive,current),records):
        public=root/'web/public/characters'/name
        lod=f"lod{records[0][0]['lod']}.glb"
        check={'head':public/lod,'cards':public/'hair'/lod}
        if assets.get('strands'):check['strands']=public/'hair'/'strands.bin'
        if any(assets[k]!=digest(path) for k,path in check.items()):
            raise ValueError('Stale hair or head for '+name)
    rows={}
    for side in ('left','right'):
        shape=residual(reference[side],*[item[3][side] for item in records])
        samples=[]
        if shape:
            paths=[reference[side],*[item[3][side] for item in records]]
            use=np.logical_and.reduce([path[2] for path in paths])
            samples=np.stack([paths[0][0],*[r for _,r,_ in paths]],1)[use].round(3).tolist()
        rows[side]=dict(photo=photo[side],before=records[0][2][side],after=records[1][2][side],
                        rowsMm=samples,
                        outline=dict(rows=shape['rows'],before=shape['errors'][0],
                                     after=shape['errors'][1]) if shape else None)
    return dict(reference=hashes,camera=records[0][0],before=records[0][1],after=records[1][1],sides=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--current',type=Path,default=ROOT)
    p.add_argument('--before',type=Path,required=True)
    p.add_argument('--after',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    result={}
    for name in args.names:
        item=compare(name,args.archive,args.current,args.before,args.after)
        result[name]=item
        print(name,item.get('reason') or {k:v['outline'] for k,v in item['sides'].items()})
    write(args.out,dict(
        columns=['distanceBelowPupils','portraitRadius','beforeRadius','afterRadius'],
        method='The dense edge uses common valid heights in the pupil frame with 67 mm canonical pupil separation. '
               'Positive bias means a wider cut. Contrast samples the strip from 2 to 11.2 mm outside each dense edge. '
               'It depends on illumination. These are fitted images and proxy measurements of visible detail.',
        subjects=result))
