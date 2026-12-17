"""Audit exported mouth corners against the registered lateral crops.

All distances are in model mm. The compact path instead reports deviation
from the shared estimator, labelled separately. Camera offsets cancel by
measuring inward from the end of the opening. No rescaling of the measured
gap or vertical rise is applied here.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from conform import conform
from corner_profile import INSET,CAMERAS,KEYS,targets
from corner_check import complete_corners,valid_corners,OPEN_TURNS
from capture_set import digest
from workflow import write


def measure(report,reference,*,baseline=False):
    result={}
    check=complete_corners if baseline else valid_corners
    if not check(report):raise ValueError('Incomplete or failed angle sweep')
    if not np.allclose(report['insetsMm'],INSET):raise ValueError('Different arc samples')
    for key,views in reference.items():
        for view,(target,_) in views.items():
            angle=int(CAMERAS[view])
            for side in (-1,1):
                row=report['byPose']['fit.'+key][str(side*angle)]
                if 'gapMm' not in row:continue
                gap=np.array(row['gapMm'])
                rise=np.array(row['riseMm'])
                name=f'{key}.{side*angle}'
                result[name]=dict(yaw=side*angle,pose=key,
                                  lipGapMm=gap.tolist(),targetMm=target[0].tolist(),
                                  gapMAEMm=round(float(np.mean(abs(gap-target[0]))),4),
                                  riseMAEMm=round(float(np.mean(abs(rise-target[1]))),4))
    return result


def compare(name,inputs,labels):
    fit=conform(name)
    refs={k:targets(fit,k) for k in KEYS}
    samples={}
    versions={}
    for path,label in zip(inputs,labels,strict=True):
        report=json.loads(path.read_text())[name]
        corners=report.get('corners',report)
        samples[label]=measure(corners,refs,baseline=label==labels[0])
        def support(field):
            return {k:{str(angle):corners['byPose'][k][str(angle)][field] for angle in (-90,90)}
                    for k in OPEN_TURNS}
        versions[label]=dict(mesh=report['glb'],report=digest(path),lod=report['lod'],
                             failures=corners['failures'],
                             backing=support('backing'),nearSide=support('nearSide'),
                             maxSplitMm=corners['maxSplitMm'],projections=corners['samples'])
    if len(set(q['lod'] for q in versions.values()))!=1:raise ValueError('Different levels of detail')
    common=sorted(set.intersection(*(set(rows) for rows in samples.values())))
    if not common:raise ValueError('No matching poses')
    for label,rows in samples.items():
        score=versions[label]
        for side in (-1,1):
            used=[rows[k] for k in common if rows[k]['yaw']*side>0]
            key='registeredSide' if side>0 else 'reflectedSide'
            score[key]={m:round(float(np.mean([v[m] for v in used])),4) for m in ['gapMAEMm','riseMAEMm']}
        score['samples']={k:rows[k] for k in common}
    return dict(subject=name,insetsMm=INSET.tolist(),pairs=len(common),
                target='estimated' if fit.identity.get('captureMode')=='compact' else 'lateral masks',
                versions=versions)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('name')
    a.add_argument('--reports',nargs='+',type=Path,required=True)
    a.add_argument('--labels',nargs='+',required=True)
    a.add_argument('--out',type=Path,required=True)
    o=a.parse_args()
    if len(set(o.labels))!=len(o.labels):raise ValueError('Duplicate label')
    data=compare(o.name,o.reports,o.labels)
    o.out.parent.mkdir(parents=True,exist_ok=True)
    write(o.out,data)
    print(o.name,data['target'],data['pairs'],[(k,v['registeredSide']) for k,v in data['versions'].items()])
