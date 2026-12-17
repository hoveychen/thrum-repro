"""Compare visible dental rows and soft tissue on consecutive builds.

Both heads are projected against the same registered enlargement of the
stretch study. This measures agreement with the image used to fit the
face. Hidden teeth and the physical accuracy of the arch are outside it.
"""
import argparse
from pathlib import Path
import numpy as np

from measure_fit import PX,parts,parse,region,conform
from check_oral_material import macro_regions,outline_overlap
from capture_set import digest
from workflow import read,write


REGIONS={'maxilla':2,'mandible':5,'tongue':4,'gingiva':3}


def compare(name,roots,labels,lod=0):
    fit=conform(name)
    study=fit.studies['stretch']
    files=('stretch.png','stretch.points.json','mouth-mask.png')
    inputs={k:digest(fit.d/k) for k in files}
    outputs={}
    for root,label in zip(roots,labels,strict=True):
        folder=root/'web/public/characters'/name
        for file,expected in inputs.items():
            previous=root/'sources'/name/file
            if digest(previous)!=expected:
                raise ValueError(f'{name} has a different {file} in {label}')
        meta=folder/'asset.json'
        asset=read(meta)
        head=folder/f'lod{lod}.glb'
        before=(digest(head),digest(meta))
        scale=asset['ipd']/(fit.cfg.get('pupilSpanMm',62.5)/100)
        frame=[0,fit.eye_y,fit.eye_z]-np.mean([eye[0] for eye in fit.eyes],0)
        center=np.array(asset['eye'])+frame*scale
        geom=dict(parse(head,parts))
        drawn,zero=region(fit,'stretch',study,geom,center,scale,labels_only=True)
        y,x=np.mgrid[:drawn.shape[0],:drawn.shape[1]]
        x=(x+.5-zero[0])/PX
        y=(zero[1]-y-.5)/PX
        masks=macro_regions(fit,study,x,y)
        if not masks:raise ValueError(f'No registered stretch labels for {name}')
        scores={k:outline_overlap(masks[k],drawn==material,x) for k,material in REGIONS.items()}
        if before!=(digest(head),digest(meta)):raise ValueError('Head changed during comparison')
        outputs[label]=dict(glb=before[0],asset=before[1],regions=scores)
    return dict(subject=name,pose='stretch',lod=lod,inputs=inputs,pixelsPerMm=PX,versions=outputs)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--roots',type=Path,nargs='+',required=True)
    a.add_argument('--labels',nargs='+',default=['Before','After'])
    a.add_argument('--lod',type=int,choices=(0,1,2),default=0)
    a.add_argument('--out',type=Path,required=True)
    o=a.parse_args()
    if len(set(o.labels))!=len(o.labels) or len(o.labels)!=len(o.roots):
        a.error('Supply one distinct label per root')
    reports={}
    for subject in o.names:
        report=reports[subject]=compare(subject,o.roots,o.labels,o.lod)
        for key in REGIONS:
            print(subject,key,*[v['regions'][key].get('row',{}).get('iou') for v in report['versions'].values()])
    o.out.parent.mkdir(parents=True,exist_ok=True)
    write(o.out,reports)
