"""Audit neutral beard evidence and optionally build a private attachment test.

The early mesh uses only the first sculpt and frontal projection. It is
intentionally separate from the published head and full geometry checks.
"""
from pathlib import Path
import argparse,sys
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from beard import study,publish,line,verify
from capture_set import digest
from workflow import write


def preview(name,out):
    from anatomy import conform,head_mesh,face_shapes,skeleton
    from bake import bake_head
    from glb import Document
    from studies import resources
    if (out/'asset.json').exists():raise ValueError('Use a private study directory')
    fit=conform(name,prior=True)
    joints,_=skeleton(fit.v)
    mesh=head_mesh(fit,face_shapes(fit),joints)
    bake_head(fit,mesh,out,roots=False)
    doc=Document(joints,fit.eye_y,.1,name)
    doc.material('Skin',[1.]*3,.7,dict(base=out/'base.jpg',normal=out/'normal.jpg',orm=out/'orm.png'))
    doc.mesh(mesh)
    doc.write(out/'lod0.glb')
    beard=publish(fit,mesh,out)
    if not beard:raise ValueError('No supported short beard')
    span=fit.cfg.get('pupilSpanMm',62.5)
    info=dict(subject=name,stage='Unverified first sculpt',beard=beard,resources=resources(out),
              ipd=span*.001,pupilSpanMm=span,
              center=((fit.v[474]-[0,fit.eye_y,0])*.1).tolist())
    verify(out,info,fit.d)
    write(out/'preview.json',info)


def audit(name,out):
    src=ROOT/'sources'/name
    data=study(src)
    w=data['weight']
    base=data['rgb'][:,:,::-1].copy()
    density=np.repeat((w*255).astype('B')[:,:,None],3,axis=2)
    vectors=(base.astype('f')*.5).astype('B')
    axis=line(data['flow'])
    for y in range(5,w.shape[0],8):
        for x in range(5,w.shape[1],8):
            if w[y,x]<.22:continue
            u,v=np.rint(axis[y,x]*3.6).astype(int)
            cv2.line(vectors,(x-u,y-v),(x+u,y+v),(140,244,192),1,cv2.LINE_AA)
    band=np.hstack([base,density,vectors])
    cv2.imwrite(str(out/(name+'.jpg')),band,[cv2.IMWRITE_JPEG_QUALITY,96])
    report=dict(**data['report'],front=digest(src/'front.png'),landmarks=digest(src/'front.points.json'))
    print(name,report['active'],report['supportMm2'])
    return report


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--out',required=True,type=Path)
    a.add_argument('--preview',action='store_true')
    o=a.parse_args()
    o.out.mkdir(exist_ok=True,parents=True)
    reports={n:audit(n,o.out) for n in o.names}
    write(o.out/'support.json',reports)
    if o.preview:
        for name,value in reports.items():
            if value['active']:preview(name,o.out/name)
