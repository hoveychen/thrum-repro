"""Audit mask registration, follicle placement and ear contact in the capture cameras."""
from pathlib import Path
import argparse,sys
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from hair_growth import camera
from scalp_reference import files as validate_growth
from hair_plates import ear_views
from hair_anatomy import Ears
from hair_segments import Surface
from hair_intersections import split
from exported import parse
from capture_set import roster,digest
from workflow import read,write


def show(name,o):
    # All three pieces must belong to the same build. A staged character can
    # have a different mesh from the one currently published under this ID.
    work=o.work.resolve()
    plate=work/'sources'/name/'hair'
    face=work/'exports'/name/'face.glb'
    data=face.parent/'hair'
    record=read(data/'hair.json')
    if record['subject']!=name or record['inputs'].get(face.relative_to(work).as_posix())!=digest(face):
        raise ValueError('Mismatched portable head for '+name)
    validate_growth(plate.parent,face)
    mask=plate/'scalp-mask.png'
    if record['recipe']['growth'] and record['runtime']['growth']!=digest(mask):
        raise ValueError('Changed scalp mask for '+name)
    eye=camera(face)[0]
    v,tri,_=dict(parse(face,['Face'],neutral=True))['Face']
    v=(v-eye)*1000
    ears=Ears(face,v,tri)
    if record['runtime'].get('anchors') and not o.guides:
        from hair_strands import decode,positions,verify_files
        from types import SimpleNamespace
        profile=record['runtime']
        published=work/'web/public/characters'/name/'hair'
        verify_files(published,profile)
        pins,_,tex,_=decode(published,profile)
        head=SimpleNamespace(tri=tri,v=v,head=np.asarray(record['headMeters']),eye=np.asarray(record['eyeMeters']))
        p=positions(head,profile,pins,tex)
        roots=p[:,0]
        root_pins=pins[profile['anchors']['guides']:]
        src=ears.pinna[root_pins[:,0]]
        kind='strands'
    else:
        if digest(data/'guides.npz')!=record['files']['guides.npz']:
            raise ValueError('Changed guide roots for '+name)
        with np.load(data/'guides.npz',allow_pickle=False) as g:
            roots=g['points'][:,0]
            from hair_skin import pack
            root_pins=pack(g['triangle'],g['bary'])
            p=split(g['points'],4)
            src=ears.pinna[g['triangle']]
            kind='guides'
    surf=Surface(v,tri)
    h,r=surf.test(p[:,:-1],p[:,1:])
    h[:,0],r[:,0]=surf.test(p[:,0],p[:,1],.01)
    hits=(h>=0)
    intersections=p[:,:-1][hits]+np.diff(p,axis=1)[hits]*r[hits][:,None]
    result,tiles=ear_views(face,plate,v,tri,ears,roots,src,intersections,pins=root_pins,cells=h[hits])
    print(name,result,flush=True)
    return dict(name=name,kind=kind,roots=len(roots),onEar=int(src.sum()),crossings=int(hits.sum()),
                growthUsed=record['recipe']['growth'],scalpSHA256=digest(mask),faceSHA256=digest(face),
                rootSHA256=profile['anchors']['sha256'] if kind=='strands' else record['files']['guides.npz'],
                views=result),np.hstack(tiles)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--work',type=Path,default=ROOT,help='Project root containing the matching head, scalp studies and groom')
    a.add_argument('--guides',action='store_true',help='Plot editable guide roots instead of the full strand population')
    a.add_argument('--out',type=Path,default=ROOT/'proof/58-hair/ear-fit/roots.jpg')
    o=a.parse_args()
    o.out.parent.mkdir(parents=True,exist_ok=True)
    data,tiles=zip(*(show(n,o) for n in roster(o.names)))
    cv2.imwrite(str(o.out),np.vstack(tiles),[cv2.IMWRITE_JPEG_QUALITY,96])
    write(o.out.with_suffix('.json'),list(data))
