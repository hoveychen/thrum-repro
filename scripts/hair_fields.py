"""Measure how much generated depth and normals add to a registered RGB groom.

Both solves see identical mesh geometry, lossless colours, calibration, scalp,
seed and lighting. Compare the projected *visible* directions in the same pixels.
The fitted views are training observations, so the scores measure agreement
with those views only. With --render, also compare the final WebGL images.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from base import unit
from capture_set import digest,roster
from hair import config,checks
from hair_coverage import visible
from hair_fit import Scalp
from hair_guides import guides,sample,define_locks
from hair_drape import dress
from hair_orientation import image_field,line,stroke_map
from hair_volume import VIEWS
from workflow import read,write


def project(view,points,head):
    """Splat the closest visible line votes, independent of vertex indices."""
    h,w=head.shape
    xy,z=view.xy(points)
    tangent=np.gradient(xy,axis=1)
    speed=np.linalg.norm(tangent,axis=-1)
    i,j=np.rint(xy).astype(int).transpose(2,0,1)
    good=(i>=0)&(i<w)&(j>=0)&(j<h)&(speed>.04)
    i,j,z=i[good],j[good],z[good]
    in_front=z>=head[j,i]-.2
    depth=np.full((h,w),-1.e5,'f')
    np.maximum.at(depth,(j[in_front],i[in_front]),z[in_front])
    top=cv2.dilate(depth,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    distance=np.maximum(top[j,i]-z,0.)
    weight=in_front*speed[good]*np.exp(-.5*(distance/2.5)**2)
    x,y=unit(tangent[good]).T
    # Double angles before filtering so opposite tangent signs agree.
    field=np.zeros((h,w,3),'f')
    np.add.at(field,(j,i),np.c_[x*x-y*y,2*x*y,np.ones_like(x)]*weight[:,None])
    field=cv2.GaussianBlur(field,(0,0),2.65)
    return field[:,:,:2]/np.maximum(.05,field[:,:,2:])


def common_region(view,a,b):
    rgb=image_field(view.color,view.mask)
    use=(view.reliable>.85)&(np.linalg.norm(rgb,axis=-1)>.38)
    for f in (a,b):use&=np.linalg.norm(f,axis=-1)>.19
    if use.sum()<200:raise ValueError('Too little common texture for projected angle comparison')
    target=line(rgb[use])
    scores=[]
    for f in (a,b):
        dot=np.sum(target*line(f[use]),axis=-1)
        scores.append(np.degrees(np.arccos(np.clip(abs(dot),0.,1.))))
    return rgb,use,np.array(scores)


def diagram(view,fields,mask,file):
    frames=[]
    for field,title in zip(fields,('Reference','RGB + mesh','RGB + mesh + maps')):
        im=stroke_map(view.color,field,mask,stride=17)
        cv2.rectangle(im,(0,0),(im.shape[1],64),(32,34,36),-1)
        cv2.putText(im,title,(19,43),cv2.FONT_HERSHEY_SIMPLEX,1.05,(243,226,194),2,cv2.LINE_AA)
        frames.append(im)
    if not cv2.imwrite(str(file),np.hstack(frames)[:,:,::-1]):
        raise OSError('Could not write '+str(file))


def anchor_digest(path,guides):
    """Canonical hash of complete 8-byte pins, independent of guide assignment."""
    data=np.fromfile(path,dtype='<u8',offset=8*guides)
    return hashlib.sha256(np.sort(data).tobytes()).hexdigest()


def preview(s,g,name,assets):
    """Build only the detail level used by the private orthographic capture."""
    from hair_cards import atlas,build_level,root_map
    from hair_strands import build,write_roots,write_strands
    public=assets/name/'hair'
    public.mkdir(parents=True)
    file=public/'lod0.glb'
    tex=assets/'fibres.png'
    atlas(s,g,tex)
    root_map(s,g,assets/'roots.png')
    level=build_level(s,g,tex,file,0)
    item=next(x for x in read(ROOT/'web/public/characters/catalog.json') if x['id']==name)
    h=item['hair']
    h.update(style=s.cfg['style'],color='#'+bytes(s.rgb).hex(),wind=s.cfg['wind'],silver=s.cfg['silver'])
    h.pop('variants',None)
    h['levels'][0]=level['triangles']
    cloud=build(s,g)
    h['anchors']=write_roots(s,g,cloud,public)
    h['strands']=write_strands(s,g,cloud,public)
    h['resources'].update({'roots.bin':h['anchors']['sha256'],'strands.bin':h['strands']['sha256'],
                           'lod0.glb':digest(file)})
    write(assets/'catalog.json',[item])
    # Children are grouped by their nearest guide. A change of observed
    # strokes reorders records even when every scalp attachment is identical.
    return dict(roots=h['anchors']['sha256'],strands=h['strands']['sha256'],count=h['anchors']['strands'],
                attachments=anchor_digest(public/'roots.bin',h['anchors']['guides']))


def capture(name,s,pair,dest,url):
    from hair_compare import run
    from hair_reprojection import study
    folders=[dest/'rgb',dest/'maps']
    rows=[]
    for out,g in zip(folders,pair):
        with tempfile.TemporaryDirectory(dir=ROOT/'.cache',prefix='compare-guidance-') as tmp:
            assets=Path(tmp)
            rows.append(preview(s,g,name,assets))
            opts=SimpleNamespace(names=[name],size=1220,out=out,angles=[],modes=['all'],
                                 light='Capture',isolated=True,gate=354.,url=url)
            run(opts,assets)
    if rows[0]['attachments']!=rows[1]['attachments']:raise ValueError('Different strand roots in map comparison')
    camera=dest/'calibration.json'
    write(camera,{k:s.volume.stats[k] for k in ('originMm','maps')})
    study(name,folders,['RGB and mesh','RGB, mesh and depth / normal hints'],dest,camera)
    runtime=read(ROOT/'web/public/characters'/name/'hair/manifest.json')
    return dict(rgb=rows[0],maps=rows[1],identicalStrandRoots=True,
                matchesPublished=rows[1]['strands']==runtime['strands']['sha256'] and
                                 rows[1]['roots']==runtime['anchors']['sha256'])


def compare(name,dest,render=False,url=None):
    d=ROOT/'sources'/name
    cfg=config(d)
    if not cfg['maps']:raise ValueError(f'{name} needs all four views and maps')
    s=Scalp(d,ROOT/'exports'/name/'face.glb',cfg)
    dest.mkdir(exist_ok=True,parents=True)
    print(name,'building paired solves',flush=True)
    a=dress(s,define_locks(s,s.volume.reconstruct(s,perception=False)))
    b=guides(s)
    for x,y in ((a.triangle,b.triangle),(a.bary,b.bary),(a.points[:,0],b.points[:,0])):
        if not np.array_equal(x,y):raise ValueError('Guide roots changed between conditions')
    paths=[]
    report=dict(subject=name,identicalGuideRoots=True,guideCount=len(a.points),perView={},
                checks=[checks(s,g) for g in (a,b)],
                notes='Common visible pixels on the fitted source views. Lower unsigned angular error is better.')
    for g in (a,b):
        # A dense arc-length sampling avoids coupling the votes to control spacing.
        paths.append(sample(g.points,np.linspace(0,1,481)))
    sums=np.zeros(2)
    pixels=0
    for key,v in zip(VIEWS,s.volume.views):
        head=visible(s,v)
        fields=[project(v,p,head) for p in paths]
        rgb,use,errors=common_region(v,*fields)
        pixels+=errors.shape[1]
        sums+=errors.sum(axis=1,dtype=float)
        left,right=errors.mean(axis=1)
        report['perView'][key]=dict(commonPixels=int(use.sum()),rgbDegrees=round(float(left),3),
                                    mapsDegrees=round(float(right),3))
        if key in ('face','west'):diagram(v,[rgb,*fields],use,dest/(key+'-field.jpg'))
    report.update(volumeDegrees=round(sums[0]/pixels,3),mapsDegrees=round(sums[1]/pixels,3))
    if render:report['render']=capture(name,s,(a,b),dest,url)
    write(dest/'field.json',report)
    print(name,report['volumeDegrees'],report['mapsDegrees'],flush=True)
    return report


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--out',type=Path,default=ROOT/'proof/58-hair/reference')
    a.add_argument('--render',action='store_true',help='Measure the final individual strands in a local viewer')
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    args=a.parse_args()
    for name in roster(args.names):
        compare(name,args.out/name,args.render,args.url)
