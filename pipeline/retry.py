"""Plan replacement of a registered observation without touching its parent build."""
import json
from pathlib import Path
import shutil
import tempfile
import re
import capture_set as cs


def photo(key):
    return {'neutral':'front.png','blink':'closed.png','compress':'compress.png',
            'stretch':'stretch.png','mouth-study':'mouth-study.png'}.get(key,'performance/'+key+'.png')


def graph():
    """A fixed graph, including locally cropped images without service receipts."""
    deps={}
    def add(child,*parents):
        deps.setdefault(child,set()).update(parents)
    for k in cs.CAMERAS:
        src=f'scan/{k}.png'
        add(src,'front.png',f'scan/target-{k}.jpg')
        for field in ('mask','depth','normal'):add(f'scan/{k}-{field}.png',src)
    for key in cs.MATERIAL:
        add('scan/'+key+'.png','scan/target-'+key+'.jpg','scan/clay-'+key+'.jpg',
            'scan/above.png','scan/back.png','scan/west.png','front.png')
        add('scan/'+key+'-normal.png','scan/'+key+'.png')
    for guide in cs.PINNA_GUIDES:
        add(guide,'target.glb','front.png','mask.png','scan/face.png','scan/face-mask.png',
            'scan/east-depth.png','scan/west-depth.png','scan/east-normal.png','scan/west-normal.png')
    add(cs.PINNA[0],*cs.PINNA_GUIDES,'front.png')
    for field in cs.PINNA[1:]:add(field,cs.PINNA[0])
    for key in cs.FRONT:add(photo(key),'front.png','mouth-study.png')
    for view,keys,guide in [('oblique',cs.OBLIQUE,'obliqueLeft'),('profile',cs.PROFILE,'west')]:
        for key in keys:add(photo(key+'-'+view),photo(key),'mouth-study.png','scan/'+guide+'.png')
    for i,k in enumerate(cs.SPEECH):
        sheet=photo('speech'+str(i//3))
        add(sheet,'front.png','mouth-study.png')
        add(photo(k),sheet)
    add(photo('arches'),'stretch.png','mouth-study.png',photo('full'))
    add(photo('arches-mask'),photo('arches'))
    for i,poses in enumerate(cs.LIPS):
        p='lips-'+str(i)
        add(photo(p),*map(photo,poses))
        add(photo(p+'-mask'),photo(p))
    for p in cs.FIELDS:
        for field in ('normal','depth'):
            if (p,field)!=('stretch','normal'):add(photo(p+'-'+field),photo(p))
    for view,poses in cs.RIMS.items():
        p='rim-'+view
        for key in poses:
            angle='west' if view=='profile' else 'obliqueLeft'
            src={'neutral':'scan/'+angle+'.png','opposite':'scan/east.png'}.get(key,photo(key+'-'+view))
            add(photo(p),src)
        for k in ('normal','depth','mask'):add(photo(p+'-'+k),photo(p))
    add(photo('eyes'),*map(photo,cs.EYE_POSES))
    add(photo('eye-detail'),photo('eyes'))
    add(photo('lip-detail'),photo('lips-0'))
    return deps


def plan(d,key):
    paid=set(cs.fitted_outputs())
    if key in [photo(k) for k in cs.SPEECH]:
        source=photo('speech'+str(cs.SPEECH.index(Path(key).stem)//3))
        raise ValueError(f'{key} is a local crop. Use {source} to request a new speech sheet.')
    if key not in paid:
        raise ValueError('Specify a fitted observation, such as performance/full.png. Base cameras and Tripo require a fresh subject.')
    deps=graph()
    omitted={key}
    while True:
        before=len(omitted)
        omitted.update(k for k,v in deps.items() if v&omitted)
        if len(omitted)==before:break
    captures=sorted((omitted&paid)|set(cs.missing_outputs(d)))
    return dict(replace=key,originalSha256=cs.digest(d/key) if (d/key).is_file() else None,
                local=sorted(omitted-paid),paidOutputs=captures,outputCount=len(captures),
                protectedParent=d.name)


def inputs(d):
    """Include observation files and sidecars only. No caches, credentials or inferred surfaces."""
    names={'recipe.json','concept.png','front.png','stretch.png','compress.png','closed.png',
           'normal.png','depth.png','mask.png','views.png','compress-normal.png','stretch-normal.png',
           'mouth-study-input.png','mouth-study.png','mouth-mask.png','stroma.png','hairmask.png',
           'weave.png','body.png','face.jpg','east.jpg','west.jpg','back.jpg','retexture.glb',
           'target.glb','sculpt.points.json','scan/original.jpg','scan/template.png','scan/directUV.png',
           'scan/cameras.json',*cs.fit_files(),*cs.material_files(d),*(f'scan/{k}.jpg' for k in cs.BASE_ANGLES),
           *(photo('speech'+str(i)) for i in range(2))}
    for name in sorted(names):
        p=d/name
        if not p.is_file():continue
        yield p
        if p.suffix in ('.glb','.png'):
            for ext in ('.json','.points.json'):
                if p.with_suffix(ext).is_file():yield p.with_suffix(ext)


def stage(d,key,new):
    """Copy inputs first, check integrity, then publish the new candidate atomically."""
    if not re.fullmatch('[a-z][a-z0-9_-]{0,62}',new):raise ValueError('Invalid subject name')
    dest=d.parent/new
    if dest.exists():raise ValueError('Choose an unused subject ID for the candidate')
    report=plan(d,key)
    skip={Path(k) for k in [*report['local'],*report['paidOutputs']]}
    skip.update(x.with_suffix(s) for x in list(skip) for s in ('.json','.points.json'))
    with tempfile.TemporaryDirectory(dir=d.parent,prefix='.retry-') as tmp:
        target=Path(tmp)/new
        target.mkdir()
        for p in sorted(set(inputs(d))):
            rel=p.relative_to(d)
            if rel in skip:continue
            if not p.resolve().is_relative_to(d.resolve()):raise ValueError('External input '+str(rel))
            out=target/rel
            out.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(p,out)
        cs.validate(target,fitted=False)
        if set(cs.missing_outputs(target))!=set(report['paidOutputs']):
            raise ValueError('Staged outputs differ from the plan')
        (target/'retry.json').write_text(json.dumps(report,indent=2)+'\n')
        if dest.exists():raise ValueError('Subject now exists')
        target.rename(dest)
    return report

