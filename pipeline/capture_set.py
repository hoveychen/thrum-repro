"""Shared list of original observations. No models or service clients imported."""
import hashlib
import json
from pathlib import Path

# Distribution roster only. No fitting stage indexes this list.
SHOWCASE = ('ivar','mara','ren','orla')


def roster(names):
    """Validate an explicit selection. Never infer permission to ship extra sources."""
    import re
    if not isinstance(names,(list,tuple)) or not names:raise ValueError('Choose at least one subject')
    if not all(isinstance(s,str) and re.fullmatch('[a-z][a-z0-9_-]{0,62}',s) for s in names):
        raise ValueError('Invalid subject ID')
    if len(set(names))!=len(names):raise ValueError('Duplicate subject ID')
    return tuple(names)


def bundled_roster(root):
    path=Path(root)/'subjects.json'
    if not path.is_file():return SHOWCASE
    return roster(json.loads(path.read_text())['subjects'])


def public_receipt(path):
    """Stable Studio evidence. Omit private jobs, URLs and export metadata."""
    rec=json.loads(path.read_text())
    out={k:rec[k] for k in ('provider','images','config') if k in rec}
    if path.name=='volume.json' and 'hashes' in rec:
        out['hashes']=rec['hashes']
    out['sha256']=digest(path.with_suffix('.glb'))
    return (json.dumps(out,indent=2,sort_keys=True)+'\n').encode()


def input_digest(path):
    if path.name in ('target.json','retexture.json','volume.json') and path.with_suffix('.glb').is_file():
        return hashlib.sha256(public_receipt(path)).hexdigest()
    return digest(path)


FOUNDATION = ('front','views','compress','stretch','closed','normal','depth','mask','compress-normal','stretch-normal')
BASE_POINTS = ('front','concept','compress','stretch','closed','sculpt')
BASE_ANGLES = {'face':0,'west':90,'east':-90,'back':180,'obliqueLeft':47,'obliqueRight':-47}
EXTRA = {'left30': (30,0), 'right30':(-30,0), 'left60':(60,0), 'right60':(-60,0),
         'above':(0,27), 'below':(0,-25)}
CAMERAS = {**{k:(v,0) for k,v in BASE_ANGLES.items()}, **EXTRA}
# Material-only views have no face landmarks or contribution to the
# neutral geometry solve. Older projects can still bake without them.
MATERIAL = {'crown':(0,87)}
MATERIAL_FILES = tuple(f'scan/{k}{s}.png' for k in MATERIAL for s in ('','-normal'))
PINNA = tuple(f'scan/ears{k}.png' for k in ('','-normal','-depth'))
PINNA_GUIDES = ('scan/clay-ears.jpg','scan/clay-ears.json')
FRONT = ('closedSmile','gentle','full','laugh','parted','jaw','pucker','anger','surprise')
OBLIQUE = ('gentle','full','laugh','jaw','pucker','closedSmile','surprise','anger')
PROFILE = ('parted','full','jaw','pucker')
SPEECH = ('A','E','O','U','F','M')
FIELDS = ('full','full-oblique','jaw','jaw-oblique','gentle','laugh','pucker',
          'arches','stretch','mouth-study','lips-0','lips-1','lips-2')
LIPS = (('neutral','closedSmile','gentle','full','laugh','stretch'),
        ('parted','pucker','jaw','surprise','anger','compress'),SPEECH)
RIMS = {'profile':['neutral','full','parted','jaw','pucker','opposite'],
        'oblique':['neutral','full','gentle','laugh','jaw','pucker']}
EYE_POSES=('neutral','full','blink')
CROPS = ('lips-0','lips-1','lips-2','rim-oblique','rim-profile','eyes')
STILLS = (*FRONT,*SPEECH,*(k+'-oblique' for k in OBLIQUE),*(k+'-profile' for k in PROFILE))
OBSERVATIONS = (
    *(k for k in STILLS if k not in SPEECH),
    'speech0','speech1','arches','arches-mask','lip-detail','eye-detail',
    *(k+'-'+field for k in FIELDS for field in ('normal','depth') if (k,field)!=('stretch','normal')),
    *(k+'-mask' for k in CROPS[:3]),
    *(k+'-'+field for k in CROPS[3:5] for field in ('mask','normal','depth')),
)
SCAN = tuple(k+field for k in CAMERAS for field in ('','-normal','-mask','-depth'))
BASE_NORMALS = tuple(k+'-normal' for k in BASE_ANGLES if k!='face')
NEW_SCAN = tuple(k for k in SCAN if k not in BASE_ANGLES and k not in BASE_NORMALS)
# A resumed fitting pass must never quietly buy a missing base capture.
FIT_INPUTS = ('front.png','closed.png','compress.png','stretch.png','mouth-study.png',
              'target.glb','sculpt.points.json','scan/directUV.png',
              *(f'scan/{k}.png' for k in (*BASE_ANGLES,*BASE_NORMALS)))


def fitted_outputs():
    return [f'scan/{k}.png' for k in NEW_SCAN]+[f'performance/{k}.png' for k in OBSERVATIONS]+list(MATERIAL_FILES)+list(PINNA)


def missing_outputs(d):
    def split(f):
        if not f.startswith('performance/speech'):return False
        index=3*int(Path(f).stem[-1])
        return all((d/f'performance/{k}.png').is_file() for k in SPEECH[index:index+3])
    return [f for f in fitted_outputs() if not (d/f).is_file() and not split(f)]


def angle_files():
    return [f'scan/target-{k}.jpg' for k in CAMERAS]+[f'scan/{k}.png' for k in SCAN]


def motion_files():
    return [f'performance/{k}.png' for k in (*OBSERVATIONS,*CROPS,*SPEECH) if k not in ('speech0','speech1')]+[
        f'performance/{k}.json' for k in CROPS]


def landmarks():
    """Only oblique, grazing and overhead views may lack a detection."""
    for k in CAMERAS:
        if k!='back':yield 'scan/'+k,k!='face'
    for k in STILLS:
        yield 'performance/'+k,k not in FRONT+SPEECH


def fit_files():
    return angle_files()+motion_files()+[file+'.points.json' for file,_ in landmarks()]


def full_started(d):
    """Include partially completed extra cameras in the resume guard."""
    return any((d/k).exists() for k in ('identity.json','neutral-fit.json','performance','overrides.json',
               *(f'scan/{k}.png' for k in NEW_SCAN)))


def compact(d):
    from portrait_capture import photographic
    return photographic(d) and not full_started(d)


def compact_files():
    return list(FIT_INPUTS)+[k+'.points.json' for k in BASE_POINTS]+[
        f'scan/{k}.points.json' for k in BASE_ANGLES if k!='back']


def material_files(d):
    guides=[f'scan/{prefix}-{key}.jpg' for key in MATERIAL for prefix in ('target','clay')]
    return [k for k in [*MATERIAL_FILES,*guides,*PINNA,*PINNA_GUIDES] if (d/k).is_file()]


def originals(d):
    """Files for replay on disk or in a portable archive, excluding derived fits."""
    paths=fit_files()+material_files(d)+['performance/speech0.png','performance/speech1.png','scan/cameras.json','overrides.json']
    for f in paths:
        path=d/f
        if not path.is_file() and f in ('performance/speech0.png','performance/speech1.png','scan/cameras.json','overrides.json'):continue
        yield path
        if path.suffix=='.png' and path.stem not in CROPS and path.with_suffix('.json').is_file():
            yield path.with_suffix('.json')


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def validate(d,*,fitted=True):
    """Validate measurements, including all registered input-image dependencies.

    Images from other providers may be supplied directly without service receipts.
    Profiles can legitimately have no reliable face detection.
    """
    hashes={}
    def sha(path):
        if path not in hashes:hashes[path]=digest(path)
        return hashes[path]
    if fitted:
        missing=[f for f in fit_files() if not (d/f).is_file()]
        if missing:raise ValueError(d.name+' is missing observations. Run fit-capture or supply '+', '.join(missing))
    if fitted and any((d/k).is_file() for k in PINNA):
        missing=[k for k in PINNA+PINNA_GUIDES if not (d/k).is_file()]
        if missing:raise ValueError('Incomplete ear capture. Run fit-capture or supply '+', '.join(missing))
        info=json.loads((d/PINNA_GUIDES[1]).read_text())
        if not (55.<=info.get('widthMm',0)<=140. and info.get('angles')==[20.,84.] and info.get('sides')==[-1,1]):
            raise ValueError('Invalid ear guide framing.')
    projections=d/'scan/cameras.json'
    if projections.is_file():
        cal=json.loads(projections.read_text())
        for shot,rec in cal['views'].items():
            if shot not in CAMERAS:raise ValueError('Unknown view in '+str(projections))
            guide=d/'scan'/f'target-{shot}.jpg'
            if not guide.is_file() or sha(guide)!=rec['sha256']:
                raise ValueError(f'Guide changed for {shot}. Check {projections}')
    folders=[d,d/'scan',d/'performance']
    for folder in folders:
        for record in folder.glob('*.json'):
            image=record.with_suffix('.png')
            if not image.is_file():continue
            rec=json.loads(record.read_text())
            if rec.get('sha256') and sha(image)!=rec['sha256']:
                raise ValueError('Changed capture with an old receipt '+str(image))
            # Resolve only known local filenames. Never follow a path supplied by a receipt.
            for name,expected in rec.get('inputs',{}).items():
                if Path(name).name!=name:raise ValueError('Invalid input filename in '+str(record))
                files=[p/name for p in folders if (p/name).is_file()]
                if name=='male_casualsuit05_diffuse.png':
                    files.append(Path(__file__).resolve().parents[1]/'templates/clothes/male_casualsuit05'/name)
                if not any(p.is_file() and sha(p)==expected for p in files):
                    raise ValueError('Missing or changed input '+name+' for '+str(image))
    for stem,optional in landmarks():
        file=d/(stem+'.points.json')
        if not file.is_file() and not fitted:continue
        data=json.loads(file.read_text())
        image=d/(stem+'.png')
        pts=data.get('points',[])
        if (len(pts)!=478 and not (len(pts)==0 and optional)) or not image.exists() or data.get('sha256')!=sha(image):
            raise ValueError('Run fit_capture.py '+d.name+' measure again for '+str(file))
    return hashes


def validate_glb(path):
    """Check a manual Studio handoff before any more paid work is queued."""
    import struct
    def invalid():
        raise ValueError(f'Invalid binary glTF 2.0 sculpt: {path.name}')
    size=path.stat().st_size
    with path.open('rb') as f:
        if size<32:invalid()
        magic,version,length,n,tag=struct.unpack('<4sIII4s',f.read(20))
        if (magic,version,length,tag)!=(b'glTF',2,size,b'JSON') or not 0<n<=size-28 or n%4:invalid()
        try:doc=json.loads(f.read(n))
        except (ValueError,UnicodeError):invalid()
        if not isinstance(doc,dict) or not isinstance(doc.get('asset'),dict) or doc['asset'].get('version')!='2.0':invalid()
        if not doc.get('meshes'):invalid()
        payload,kind=struct.unpack('<I4s',f.read(8))
        if kind!=b'BIN\x00' or not payload or payload%4 or 28+n+payload!=size:invalid()


def local_plate_ready(path):
    return path.is_file() and path.with_suffix('.json').is_file()


def save_plate(path,sheet,metadata):
    """Write crop metadata before exposing pixels. Repair missing labels without changing a paid input."""
    import tempfile
    with tempfile.TemporaryDirectory(dir=path.parent,prefix='.plate-') as scratch:
        tmp=Path(scratch)/path.name
        sheet.save(tmp,format='PNG')
        if path.exists() and digest(path)!=digest(tmp):
            raise ValueError(f'Cannot reconstruct {path.name} with matching pixels. Check the source measurements.')
        labels=tmp.with_suffix('.json')
        labels.write_text(json.dumps(metadata,indent=2))
        labels.replace(path.with_suffix('.json'))
        if not path.exists():tmp.replace(path)
    return path


def save_points(file,record):
    import os
    pending=file.with_name('.'+file.name+'.'+str(os.getpid()))
    pending.write_text(json.dumps(record))
    pending.replace(file)

