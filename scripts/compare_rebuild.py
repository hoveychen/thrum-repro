"""Assemble an offline, pose-matched rebuild comparison from two recorded runs.

Use hair_transmission.py with the same angles, lens and wind for both runs.
Use mouth_sequence.py --camera-from OLD for the second close-up pass.
Original PNGs, input camera settings and controls remain available for review.
"""
import argparse,json,math,shutil,subprocess,sys
from pathlib import Path
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import roster,digest
from workflow import read,write
from plate import plate


def same(pair,keys):
    for k in keys:
        if pair[0][k]!=pair[1][k]:
            raise ValueError(f'Mismatched {k}')


def picture(folder,file,sha,size,dest):
    if Path(file).name!=file or Path(file).suffix!='.png':
        raise ValueError('Expected one local PNG filename')
    path=folder/file
    if digest(path)!=sha:raise ValueError('Changed frame '+str(path))
    with Image.open(path) as frame:
        if frame.size!=size:raise ValueError('Wrong frame size on '+str(path))
    if not dest.is_file() or digest(dest)!=sha:
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
    return dest.name


LINING_KEYS={prefix+joint for prefix in ('__lining_','__liningArc_')
             for joint in ('jaw','hinge','laugh','stretch','A','E')}|{
                 '__liningEnd_A','__liningLead_A','__liningTurn_A','__liningEase_A',
                 '__blade_E','__bladeArc_E'}


def paired_mouth(records):
    same(records,('subject','mode','lighting','width','height','camera'))
    a,b=records
    if a['poses'].keys()!=b['poses'].keys():raise ValueError('Different pose sets')
    controls={}
    for pose,left in a['poses'].items():
        right=b['poses'][pose]
        same((left,right),('source',))
        controls[pose]=left['controls'],right['controls']
        angles=[x['yaw'] for x in left['frames']]
        if len(set(angles))!=len(angles) or not angles:raise ValueError('Missing or repeated yaw')
        if angles!=[x['yaw'] for x in right['frames']]:raise ValueError('Different mouth views')
        if not all(isinstance(angle,int) for angle in angles):raise ValueError('Expected whole degrees')
    paired_controls(controls)


def paired_controls(controls):
    """Compare two resolved rigs under the exact same public input."""
    changed={}
    for pose,(before,after) in controls.items():
        # Older GLBs lack the derived inner-cheek channels. Every original
        # public and internal coefficient must still agree exactly.
        if before!=after:
            added=after.keys()-before.keys()
            if not added or added-LINING_KEYS or before!={k:v for k,v in after.items() if k not in added}:
                raise ValueError('Mismatched controls for '+pose)
            changed[pose]={k:v for k,v in after.items() if not k.startswith('__')}
    if changed:
        # Verify the coefficients against the shipped rig, including weak
        # activations during transitions. Preserve both original records.
        js="""import {resolveMouth} from './web/performance.js'
        import {readFileSync} from 'node:fs'
        const inputs=JSON.parse(readFileSync(0,'utf8'))
        for(const [k,v] of Object.entries(inputs)) inputs[k]=resolveMouth(v)
        process.stdout.write(JSON.stringify(inputs))"""
        expected=json.loads(subprocess.check_output(['node','--input-type=module','-e',js],
                            input=json.dumps(changed).encode(),cwd=ROOT))
        for pose in changed:
            if expected[pose]!=controls[pose][1]:
                raise ValueError('Incorrect derived controls for '+pose)


def paired_hair(records):
    same(records,('subject','size','wind','light','lod','lensMm','mask'))
    def sequence(log):
        result=[(v['mode'],v['angle']) for v in log['views']]
        if len(set(result))!=len(result):raise ValueError('Repeated hair view')
        if ('all',0.) not in result:raise ValueError('Include the frontal groom')
        return result
    views=sequence(records[0])
    if views!=sequence(records[1]):raise ValueError('Different hair views')
    return views


def transmission(front):
    """Compare like regions. A missing side has no valid sample in one build."""
    method='portrait' if all(f.get('portrait') for f in front) else 'interior'
    def percent(key):
        readings=[]
        for frame in front:
            data=frame.get(key)
            if not data:
                readings.append(None)
                continue
            value=data['transmission']
            if not 0<=value<=1 or data['pixels']<=0:raise ValueError('Invalid transmission sample')
            readings.append(round(100.*value,3))
        return readings
    fields={}
    if method=='portrait':
        for key in ('left','right'):
            pair=percent(key)
            if None not in pair:fields[key]=pair
    return dict(region=method,transmission=percent(method),sides=fields)


def study_crop(root,pose,yaw,record):
    """Unaltered capture pixels. Only list genuinely observed directions."""
    if record['poses'][pose]['source']!='capture':return
    if yaw==0:
        stem=root/('front' if pose=='neutral' else 'stretch') if pose in ('neutral','stretch') else root/'performance'/pose
        png=stem.with_suffix('.png')
        marks=stem.with_suffix('.points.json')
        if not (png.is_file() and marks.is_file()):return
        doc=read(marks)
        if digest(png)!=doc['sha256']:raise ValueError('Stale landmarks for '+pose)
        p=doc['points']
        x,y=((p[13][i]+p[14][i])*.5 for i in (0,1))
        camera=record['camera']
        h=math.dist(p[468][:2],p[473][:2])*camera['heightMm']/camera['pupilSpanMm']
        w=h*record['width']/record['height']
        with Image.open(png) as im:
            box=[max(0,round(x-w/2)),max(0,round(y-h/2)),min(im.width,round(x+w/2)),min(im.height,round(y+h/2))]
    elif yaw in (47,90):
        stem=root/'performance'/('rim-profile' if yaw==90 else 'rim-oblique')
        png=stem.with_suffix('.png')
        index=stem.with_suffix('.json')
        if not (index.is_file() and png.is_file()):return
        entry=read(index).get(pose)
        if not entry or entry['mirror']:return
        box=entry['cell']
    else:return
    with Image.open(png) as im:
        x,y,r,b=box
        if not (0<=x<r<=im.width and 0<=y<b<=im.height):raise ValueError('Invalid mouth crop')
        crop=im.crop(box)
    return crop,dict(source=png.relative_to(root).as_posix(),input=digest(png),box=box)


def studies(root,out,record,poses):
    table={}
    for i,pose in enumerate(poses):
        angles={}
        for yaw in pose['angles']:
            result=study_crop(root,pose['label'],yaw,record)
            if result is None:continue
            crop,info=result
            path=out/f'study-{i}-{yaw}.png'
            crop.save(path)
            angles[str(yaw)]=dict(info,file=path.name,sha256=digest(path))
        if angles:table[pose['label']]=angles
    write(out/'studies.json',table)
    return {k:{angle:info['file'] for angle,info in views.items()} for k,views in table.items()}


def collect(opts,name):
    folder=opts.out/'pairs'/name
    heads=[q/name for q in opts.hair]
    hair=[read(p/'transmission.json') for p in heads]
    mouth=[read(p/(name+'.json')) for p in opts.mouth]
    paired_mouth(mouth)
    views=paired_hair(hair)
    for h,m in zip(hair,mouth):
        if h['subject']!=name or m['subject']!=name or h['head']!=m['mesh'] or h['lod']!=0:
            raise ValueError('Mismatched portrait and mouth assets for '+name)
    if opts.characters and digest(opts.characters/name/'lod0.glb')!=hair[-1]['head']:
        raise ValueError('Different published head for '+name)
    angles=[]
    head_dirs=['earlier','rebuilt']
    for j,key in enumerate(head_dirs):
        out=folder/key
        out.mkdir(parents=True,exist_ok=True)
        used=[]
        for p,(mode,yaw) in enumerate(views):
            if mode!='all':continue
            i=len(angles) if j==0 else angles.index(yaw)
            if j==0:angles.append(yaw)
            file=f'{i}-all.png'
            picture(heads[j],file,hair[j]['views'][p]['sha256'],(hair[j]['size'],)*2,out/file)
            record=hair[j]['views'][p]
            picture(heads[j],f'{i}-bare.png',record['bare'],(hair[j]['size'],)*2,out/f'{i}-bare.png')
            used.append(record)
        for k,pose in enumerate(mouth[j]['poses'].values()):
            for f in pose['frames']:
                f['file']=picture(opts.mouth[j],f['file'],f['sha256'],(mouth[j]['width'],mouth[j]['height']),
                                  out/f'{k}-{f["yaw"]}.png')
        write(out/'mouth.json',mouth[j])
        write(out/'hair.json',{**hair[j],'views':used})
    source=opts.sources/name/'concept.png'
    if source.is_file():shutil.copyfile(source,folder/'concept.png')
    poses=[dict(label=k,angles=[f['yaw'] for f in p['frames']],source=p['source'])
           for k,p in mouth[1]['poses'].items()]
    front=[r['views'][views.index(('all',0.))] for r in hair]
    return dict(name=name,angles=[round(math.degrees(v)) for v in angles],poses=poses,
                studies=studies(opts.sources/name,folder,mouth[1],poses),
                source=digest(source) if source.is_file() else None,wind=hair[0]['wind'],
                lens=hair[0]['lensMm'],light=hair[0]['light'],mode=mouth[0]['mode'],
                closeLight=mouth[0]['lighting'],**transmission(front),
                size=hair[0]['size'],width=mouth[0]['width'],height=mouth[0]['height'],
                builds=[v['head'] for v in hair])


def summary_boards(opts,subjects):
    for item in subjects:
        name=item['name']
        if not item['source']:continue
        files=[opts.sources/name/'concept.png']
        for d in opts.hair:
            doc=read(d/name/'transmission.json')
            index=[q['angle'] for q in doc['views'] if q['mode']=='all'].index(0.)
            path=d/name/f'{index}-all.png'
            frame=Image.open(path).convert('RGBA')
            bg=Image.new('RGBA',frame.size,'#edebe6')
            bg.alpha_composite(frame)
            tile=opts.out/'pairs'/name/('portrait-'+str(len(files))+'.png')
            bg.convert('RGB').save(tile)
            files.append(tile)
        # Match the aspect of the square viewport. Letterbox tall concepts.
        ref=Image.open(files[0]).convert('RGB')
        concept=opts.out/'pairs'/name/'casting.png'
        ImageOps.pad(ref,(item['size'],)*2,color='#edebe6').save(concept)
        plate(opts.out/(name+'.jpg'),[[concept,*files[1:]]],
              ['Casting','Earlier build','Rebuilt'],aspect=1.,width=666)
        sheets={'corners':(('full',90),('full',47),('laugh',-47),('stretch',0)),
                'speech':(('A',90),('A',0),('surprise',-90),('opening.12',47),('speech5',0))}
        for label,views in sheets.items():
            crops=[]
            for pose,yaw in views:
                for k,entry in enumerate(item['poses']):
                    if entry['label']==pose and yaw in entry['angles']:
                        crops.append([opts.out/'pairs'/name/d/f'{k}-{yaw}.png' for d in ('earlier','rebuilt')])
            if crops:
                plate(opts.out/(name+'-'+label+'.jpg'),crops,['Earlier build','Rebuilt'],
                      aspect=item['width']/item['height'],width=640)
        rows=[]
        folder=opts.out/'pairs'/name
        for pose,yaw in (('full',90),('full',47),('jaw',90),('jaw',47),('stretch',0)):
            capture=item['studies'].get(pose,{}).get(str(yaw))
            if not capture:continue
            k=next(i for i,v in enumerate(item['poses']) if v['label']==pose)
            # Pad the study for the contact sheet only. Leave its native crop
            # in the interactive page and keep both renders pixel matched.
            study=folder/('board-'+capture)
            with Image.open(folder/capture) as src:
                ImageOps.pad(src.convert('RGB'),(item['width'],item['height']),color='#171b1e').save(study)
            rows.append([study,*[folder/d/f'{k}-{yaw}.png' for d in ('earlier','rebuilt')]])
        if rows:
            plate(opts.out/(name+'-study.jpg'),rows,['Capture crop  /  approximate view','Earlier build','Rebuilt'],
                  aspect=item['width']/item['height'],width=556)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--mouth',type=Path,nargs=2,required=True,metavar=('OLD','NEW'))
    parser.add_argument('--hair',type=Path,nargs=2,required=True,metavar=('OLD','NEW'))
    parser.add_argument('--characters',type=Path,default=ROOT/'web/public/characters')
    parser.add_argument('--sources',type=Path,default=ROOT/'sources')
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    opt.out=opt.out.resolve()
    data=[collect(opt,n) for n in roster(opt.names)]
    summary_boards(opt,data)
    write(opt.out/'comparison.json',data)
    source=Path(__file__).with_name('rebuild.html').read_text()
    page=source.replace('/*DATA*/',json.dumps(data,allow_nan=False).replace('<',r'\u003c'))
    (opt.out/'index.html').write_text(page)
    for d in data:
        print(d['name'],len(d['angles']),'head angles',sum(len(p['angles']) for p in d['poses']),'mouth views')


if __name__=='__main__':main()
