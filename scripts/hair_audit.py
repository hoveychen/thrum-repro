"""Run the extended local groom checks and reject stale or partial evidence."""
import argparse
from pathlib import Path
import subprocess
import sys
from hair_intersections import ROOT,roster,digest,read,write,failures
from hair_config import STYLES

LOADS=['0','-1.62','-1','-.5','.5','1','1.62']
POSE_LOADS=['0','gust','-1.62','1.62']


def require(ok,where):
    if not ok:
        raise ValueError(f'Incomplete, failing or stale hair check at {where}')


def index(rows,keys,fields,where):
    data={tuple(x[k] for k in fields):x for x in rows}
    require(len(data)==len(rows) and set(data)==set(keys),where)
    return data


def validate_motion(row,loads,where):
    poses=row['poses']
    require(len(poses)==row['samples'] and row['keyframesScored']>0 and
            len(poses)>0 and row['posesWithHits']==0 and 0<=row['maxDriftMm']<=.001 and
            row['maxDriftMm']==max(p['driftMm'] for p in poses) and
            len({p['clip'] for p in poses})==len(poses) and
            row['keyframesScored']==sum(p['keys'] for p in poses),where)
    for pose in poses:
        contacts=pose['contacts']
        require(set(contacts)==set(loads) and 0<=pose['driftMm']<=.001,where)
        if row.get('strandsSHA256'):
            require(0<=pose['strandDriftMm']<=pose['driftMm'],where)
        for values in contacts.values():
            require({'centers','edges','interiors','earEdges'}<=values.keys() and
                    (row['lod']!=0 or 'fibres' in values) and
                    (not row.get('strandsSHA256') or 'earFibres' in values) and
                    all(v==0 for v in values.values()),where)


def verify_peaks(row,actions,peaks,where):
    """Each action contributes its most displaced key from every time slice."""
    cursor=0
    for action,keys in actions:
        slices=min(peaks,keys)
        width,extra=divmod(keys,slices)
        start=0
        for i in range(slices):
            require(cursor<row['samples'],where)
            pose=row['poses'][cursor]
            stop=start+width+(i<extra)
            name,_,index=pose['clip'].rpartition('@')
            require(name==action and index.isdigit() and start<=int(index)<stop and
                    pose['keys']==stop-start,where)
            cursor+=1
            start=stop
    require(all(p['keys']==0 and '@' not in p['clip'] for p in row['poses'][cursor:]),where)


def audit(o):
    names=roster(o.names)
    out=o.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    public=ROOT/'web/public/characters'
    catalogs={row['id']:row['hair'] for row in read(public/'catalog.json') if row['id'] in names}
    primary={n:catalogs[n]['style'] for n in names}
    groups={None:names}
    if o.variants:
        for style in STYLES:
            ids=[n for n in names if style!=primary[n]]
            for n in ids:require(style in catalogs[n].get('variants',{}),n+'/'+style)
            if ids:groups[style]=ids

    def check(script,filename,*args):
        path=out/(filename+'.json')
        if not o.collect:
            command=[sys.executable,'-u',str(ROOT/'scripts'/script),*args,'--out',str(path)]
            print('>',*command,flush=True)
            subprocess.run(command,cwd=ROOT,check=True)
        return read(path)

    if not o.collect:
        subprocess.run([sys.executable,'thrum.py','hair',*names,'--verify'],cwd=ROOT,check=True)
    fields=['subject','style','lod']
    keys=[(n,style or primary[n],i) for style,actors in groups.items() for n in actors for i in range(3)]
    live=check('check_hair_pins.py','viewer-pins',*names,'--url',o.url,*(['--variants'] if o.variants else []))
    pins=index(live['levels'],keys,fields,'live pins')
    result=[]
    heads={n:[digest(public/n/f'lod{i}.glb') for i in range(3)] for n in names}
    from hair_motion import clips
    actions={(n,i):[(key,len(t)) for key,t,_ in clips(public/n/f'lod{i}.glb')]
             for n in names for i in range(3)}
    for style,actors in groups.items():
        layer=Path('hair-styles',style) if style else Path('hair')
        authored=not style and not o.web_only
        watch=not style or o.all_reels
        expected=[(n,style or primary[n],i) for n in actors for i in range(3)]
        if watch:
            playback=check('hair_playback.py','playback-'+style if style else 'playback',
                           *actors,'--url',o.url,'--wind','1','--fibres','--strict',
                           *(['--style',style] if style else []))
            require((playback['fps'],playback['seconds'],playback['wind'])==(30,19.2,1),'Reel timing')
            reel=index(playback['levels'],expected,fields,'Reel')
        rest=check('hair_intersections.py',style or 'intersections',*actors,'--layer',str(layer),
                   '--cubic','--strict','--fibres','--loads',*LOADS,*(['--blender'] if authored else []))
        require(not rest['failures'] and not list(failures(rest['subjects'])) and
                'Catmull-Rom' in rest['method'],layer)
        neutral=index(rest['subjects'],[(n,style or primary[n]) for n in actors],fields[:2],layer)
        motion=check('hair_motion.py','motion-'+style if style else 'animation',*actors,
                     '--layer',str(layer),'--peaks','2' if style else '3',
                     '--isolated','--fibres','--loads',*POSE_LOADS,'--strict')
        require(not motion['rigid'],layer)
        poses=index(motion['levels'],expected,fields,layer)
        for n in actors:
            key=style or primary[n]
            folder=ROOT/'exports'/n/layer
            record=read(folder/'hair.json')
            subject=neutral[n,key]
            where=n+'/'+key
            g=subject['guides']
            require(g['guideSHA256']==digest(folder/'guides.npz')==record['files']['guides.npz'],where)
            require(len(subject['levels'])==3 and subject['filaments']['paths']>0,where)
            loads={float(x) for x in LOADS}
            require(set(map(float,subject['filaments']['drive']))==loads,where)
            row=dict(subject=n,style=key,primary=not style,guides=g['paths'],minEarMarginMm=g['minMarginMm'],
                     fibres=subject['filaments']['paths'],levels=[])
            for i,level in enumerate(subject['levels']):
                file=f'lod{i}.glb'
                live=pins[n,key,i]
                pose=poses[n,key,i]
                reports=[level,live,pose]
                if watch:
                    played=reel[n,key,i]
                    validate_motion(played,['playback'],where)
                    require(played['samples']==576 and [p['clip'] for p in played['poses']]==
                            [f'Reel@{k}' for k in range(576)],where)
                    reports.append(played)
                hair=digest(public/n/layer/file)
                profile=catalogs[n]['variants'][key] if style else catalogs[n]
                require(hair==profile['resources'][file]==record['runtime']['levels'][i]['sha256'],where)
                require(all(r['headSHA256']==heads[n][i] and r['hairSHA256']==hair for r in reports),where)
                require(i==level['lod'] and level['cards']==pose['cards']==live['roots'] and
                        set(map(float,level['drive']))==loads,where)
                require(all(r['fibres']==(0 if i else row['fibres']) and r['cards']==level['cards']
                            for r in reports[2:]),where)
                if not i and 'strands' in profile:
                    packed=subject['filaments']
                    for kind in ('strands','roots'):
                        sha=digest(public/n/layer/(kind+'.bin'))
                        source='anchors' if kind=='roots' else kind
                        require(sha==profile['resources'][kind+'.bin']==record['runtime'][source]['sha256']
                                and all(r[kind+'SHA256']==sha for r in [packed,*reports[1:]]),where)
                        row[kind+'SHA256']=sha
                    envelope=packed['envelope']
                    require(envelope['flaggedSpans']==0 and envelope['maxDrive']>=1.62 and
                            envelope['spans']==packed['paths']*(profile['strands']['points']-1) and
                            packed['minMarginMm']>=2.74 and not packed['onEar'] and
                            live['fibres']==profile['anchors']['strands']==packed['paths'] and
                            all(r['observed']==packed['observed'] for r in reports[1:]),where)
                    require(all(0<=c[k]<=.002 for c in live['checks'] for k in ('strandDriftMm','strandMarkerMm')),where)
                    row.update(sweptSpans=envelope['spans'],observed=packed['observed'],
                               minStrandMarginMm=packed['minMarginMm'],
                               maxStrandDriftMm=max(c['strandDriftMm'] for c in live['checks']))
                validate_motion(pose,POSE_LOADS,where)
                verify_peaks(pose,actions[n,i],2 if style else 3,where)
                checks=live['checks']
                require([c['pose'] for c in checks]==['rest','furrow','raise','jaw','turn','speech','hold','reset']
                        and checks[-1]['motionMm']<=.0001 and all(0<=c[k]<=.002 for c in checks
                            for k in ('driftMm','markerErrorMm','capErrorMm')),where)
                row['levels'].append(dict(lod=i,headSHA256=heads[n][i],hairSHA256=hair,pins=level['cards'],
                    maxPinDriftMm=max(c['driftMm'] for c in checks),poses=pose['samples'],
                    keyframesScored=pose['keyframesScored'],reelFrames=played['samples'] if watch else 0))
            if authored:
                saved=check('hair_blend_motion.py','blender-'+n,n,'--all-frames','--strict','--cubic')
                blend,=saved['subjects']
                strands=subject['blender']
                frames=blend['frames']
                sha=digest(folder/'hair.blend')
                require(blend['name']==n and digest(folder.parent/'face.glb')==blend['faceSHA256'] and
                        sha==blend['blendSHA256']==strands['blendSHA256']==record['files']['hair.blend'],where)
                require(blend['subdivisions'] is None and strands['subdivisions'] is None and
                        blend['paths']==strands['paths'] and set(map(float,strands['drive']))==loads and
                        ('strandsSHA256' not in row or strands['paths']==row['fibres']) and
                        strands['envelope']['flaggedSpans']==0 and strands['envelope']['maxDrive']>=1.62,where)
                require([f['frame'] for f in frames]==list(range(577)) and
                        all(f['crossings']==0 and f['maxDriftMm']<=.002 and f['minExitDeg']>0 for f in frames),where)
                row['blender']=dict(sha256=sha,paths=blend['paths'],frames=len(frames),
                    sweptSpans=strands['envelope']['spans'],maxDriftMm=max(f['maxDriftMm'] for f in frames),
                    minExitDeg=min(f['minExitDeg'] for f in frames))
            result.append(row)
    levels=[level for r in result for level in r['levels']]
    totals=dict(grooms=len(result),levels=len(levels),pins=sum(x['pins'] for x in levels),
                viewerStrands=sum(r['fibres'] for r in result if 'strandsSHA256' in r),
                maxStrandDriftMm=max(r.get('maxStrandDriftMm',0) for r in result),
                maxPinDriftMm=max(x['maxPinDriftMm'] for x in levels),reelFrames=sum(x['reelFrames'] for x in levels),
                poseLoadCases=sum(x['poses'] for x in levels)*len(POSE_LOADS),
                blenderStrands=sum(r.get('blender',{}).get('paths',0) for r in result))
    scope='' if o.web_only else 'Neutral wind envelope on Blender curves. '
    scope+='Selected expression peaks on each tested style. '
    scope+='Full Reel on every style. ' if o.all_reels else 'Full Reel on primary grooms. '
    scope+='Fibre centre lines with intentional root contact excluded.'
    write(out/'summary.json',dict(checked=True,loads=list(map(float,LOADS)),poseLoads=POSE_LOADS,
          scope=scope,
          totals=totals,subjects=result))
    print(totals,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--out',type=Path,default=ROOT/'.cache/hair-audit')
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--variants',action='store_true',help='Require and test the complete four-style menu')
    a.add_argument('--all-reels',action='store_true',help='Also run full playback for all alternative styles. Implies --variants.')
    a.add_argument('--web-only',action='store_true',help='Omit the native Blender file checks')
    a.add_argument('--collect',action='store_true',help='Verify saved reports against the current files without new captures')
    options=a.parse_args()
    options.variants|=options.all_reels
    audit(options)
