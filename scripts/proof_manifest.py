"""Write the measurements shown by the offline film and inspection page.

Read only the public catalog, acceptance reports and recorded control hashes.
A missing benchmark is an explicit blank in draft previews. Publication
requires complete performance samples and a match to each exported mesh.
"""
import argparse,hashlib,json,sys,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import roster


def load(path):
    return json.loads((ROOT/path).read_text())


def sha(path):
    with (ROOT/path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def require(value,message):
    if not value:raise ValueError(message)


def audit_motion(reports,mesh,level,draft):
    for key,run in reports.items():
        require(run['glb']==mesh and run.get('lod',run.get('level'))==level,
                f'Wrong mesh or detail level in {key}, expected level {level} {mesh[:12]}')
        require(not (run.get('flags') or run.get('intersections')),'Motion errors in '+key)
    contact=reports['contacts']
    require(not contact['proximal']['intersections'],'Crossing crowns within an arch')
    occlusion=reports['occlusion']
    require(occlusion['projectedOverlapMm2']==occlusion['tongueOverEnamelMm2']==0,'Oral visibility failure')
    if not draft:
        from capture_set import BASE_ANGLES
        from corner_check import valid_corners,valid_lining,valid_pressure
        require(valid_pressure(reports['surface'].get('sweptSpeech')),'Missing or failed lip pressure sweep')
        require(valid_corners(occlusion.get('corners',{})),'Missing or failed lip corner sweep')
        require(valid_lining(contact.get('sweptLining'),occlusion.get('corners')),
                'Missing or failed inner cheek sweep or profile support')
        cheeks=occlusion.get('cheeks',{})
        required=('fit.full','fit.laugh','fit.stretch')
        require(cheeks.get('angleDeg')==abs(BASE_ANGLES['obliqueLeft']) and
                cheeks.get('samples',0)>10 and cheeks.get('failures')==[] and
                all(len(cheeks.get('byPoseMm',{}).get(k,[]))==2 for k in required) and
                all(v is None or v>0 for row in cheeks['byPoseMm'].values() for v in row),
                'Missing or failed oblique cheek clearance')
    lids=reports['eye-coverage'].get('swept',{})
    moves={'speech':reports['surface'].get('sweptSpeech',{}),
           'tongue':contact.get('sweptTongue',{}),**lids}
    consonant=contact.get('labiodental',{})
    if not draft:
        clip=consonant.get('clip',[])
        require(len(clip)>=2 and len({r.get('seconds') for r in clip})==len(clip) and
                consonant.get('intervals',0)>=40*len(clip) and consonant.get('flagged')==0,
                'Missing F transitions or lip intersections')
        for r in [consonant.get('study',{}),*clip]:
            require(r.get('samples',0)>=10 and r.get('inspect') is False and
                    0<=r.get('medianGapMm',-1)<=1. and 0<=r.get('lowerMm',-1)<=.5 and r.get('upperMm',0)>=.6,
                    'Check lip contact against the upper incisors')
        require(set(lids)=={'Left','Right'},'Missing swept lid tests')
        tangent=reports['eye-coverage'].get('tangent',{})
        for side in ('Left','Right'):
            seam=reports['eye-coverage'].get('closure',{}).get(side,{})
            require({'@1.0','eyeLookOut@1.0','eyeLookDown@1.0','wink.full.'+side+'.1'}<=set(seam)
                    and all(0<=m.get('maxGapMm',1.)<=.005 and 0<=m.get('stripMm2',1.)<=.20
                            for m in seam.values()),'Missing or open lid contact on '+side)
            for pose in ('neutral','closedSmile','gentle','full','laugh','stretch','anger','surprise'):
                for angle in ('43','47','51'):
                    rec=tangent.get(side,{}).get(pose,{}).get(angle,{})
                    require(all(isinstance(rec.get(k),(float,int)) and math.isfinite(rec[k])
                                for k in ('notchMm','slope','minOffsetMm','maxOffsetMm','visibleMm2')),
                            f'Incomplete far-eye contour at {side} {pose} {angle}')
        for name,run in moves.items():
            require(run.get('intervals',0)>0 and run.get('flagged')==0,'Missing or failed sweep '+name)
    return dict(labiodental=consonant.get('intervals',0),speech=moves['speech'].get('intervals',0),tongue=moves['tongue'].get('intervals',0),
                lids=sum(x['intervals'] for x in lids.values()))


def audit_playback(name,mesh,timed,light,clay):
    require(timed and timed['orbitKey'] and timed['width']==1920 and timed['height']==1080 and
            timed.get('level')==0 and timed['seconds']>=19 and timed['warmSeconds']>=2,
            'Need a full rotating 1080p benchmark for '+name)
    require(timed.get('frames',0)>0 and timed.get('renderedFrames')==timed['frames'] and
            timed.get('minIndexedDraws',0)>0 and timed.get('uniqueKeyAngles',0)>=300,
            'No scene draw during a timed frame or incomplete light rotation for '+name)
    require(set(timed.get('actions',()))>={'Idle','Blink','Smile','Frown','Speech','Compress','Stretch'},
            'Incomplete playback for '+name)
    require(mesh==timed.get('glb')==light.get('meshSHA256',{}).get(name)==clay.get('meshSHA256',{}).get(name),
            'Films or benchmark used a different asset for '+name)
    require(light['debug']=='Beauty' and clay['debug']=='Clay' and light['mode']=='Reel' and
            light['frames']/light['fps']>=19,'Missing full beauty and clay performances')


def evidence(draft=False):
    base=Path('exports/checks')
    gallery=Path('proof/51-films')
    browser=Path('web/public/characters')
    light=load(gallery/'controls.json')
    clay=load(gallery/'clay/controls.json')
    cast=roster(list(light['weightSHA256']))
    require(list(clay['weightSHA256'])==list(cast),'Film order')
    for key in ('weightSHA256','frames','fps','mode'):
        require(light[key]==clay[key],'Different controls on the clay pass')
    require(len(set(light['weightSHA256'].values()))==1,'Performance inputs differ')
    catalog={c['id']:c['name'] for c in load(browser/'catalog.json')}
    audit=load(base/'asset-audit.json')
    bench=load(base/'benchmark.json')
    checks=load(base/'gltf.json')
    views=load(base/'views.json')
    samples={x['subject']:x for x in bench['samples']}
    require(not bench['errors'],'Benchmark reported browser errors')
    counts={'exports':0,'errors':0,'warnings':0,'surface':0,'eyes':0,'speech':0,'labiodental':0,'jaw':0,'contacts':0,'tongue':0,'lids':0}
    people=[]
    reports={}
    for i in range(3):
        suffix='-lod'+str(i) if i else ''
        reports[i]={k:load(base/(k+suffix+'.json')) for k in ('surface','eye-coverage','jaw','contacts','occlusion','margins')}
    for name in cast:
        head=audit[name]['portrait']
        levels=audit[name]['levels']
        require(len(levels)==3,'Missing level')
        for i,k in enumerate([head,*levels]):
            path=Path('exports')/name/'face.glb' if not i else browser/name/f'lod{i-1}.glb'
            record=checks[path.as_posix()]
            if not draft:require(sha(path)==k['sha256'],'Mesh changed since the audit '+str(path))
            counts['exports']+=1
            counts['errors']+=record['numErrors']
            counts['warnings']+=record['numWarnings']
            if i:
                d={key:r[name] for key,r in reports[i-1].items()}
                for key,n in audit_motion(d,k['sha256'],i-1,draft).items():
                    counts[key]+=n
                counts['surface']+=d['surface']['poses']
                counts['eyes']+=d['eye-coverage']['samples']
                counts['jaw']+=d['jaw']['samples']
                counts['contacts']+=d['contacts']['poseCount']
        fit=load(browser/name/'fitting/index.json')
        timed=samples.get(name)
        if not draft:
            audit_playback(name,levels[0]['sha256'],timed,light,clay)
        people.append(dict(id=name,name=catalog[name],head=[a['headTriangles'] for a in levels],
             total=[a['triangles'] for a in levels],channels=head['channels'],
             correctives=len(head['correctives']),clips=len(head['clips']),studies=len(fit['metrics']),
             outline=[m['contourMeanMm'] for m in fit['crosscheck']],
             fps=timed['fps'] if timed else None,p95=timed['p95ms'] if timed else None,
             texture=views[name]['medianOfSix']))
    if not draft:
        require(counts['speech']>0 and counts['errors']==0,'Incomplete checks')
        scale=load(base/'portrait-scale.json')
        seam=load(base/'skin-seam.json')['samples']
        for person in people:
            name=person['id']
            tested=scale['subjects'][name]
            require(tested['glb']==audit[name]['levels'][0]['sha256'],'Detail measurements are stale for '+name)
            require(set(tested['frames'])=={'416','832','1664'},'Missing scale for '+name)
            for i,level in enumerate(audit[name]['levels']):
                sample=seam[f'{name}-lod{i}']
                require(sample['glb']==level['sha256'] and len(sample['frames'])==16,'Missing or stale seam check '+name)
            person['portrait']={k:f['neutral']['Beauty']['median'] for k,f in tested['frames'].items()}
    first=bench['samples'][0]
    return dict(cast=people,totals=counts,frames=light['frames'],rate=light['fps'],
                gpu=first['renderer'],chrome=first['chrome'],viewport=first['viewport'])


def write(draft=False):
    data=evidence(draft)
    output=ROOT/'proof/evidence.js'
    output.write_text('// Generated by scripts/proof_manifest.py\nwindow.thrumEvidence = '+
                      json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(output.name,[c['id'] for c in data['cast']],data['totals'])


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--draft',action='store_true',help='Allow missing benchmark rows in a local layout preview')
    write(a.parse_args().draft)
