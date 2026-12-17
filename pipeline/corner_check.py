"""Report contract for the visible turn at the ends of the lip opening."""
import math

ANGLES=(47,60,74,82,88,90)
EXPRESSION_POSES=('fit.gentle','fit.full','fit.laugh','fit.stretch','fit.jaw','fit.surprise',
                  'fit.parted','fit.A','fit.E','fit.O','fit.U','fit.F','fit.M',
                  'fit.neutral','fit.closedSmile','fit.compress','fit.anger','fit.pucker')
SPEECH=tuple('speech'+str(i) for i in range(70))
# The 25-point fitting sweeps already include the endpoints as studies.
# Contact is most fragile immediately before the two sides meet.
CLOSED_SIDES=('M','U','closedSmile','pucker','compress','anger')
CLOSURE=tuple(f'sweep.{k}.{i}' for k in CLOSED_SIDES
              for i in range(1,24))
POSES=EXPRESSION_POSES+SPEECH+CLOSURE
TRANSITIONS=('smile.','laugh.','smileVowel.','opening.')
RIM_POINTS=76  # two subdivided halves of the HM08 oral boundary
EXPOSURE_VIEWS={47:'oblique',75:'turn',90:'profile'}
# Check the entire handover. The worst exposed point can be a frame
# later than the peak inward swing and can move after simplification.
OPEN_TURNS=('fit.jaw','fit.laugh','fit.stretch','fit.full','fit.A','fit.surprise','fit.E',
            *(f'opening.{i}' for i in range(9,25)),
            *(f'smileVowel.{i}' for i in range(17,25)))
TIP_MM=2.4


def pressure_paths():
    """Every pair of studies that can close a side, even a blink release."""
    from itertools import combinations
    names=sorted([p.removeprefix('fit.') for p in EXPRESSION_POSES]+['blink'])
    return {a+'.'+b for a,b in combinations(names,2) if a in CLOSED_SIDES or b in CLOSED_SIDES}


def valid_pressure(report):
    if not isinstance(report,dict) or report.get('flagged')!=0:return False
    steps=report.get('steps')
    paths=report.get('byPath')
    return (type(steps)==int and steps>=37 and isinstance(paths,dict) and
            paths.keys()==pressure_paths() and report.get('paths')==len(paths) and
            report.get('intervals')==steps*len(paths) and
            all(type(v)==int and v==steps for v in paths.values()))


def exposure_tag(pose,yaw):
    """Keep the other side distinct. Only the recorded side has a target."""
    return pose+'.'+EXPOSURE_VIEWS[abs(yaw)]+('.opposite' if yaw<0 else '')


E_BLENDS=('hinge.E','E.tongueOut',*('E.'+pose for pose in (
    'neutral','closedSmile','gentle','full','laugh','stretch','parted','jaw','pucker',
    'anger','compress','O','U','F','M','blink')))
LINING_TRACKS={
    'jaw':('jaw','hinge.jaw','laugh.jaw','stretch.jaw','surprise.jaw','jaw.A','hinge.A','hinge.surprise',
           'E.jaw','hinge.E'),
    'hinge':('hinge','hinge.jaw','hinge.tongueOut','hinge.jawLeft','hinge.jawRight',
             'hinge.jawForward','hinge.A','hinge.surprise','E.jaw','hinge.E'),
    'A':('A','A.surprise','surprise','hinge','jaw','jaw.A','full.A','stretch.A','laugh.A',
         'surprise.jaw','hinge.A','hinge.surprise','E','F','O','U','parted',
         *E_BLENDS,
         *(a+'.'+b for a in ('A','surprise') for b in (
             'pucker','M','U','O','F','E','tongueOut','jawLeft','jawRight','jawForward')),
         *(clip+'.'+rate for clip in ('Speech','Reel','Surprise') for rate in ('15','30'))),
    'E':('E','A.E','surprise.E','E.jawForward','E.jawLeft','E.jawRight',*E_BLENDS,
         *(clip+'.'+rate for clip in ('Speech','Reel') for rate in ('15','30')))
}
for _pose in ('laugh','stretch'):
    LINING_TRACKS[_pose]=('laugh.stretch',_pose,_pose.title()+'.15',_pose.title()+'.30',
                         'E.laugh','E.stretch',
                         *(_pose+'.'+k for k in ('full','jaw','A','pucker','U','tongueOut',
                                                 'jawLeft','jawRight','jawForward')))


def valid_sweep(sweep):
    """Every moved control needs its own continuous contact test."""
    if not isinstance(sweep,dict):return False
    steps=sweep.get('steps')
    if type(steps)!=int or steps<40 or sweep.get('flagged')!=0:return False
    controls=sweep.get('controls')
    if not isinstance(controls,dict):return False
    if not controls:
        if sweep.get('mode')!='unchanged':return False
    elif sweep.get('mode')!='fitted' or controls.keys()!=LINING_TRACKS.keys():return False
    for k,item in controls.items():
        if not isinstance(item,dict) or item.get('flagged')!=0:return False
        if not all(type(item.get(v))==int and item[v]>0
                   for v in ('vertices','triangles','intervals','samples')):return False
        if item['intervals']<steps:return False
        paths=item.get('paths')
        counts=item.get('byPath')
        if (not isinstance(counts,dict) or not all(isinstance(n,str) for n in counts) or paths!=sorted(counts) or
                not all(type(x)==int and x>0 for x in counts.values()) or
                sum(counts.values())!=item['intervals'] or
                not all(track in counts for track in LINING_TRACKS[k])):return False
        if k=='E':
            if 'blade' in item:
                blade=item['blade']
                if (not isinstance(blade,dict) or blade.get('flagged')!=0
                        or type(blade.get('triangles'))!=int or blade['triangles']<=0
                        or blade.get('intervals')!=item['intervals']
                        or blade.get('samples')!=item['samples']):return False
            # The shallow fold is active through the latter half of its
            # approach. It must withdraw again as the lips meet.
            if not steps/2<=counts['E']<=steps or counts['E.neutral']!=counts['E']:return False
        else:
            complete='hinge.jaw' if k in ('jaw','hinge') else 'A.surprise' if k=='A' else 'laugh.stretch'
            if counts[complete]!=steps:return False
        sides=item.get('sides')
        if not isinstance(sides,dict) or set(sides)!={'left','right'}:return False
        if not all(type(x)==int and x>=0 for x in sides.values()) or sum(sides.values())!=item['vertices']:return False
    return True


def lining_problem(sweep,corners):
    """Report the first failing view, including on an unchanged lining."""
    if not valid_sweep(sweep):return 'Missing or failed swept inner cheek contact test'
    return support_problem(corners)


def support_problem(corners):
    """The projection audit and the publication gate use the same test."""
    if not valid_corners(corners):return 'Missing or failed lip corner measurements'
    for key in OPEN_TURNS:
        for angle in ('90','-90'):
            row=corners['byPose'][key][angle]
            for layer in ('nearSide','backing'):
                data=row[layer]
                label=f'{key} {angle} degrees {layer}'
                if data['centralMm']<2.:
                    return f"{label} has {data['centralMm']:.3f} mm central support, requires 2 mm"
                # A rear tooth can block the centre while leaving a slot
                # just below its tip. Require the same support before a
                # ray has crossed to the opposite cheek.
                total=data.get('tipAreaMm2')
                sky=data.get('tipSkyMm2')
                if data.get('tipMm')!=TIP_MM or not all(type(v) in (float,int) and math.isfinite(v)
                                                       for v in (total,sky)):
                    return f'{label} has no valid {TIP_MM} mm tip sample'
                limit=min(total,max(.125,.05*total))
                if total<=0 or not 0<=sky<=limit:
                    return f'{label} leaves {sky:.3f} of {total:.3f} mm² uncovered, limit {limit:.3f} mm²'
                for f in ('upperNotchMm','lowerNotchMm'):
                    val=data.get(f)
                    if type(val) not in (int,float) or not math.isfinite(val) or val<0:
                        return f'{label} missing a valid {f}'
            if (row['nearSide']['tipAreaMm2']!=row['backing']['tipAreaMm2'] or
                row['nearSide']['tipSkyMm2']<row['backing']['tipSkyMm2']):
                return f'{key} {angle} degrees inconsistent near and far support'
    return None


def valid_lining(sweep,corners):
    return lining_problem(sweep,corners) is None


def valid_corners(report):
    """Check all measured angles and both sides, including intervening frames."""
    return complete_corners(report) and report['failures']==[]


def complete_corners(report):
    """A failed historical build may still provide a complete comparison."""
    def numeric(x):
        return type(x) in (float,int) and math.isfinite(x)
    if not isinstance(report,dict):return False
    angles=sorted(s*a for s in (-1,1) for a in ANGLES)
    expected=set(POSES)|{k+str(i) for k in TRANSITIONS for i in range(1,25)}
    rows=report.get('byPose',{})
    seam=report.get('seam')
    if not isinstance(seam,dict) or seam.get('vertices')!=RIM_POINTS:return False
    bound=seam.get('splitBoundMm')
    if not numeric(bound) or not 0<=bound<=.005:return False
    insets=report.get('insetsMm',[])
    split=report.get('maxSplitMm')
    if (not isinstance(report.get('failures'),list) or report.get('yawDegrees')!=angles or
            not numeric(split) or not 0<=split<=.005 or split+.00000051<bound or not isinstance(rows,dict) or
            not expected<=rows.keys() or not isinstance(insets,list) or len(insets)<6 or
            not all(numeric(x) and x>0 for x in insets) or insets!=sorted(set(insets)) or
            report.get('samples')!=len(rows)*len(angles)):
        return False
    defects=[]
    for key in expected:
        if not isinstance(rows[key],dict):return False
        for yaw in angles:
            item=rows[key].get(str(yaw),{})
            if not isinstance(item,dict):return False
            if not all(numeric(item.get(f)) and item[f]>=0
                       for f in ('islandMm2','reversalMm')):return False
            if 'unbackedMm2' in item or item['islandMm2']:
                area=item.get('unbackedMm2')
                if not numeric(area) or area<0:return False
                if area:
                    defects.append(dict(pose=key,yaw=yaw,unbackedMm2=area))
            if abs(yaw)==90:
                for backing in (item.get('backing'),item.get('nearSide')):
                    if not isinstance(backing,dict) or type(backing.get('open'))!=bool:return False
                    if not backing['open']:
                        if key in OPEN_TURNS:return False
                        continue
                    if not all(numeric(backing.get(f)) and 0<=backing[f]<=8.
                               for f in ('nearestMm','centralMm')):return False
                    if not numeric(backing.get('skyMm2')) or backing['skyMm2']<0:return False
                near,all_parts=item['nearSide'],item['backing']
                if near['open']!=all_parts['open']:return False
                if near['open'] and (near['skyMm2']<all_parts['skyMm2'] or
                    any(near[k]>all_parts[k] for k in ('centralMm','nearestMm'))):return False
            if key in ('fit.full','fit.laugh','fit.stretch'):
                for field in ('gapMm','riseMm'):
                    seq=item.get(field,[])
                    if not isinstance(seq,list) or len(seq)!=len(insets) or not all(map(numeric,seq)):return False
                if min(item['gapMm'])<=0:return False
    return len(defects)==len(report['failures']) and all(d in report['failures'] for d in defects)
