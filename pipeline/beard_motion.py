"""Check the tapered beard ribbons against the exported deforming anatomy.

The attachment footprint is intentionally on the skin. Exclude only the
first 10 microns along the shaft, just as on scalp guides. Sweep all six
triangles including both edges. A test covers linear motion between its
samples. The viewer recomputes a nonlinear local frame every draw.
"""
import hashlib
import json
import subprocess

import numpy as np
from base import ROOT, FACS, unit
from exported import parse
from motion import control_paths as controls
from swept import contacts

ROOT_SKIP_MM=.01
PARTS=('Face','Mouth','Teeth','Gingiva','Tongue')
RIBBON=np.array([[0,1,2],[2,1,3],[2,3,4],[4,3,5],[4,5,6],[6,5,7]])


def tracks(expressive=True):
    from motion import performances
    # Raw single channels and resolved combinations catch different failures.
    return {'neutral':[{}],**{k:[{k:t/4} for t in range(5)] for k in FACS},
            **{'pose.'+k:v for k,v in controls().items()},
            **{'clip.'+k:v['channels'] for k,v in performances(expressive,30).items()}}


def viewer_sequence(mode,expressive=True,*,resolved=False):
    script="""import {mixPose,studyPoses as p} from './web/poses.js'
    import {frame,duration,resolveMouth} from './web/performance.js'
    const result=[]
    const [mode,active,resolve]=process.argv.slice(1)
    if(mode==='mix'){
        const keys=['neutral','full','U','jaw','E','F','M','stretch','pucker','laugh','A','neutral']
        for(let i=0;i<=11*(keys.length-1);i++){
          const j=Math.min(keys.length-2,Math.floor(i/11)),t=(i-11*j)/11
          result.push({controls:mixPose(p[keys[j]],p[keys[j+1]],t*t*(3-2*t)),motion:null})
        }
    }else if(mode==='smile'){
        const n=Math.ceil(duration.Smile*30)
        for(let i=0;i<=n;i++){
          const q=frame('Smile',duration.Smile*i/n,1,active==='1')
          result.push({controls:q.weights,motion:q.motion})
        }
    }else if(mode==='turn'){
        for(let i=0;i<=120;i++){
          const t=i/120, a=2*Math.PI*t, q=frame('Speech',duration.Speech*t,1,active==='1')
          const controls=mixPose(q.weights,p.gentle,.14+.14*Math.sin(a-.5))
          const motion={...q.motion,yaw:.77*Math.sin(a),pitch:.19*Math.cos(a*2),roll:.054*Math.cos(a)}
          result.push({controls,motion})
        }
    }else throw Error('Unknown motion study')
    process.stdout.write(JSON.stringify(resolve==='yes'?result.map(f=>resolveMouth(f.controls)):result))"""
    return json.loads(subprocess.check_output(
        ['node','--input-type=module','-e',script,mode,'1' if expressive else '0',
         'yes' if resolved else 'no'],cwd=ROOT))


def fitting_tracks(expressive):
    """Include eased motion and the larger steps of a lower playback rate.

    The strip sweeps between samples. A longer chord across a rotating
    cheek can touch skin even when each shorter interval clears. Include
    the complete viewer audition and every second sample of each gesture
    transition. The separate turn with changing speech remains unseen.
    """
    paths=tracks(expressive)
    coarse={}
    for k,path in paths.items():
        if not k.startswith('pose.') or len(path)<3:continue
        seq=path[::2]
        if len(path)%2==0:seq.append(path[-1])
        coarse['coarse.'+k]=seq
    return {**paths,**coarse,'viewer.mix':viewer_sequence('mix',expressive,resolved=True)}


def schedule_id(poses):
    payload=json.dumps(poses,sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def viewer_id():
    from capture_set import digest
    names=('web/beard.js','web/poses.js','web/performance.js','scripts/beard_pose.mjs')
    return schedule_id({k:digest(ROOT/k) for k in names})


class Anatomy:
    """Millimetre coordinates before the common rigid Head transform."""
    def __init__(self,file,mm_per_unit):
        if not (np.isfinite(mm_per_unit) and mm_per_unit>0):raise ValueError('Invalid head scale')
        parts=dict(parse(file,PARTS))
        self.parts=[k for k in PARTS if k in parts]
        if 'Face' not in parts:raise ValueError('Missing face')
        v,t,deltas=[],[],{}
        offset=0
        for key in self.parts:
            pos,tri,targets=parts[key]
            v.append(pos.astype(float)*mm_per_unit)
            t.append(tri.astype(int)+offset)
            for name,d in targets.items():
                if np.any(d):
                    deltas.setdefault(name,[]).append((slice(offset,offset+len(pos)),d.astype(float)*mm_per_unit))
            offset+=len(pos)
        self.pos=np.vstack(v)
        self.tri=np.vstack(t)
        self.face=t[0]
        self.deltas=deltas

    def pose(self,weights):
        p=self.pos.copy()
        for name,value in weights.items():
            if value:
                for section,delta in self.deltas.get(name,()):
                    p[section]+=min(1.,max(0.,value))*delta
        return p


def rest_frame(vertices,tri,rows,version):
    """Coefficients of the neutral triangle in its orthonormal tangent frame."""
    if rows.ndim!=2 or rows.shape[1]!=stride(version):
        raise ValueError('Wrong facial hair record size')
    if version==1:return None
    a,b,c=vertices[tri[rows[:,0].astype(int)]].transpose(1,0,2)
    u,v=b-a,c-a
    area=np.linalg.norm(np.cross(u,v),axis=1,keepdims=True)
    if np.any(area<1.e-10):raise ValueError('Degenerate facial hair anchor')
    norm=np.sum(u*u,axis=1,keepdims=True)
    return area/norm,np.sum(u*v,axis=1,keepdims=True)/norm


def stride(version):
    if version in (1,2):return 12
    if version==3:return 16
    raise ValueError('Unknown facial hair transport')


def ribbons(vertices,tri,rows,rest=None):
    """Independent reconstruction of the physical vertex buffer in web/beard.js."""
    a,b,c=vertices[tri[rows[:,0].astype(int)]].transpose(1,0,2)
    root=a+(b-a)*rows[:,1:2]+(c-a)*rows[:,2:3]
    e,f=b-a,c-a
    z=unit(np.cross(e,f))
    if rest is None:x=unit(e)
    else:
        # Polar rotation of the deformation gradient. A pure symmetric
        # stretch should not twist hairs towards a triangle's first edge.
        height,offset=rest
        x=unit(e*height+np.cross(f-e*offset,z))
    y=np.cross(z,x)
    u=x*rows[:,3:4]+y*rows[:,4:5]
    across=np.cross(z,u)
    t=np.linspace(0,1,4)[None,:,None]
    length=t*rows[:,None,5:6]
    mid=root[:,None]+length*(u[:,None]+across[:,None]*(t*rows[:,None,6:7])+
                            z[:,None]*((1.4-.5*t)*rows[:,None,7:8]))
    if rows.shape[1]==16:
        # A soft free end riding the same polar frame. The root and
        # terminal position remain independent of the interior curl.
        extension=u*rows[:,12:13]+across*rows[:,13:14]+z*rows[:,14:15]
        mid+=t*(.68+.32*t)*extension[:,None]
        mid+=4.*t*(1.-t)*across[:,None]*rows[:,None,15:16]
    half=across[:,None]*(rows[:,None,8:9]*.5)*(1.-t*.90)
    return np.stack((mid+half,mid-half),2)


def trim(edges):
    """Move the entire first edge forward by a physical root tolerance."""
    delta=edges[:,1]-edges[:,0]
    step=np.linalg.norm(delta.mean(axis=1),axis=1)
    if np.any(step<=ROOT_SKIP_MM):raise ValueError('Degenerate facial hair shaft')
    edges[:,0]+=delta*(ROOT_SKIP_MM/step)[:,None,None]
    return edges


def topology(anatomy,count):
    starts=len(anatomy.pos)+8*np.arange(count)[:,None,None]
    return np.vstack([anatomy.tri,(starts+RIBBON).reshape(-1,3)])


def sweep(frames,indices,intervals,n_surface,margin=0.):
    mask=contacts(frames,indices,np.asarray(intervals),n_surface,margin,tree=True)
    return mask[:,n_surface:].reshape(len(intervals),-1,6).any(2)


def inspect(anatomy,rows,paths,*,margin=0.,block=24,version=2):
    """Bound memory independently of clip duration. Do not join unrelated clips."""
    if not len(rows):raise ValueError('Missing facial hair')
    if (type(block)!=int or block<2 or not paths or any(not seq for seq in paths.values())):
        raise ValueError('Missing or invalid motion intervals')
    rows=rows.astype(float)
    rest=rest_frame(anatomy.pos,anatomy.face,rows,version)
    indices=topology(anatomy,len(rows))
    any_hit=np.zeros(len(rows),bool)
    stats={}
    frames=[]
    intervals=[]
    labels=[]
    def check():
        if not intervals:return
        hits=sweep(frames,indices,intervals,len(anatomy.tri),margin)
        any_hit[:]|=hits.any(0)
        for label,n in zip(labels,hits.sum(1)):
            data=stats[label]
            data['contacts']+=int(n)
            data['flagged']+=int(n>0)
            data['worst']=max(data['worst'],int(n))
        frames.clear()
        labels.clear()
        intervals.clear()
    for name,sequence in paths.items():
        stats[name]=dict(samples=len(sequence),intervals=max(1,len(sequence)-1),
                         contacts=0,flagged=0,worst=0)
        for k,weights in enumerate(sequence):
            p=anatomy.pose(weights)
            strip=trim(ribbons(p,anatomy.face,rows,rest))
            frame=np.vstack([p,strip.reshape(-1,3)])
            index=len(frames)
            frames.append(frame)
            if k or len(sequence)==1:
                intervals.append([index-int(k>0),index])
                labels.append(name)
            if len(frames)>=block and intervals:
                check()
                if k+1<len(sequence):frames.append(frame)
    check()
    count=sum(d['intervals'] for d in stats.values())
    return any_hit,dict(format=version,roots=len(rows),parts=anatomy.parts,rootSkipMm=ROOT_SKIP_MM,marginMm=margin,
                         intervals=count,shaftIntervals=count*len(rows),flaggedRoots=int(any_hit.sum()),
                         contacts=sum(s['contacts'] for s in stats.values()),paths=stats)


def condition(anatomy,rows,expressive=True):
    """Remove a crossing once for the whole performance. Never hide a bad frame.

    Test the exported anatomy, all single controls and the public timelines
    with an extra micron of separation. First try to retract just the
    optional free end, preserving the original comb, diameter and length.
    A crossing core can grow shorter and more upright at the same root.
    Discard only persistent collisions.
    """
    paths=fitting_tracks(expressive)
    version=3 if rows.shape[1]==16 else 2
    bad,report=inspect(anatomy,rows,paths,margin=.001,version=version)
    if bad.any():rows=rows.copy()
    retracted=0
    if version==3:
        tips=np.flatnonzero(bad&np.any(rows[:,12:15]!=0.,axis=1))
        if len(tips):
            core=rows[tips]
            core[:,12:]=0.
            failed,_=inspect(anatomy,core,paths,margin=.001,version=version)
            rows[tips]=core
            bad[tips]=failed
            retracted=int((~failed).sum())
    if bad.any():
        fix=rows[bad]
        fix[:,5]*=.55
        fix[:,7]=np.minimum(.58,fix[:,7]*1.3)
        still,_=inspect(anatomy,fix,paths,margin=.001,version=version)
        rows[bad]=fix
        bad[bad]=still
    result=dict(candidates=len(rows),shortened=report['flaggedRoots']-int(bad.sum()),
                removed=int(bad.sum()),paths=len(paths),intervals=report['intervals'],
                parts=report['parts'],rootSkipMm=ROOT_SKIP_MM,marginMm=report['marginMm'])
    if version==3:result['tipOnly']=retracted
    result['contactPaths']={k:s['contacts'] for k,s in report['paths'].items() if s['contacts']}
    return rows[~bad],result


def verified_motion(report,info):
    """Match the checked shafts, anatomy and complete test schedule at promotion."""
    meta=info['beard']
    paths=tracks(info['subject'].get('performance')!='quiet')
    expected={key:max(1,len(seq)-1) for key,seq in paths.items()}
    count=sum(expected.values())
    if (report.get('format')!=meta['format'] or report.get('mesh')!=meta['mesh'] or report.get('sha256')!=meta['sha256']
            or report.get('schedule')!=schedule_id(paths)
            or report.get('parts')!=list(PARTS) or report.get('roots')!=meta['count']
            or report.get('intervals')!=count or report.get('shaftIntervals')!=count*meta['count']
            or report.get('rootSkipMm')!=ROOT_SKIP_MM or report.get('marginMm')!=0.
            or report.get('contacts')!=0 or report.get('flaggedRoots')!=0
            or set(report.get('paths',{}))!=set(paths)):
        raise ValueError('Missing, stale or failed beard motion check')
    for key,n in expected.items():
        rec=report['paths'][key]
        if (rec.get('samples')!=len(paths[key]) or rec.get('intervals')!=n
                or any(rec.get(k)!=0 for k in ('contacts','flagged','worst'))):
            raise ValueError('Invalid beard motion path '+key)


def verified_runtime(report,info,mode='mix'):
    """Require the actual viewer geometry on every frame of the test."""
    meta=info['beard']
    frames=viewer_sequence(mode,info['subject'].get('performance')!='quiet')
    n=meta['count']
    size=len(frames)
    expected=dict(format=meta['format'],mesh=meta['mesh'],sha256=meta['sha256'],mode=mode,viewer=viewer_id(),
                  schedule=schedule_id(frames),parts=list(PARTS),roots=n,frames=size,
                  rootComparisons=n*size,vertexComparisons=n*size*8,shaftIntervals=n*(size-1),
                  rootSkipMm=ROOT_SKIP_MM,contacts=0,flaggedRoots=0,contactsByInterval=[0]*(size-1))
    for k,value in expected.items():
        if report.get(k)!=value:raise ValueError('Missing, stale or failed viewer hair check '+k)
    # One micron is well above float32 noise and a tenth of the root
    # exemption. A right-angle turn in one sample indicates a frame flip.
    for k,limit in (('maxRootSlipMm',.001),('maxBufferErrorMm',.001),
                    ('maxLengthChangeMm',.001),('maxStepDegrees',90.)):
        x=report.get(k)
        if type(x) not in (int,float) or not 0.<=x<limit:
            raise ValueError('Invalid viewer hair motion '+k)
