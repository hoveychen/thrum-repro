"""Portable glTF weight and rotation clips generated from the same curves as the viewer."""
from functools import lru_cache
import subprocess,json
import numpy as np
from base import ROOT,FACS

@lru_cache(maxsize=3)
def control_paths(steps=12,smiles=False):
    """Use the viewer's public pose mixer including correctives."""
    query="""import {studyPoses,studyFrame,mixPose} from './web/poses.js'
    import {resolveMouth} from './web/performance.js'
    const n=Number(process.argv[1]),out={}
    const add=(name,f)=>out[name]=Array.from({length:n+1},(_,i)=>resolveMouth(f(i/n)))
    for(const k in studyPoses)add(k,t=>studyFrame(k,t))
    add('hinge',t=>({jawOpen:t}))
    add('smile',t=>({mouthSmileLeft:t,mouthSmileRight:t}))
    // Every pair of public gestures, including a tight seal against
    // a large corner excursion. Resolve the intermediate controls afresh.
    const poses=Object.keys(studyPoses)
    for (const [i,a] of poses.entries())for(const b of poses.slice(i+1))
      add(a+'.'+b,t=>mixPose(studyPoses[a],studyPoses[b],t))
    for (const k of ['jawLeft','jawRight','jawForward','tongueOut'])
      add('hinge.'+k,t=>({jawOpen:1,[k]:t}))
    if(process.argv[2]==='yes')for(const key of ['gentle','full'])
      for(const k of ['jawLeft','jawRight','jawForward','tongueOut'])
        add(key+'.'+k,t=>({...studyPoses[key],[k]:t}))
    process.stdout.write(JSON.stringify(out))"""
    return json.loads(subprocess.check_output(['node','--input-type=module','-e',query,str(steps),'yes' if smiles else 'no'],cwd=ROOT))


@lru_cache(maxsize=6)
def performances(expressive,rate,gaze=(0.,.016),turns=()):
    raw=subprocess.check_output(['node',str(ROOT/'scripts/tracks.mjs'),str(int(expressive)),str(rate),json.dumps(gaze),json.dumps(dict(turns))],cwd=ROOT)
    clips=json.loads(raw)
    for name,data in clips.items():
        used={k for w in data['channels'] for k in w}
        extra={k for k in used-set(FACS) if not k.startswith('__')}
        if extra:raise ValueError((name,extra))
    return clips

def embed_clips(doc,fit,lod):
    g=doc.g
    expressive=fit.cfg.get('performance','standard')!='quiet'
    rate=30 if lod!=2 else 15
    from pupil import settings
    optics=settings(fit)
    clips=performances(expressive,rate,tuple(optics['gaze']),tuple(optics['pitchByPose'].items()))
    g['animations']=[]
    for name,data in clips.items():
        anim={'name':name,'channels':[],'samplers':[]}
        times=np.asarray(data['times'],'f')
        time=doc.acc(times,True)
        def curve(node,path,array):
            out=doc.acc(np.asarray(array,'f'))
            i=len(anim['samplers'])
            anim['samplers'].append({'input':time,'interpolation':'LINEAR','output':out})
            anim['channels'].append({'sampler':i,'target':{'node':node,'path':path}})
        for key,track in data['bones'].items():
            if key not in doc.bones:continue
            curve(doc.bones[key],'rotation',track)
        for node_id,node in enumerate(g['nodes']):
            if 'mesh' not in node:continue
            mesh=g['meshes'][node['mesh']]
            keys=mesh.get('extras',{}).get('targetNames')
            if not keys:continue
            values=np.array([[w.get(k,0.) for k in keys] for w in data['channels']],'f')
            if np.any(values):curve(node_id,'weights',values.ravel())
        g['animations'].append(anim)
    g['asset']['extras']={'units':'meters','source':'Thrum','sampleRate':rate,
                          'wrinkleChannels':['furrow','eyes','brow','smile'],
                          'wrinkleTexture':'wrinkles.png','closedLidTexture':'blink.png',
                          'tongueInbetween':{'node':'Tongue','target':'__tongueLift','driver':'tongueOut',
                                            'samples':[[0,0],[.36,1],[1,0]],'jawMinimum':[[0,0],[.36,.623],[1,.623]]}}
    if any('_TISSUE' in m['primitives'][0]['attributes'] for m in g['meshes']):
        g['asset']['extras']['skinTransport']={'node':'Face','attribute':'_TISSUE',
            'channels':['thinTransmission','signedCurvaturePerMm','broadObscurance','nearObscurance'],'reference':'neutral'}
    return {k:d['seconds'] for k,d in clips.items()}
