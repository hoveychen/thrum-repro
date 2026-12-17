"""Sample public controls before the viewer resolves fitted correctives."""
from functools import lru_cache
import json
import subprocess
from occlusion import ROOT

SEALED=('closedSmile','pucker','anger','compress','M')
RELEASES=(('pucker','O'),('laugh','jaw'),('stretch','jaw'),('stretch','A'),('stretch','pucker'))


@lru_cache(maxsize=3)
def blend_tracks(steps,amount=1):
    # Generate every pair independently of the driver's chosen path list.
    # A linear blend of already-resolved weights would bypass the live solver.
    program="""
    import {studyPoses,mixPose} from './web/poses.js'
    import {resolveMouth} from './web/performance.js'
    const steps=Number(process.argv[1]),amount=Number(process.argv[2]),tracks=[]
    const keys=amount===1?Object.keys(studyPoses):JSON.parse(process.argv[3])
    for(const [i,a] of keys.entries())for(const b of keys.slice(i+1)){
      const frames=Array.from({length:steps+1},(_,j)=>
        resolveMouth(mixPose({},mixPose(studyPoses[a],studyPoses[b],j/steps),amount)))
      tracks.push([a,b,frames])
    }
    console.log(JSON.stringify(tracks))
    """
    return json.loads(subprocess.check_output(
        ['node','--input-type=module','-e',program,str(steps),str(amount),json.dumps(SEALED)],cwd=ROOT))

def contact_tracks(steps):
    for a,b,track in blend_tracks(steps):
        if (a in SEALED and b in SEALED) or (a,b) in RELEASES or (b,a) in RELEASES:
            yield a,b,track
