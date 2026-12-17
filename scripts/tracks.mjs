// Sample the viewer's facial performance in seconds. This path has no browser dependency.
import {frame, duration, poseRig, creaseWeights} from '../web/performance.js'
import {Euler,Quaternion} from 'three'
const expressive=process.argv[2]==='1'
const rate=Number(process.argv[3]||30)
const gaze=process.argv[4]?JSON.parse(process.argv[4]):undefined
const turns=process.argv[5]?JSON.parse(process.argv[5]):{}
const clips={}
const skeleton=new Map()
const rig={
  getObjectByName(name){
    if(!skeleton.has(name))skeleton.set(name,{rotation:new Euler()})
    return skeleton.get(name)
  }
}
for(const [side,s] of [['Left',1],['Right',-1]]){
  rig.getObjectByName(side+'Arm').rotation.z=-s*.51
  rig.getObjectByName(side+'ForeArm').rotation.x=.47
}
for(const [name,seconds] of Object.entries(duration)){
  const samples=Math.round(rate*seconds)
  const clip=clips[name]={seconds,times:[],channels:[],bones:{},regions:[]}
  for(let i=0;i<=samples;i++){
    const t=i===samples?seconds:i*seconds/samples
    const {motion,weights}=frame(name,t,1,expressive)
    for(const [k,v] of Object.entries(weights)){
      if(!Number.isFinite(v)||v<0||v>1)throw Error('Invalid weight '+k)
    }
    poseRig(rig,weights,motion,1,gaze,turns)
    clip.times.push(t)
    clip.channels.push(weights)
    clip.regions.push(creaseWeights(weights))
    for(const [key,bone] of skeleton){
      const xyzw=new Quaternion().setFromEuler(bone.rotation).normalize().toArray()
      ;(clip.bones[key]??=[]).push(xyzw)
    }
  }
}
process.stdout.write(JSON.stringify(clips))
