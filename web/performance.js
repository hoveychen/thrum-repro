// Timeline in seconds, morph weights in ARKit neutral-relative units.
// No renderer dependency. The same evaluated tracks are used for GLB clips.
import {resolvePoses,studyPoses,smilePose,mixPose,squeeze} from './poses.js'
export const duration={Idle:7.6,Blink:2.5,Smile:4.2,Frown:4.6,Speech:5.8,Compress:3.7,Stretch:3.9,Soft:4.6,Laugh:4.15,Surprise:3.55,Pucker:3.2,Reel:19.2}
export const peak={Idle:0,Blink:.247,Smile:.43,Frown:.48,Speech:.385,Compress:.46,Stretch:.48,Soft:.42,Laugh:.425,Surprise:.47,Pucker:.44}
const clamp=x=>Math.min(1,Math.max(0,x))
function smooth(a,b,t){const x=clamp((t-a)/(b-a));return x*x*(3-2*x)}
const hold=(t,a,b,c,d)=>smooth(a,b,t)*smooth(d,c,t)
const pulse=(t,c,r)=>Math.exp(-((t-c)**2)/(r*r))
const blink=(t,start)=>hold(t,start,start+.078,start+.117,start+.271)
export const reel=[[0,'Idle'],[1.65,'Blink'],[3.0,'Smile'],[6.1,'Frown'],[9.15,'Speech'],[14.45,'Compress'],[16.8,'Stretch'],[19.2,'Idle']]
const vowels={
  rest:[0,0,0,0,0,0],m:[.03,0,0,0,0,.7],a:[.487,.051,0,.34,.18,0],
  e:[.201,0,.69,.265,.225,0],o:[.353,.65,0,.035,.01,0],u:[.207,.792,0,.015,0,0],
  f:[.12,0,.08,.32,0,.03],s:[.095,.06,.22,.11,.08,.07],l:[.28,0,.13,.18,.16,0]
}
const syllables=[[0,'rest'],[.27,'m'],[.44,'a'],[.62,'l'],[.8,'e'],[.97,'s'],[1.11,'u'],[1.31,'m'],[1.5,'o'],[1.74,'f'],[1.89,'e'],[2.04,'s'],[2.24,'a'],[2.49,'l'],[2.61,'e'],[2.84,'rest'],[3.12,'f'],[3.27,'o'],[3.45,'u'],[3.64,'s'],[3.85,'m'],[4.04,'e'],[4.28,'l'],[4.49,'a'],[4.61,'s'],[4.77,'e'],[5.02,'o'],[5.27,'m'],[5.55,'rest'],[5.8,'rest']]
// Keep the verification samples on the same timeline as the viewer.
export function speechKeys(){
  return syllables.map(([time,phone])=>({time,phone}))
}
function speech(t){
  const i=Math.max(1,syllables.findIndex(a=>a[0]>=t))
  const [a,k]=syllables[i-1],[b,j]=syllables[i]
  return vowels[k].map((v,n)=>v+(vowels[j][n]-v)*smooth(a,b,t))
}
export function resolveMouth(w){
  // These two axes are bipolar. Simultaneously pushing the jaw to both
  // sides would otherwise double the depression and forward excursion.
  for(const name of ['jaw','mouth'])if(w[name+'Left']>0&&w[name+'Right']>0){
    const net=w[name+'Left']-w[name+'Right']
    w={...w,[name+'Left']:clamp(net),[name+'Right']:clamp(-net)}
  }
  if(!(w.tongueOut>0))return resolvePoses(w)
  const t=clamp(w.tongueOut), ready=.36
  return resolvePoses({...w,jawOpen:Math.max(w.jawOpen||0,.623*clamp(t/ready)),
    __tongueLift:t<=ready?t/ready:(1-t)/(1-ready)})
}
export function frame(mode,t,amount=1,expressive=true){
  if(amount!==1){
    const result=frame(mode,t,1,expressive)
    for(const name in result.weights)result.weights[name]*=clamp(amount)
    result.weights=resolveMouth(result.weights)
    return result
  }
  t=t%duration[mode]
  if(mode==='Reel'){
    let i=reel.findIndex(a=>a[0]>t)-1
    const [start,action]=reel[i],end=reel[i+1][0]
    const sub=frame(action,(t-start)/(end-start)*duration[action],amount,expressive)
    sub.motion=movement(t,mode)
    return sub
  }
  const len=duration[mode],u=t/len
  const w={}
  const both=(k,n,r=1)=>{w[k+'Left']=clamp(n);w[k+'Right']=clamp(n*r)}
  const env=hold(u,.035,.32,.56,.915)
  const q=env*amount
  let close=0
  switch(mode){
    case 'Idle': {
      close=blink(t,1.52)+blink(t,4.87)+blink(t,5.24)*.67
      both('eyeSquint',.055+.045*Math.sin(t*1.65))
      both('mouthSmile',.05*pulse(t,4.2,1.3),.73)
      w.browInnerUp=.076*pulse(t,3.8,1.15)
      w.jawOpen=.014*pulse(t,3.37,.68)
      break
    }
    case 'Blink':
      close=amount*(blink(t,.514)+blink(t,1.624))
      both('cheekSquint',close*.09)
      break
    case 'Smile':
    case 'Soft': {
      // Play a conversational smile between this rig's gentle and full
      // poses. Keep the whole excursion in the fitted broad smile, Laugh
      // and the manual controls. Roll through the crest without a freeze.
      const soft=expressive?.592:.681
      const elapsed=mode==='Soft'?hold(u,.028,expressive?.344:.395,.566,.942):
        hold(u,.028,peak.Smile,peak.Smile,.942)
      const q=elapsed*(mode==='Soft'?soft:(soft+1)/2)
      Object.assign(w,smilePose(q,expressive))
      // Slight timing differences across the two sides, decaying at the
      // measured poses. The quiet take leads with the right corner.
      const k=expressive?'Left':'Right'
      w['mouthSmile'+k]=clamp((w['mouthSmile'+k]||0)+.038*Math.sin(elapsed*3.14159265))
      close=blink(t,len*(expressive?.746:.672))
      break
    }
    case 'Frown':
      Object.assign(w,mixPose({},studyPoses.anger,q))
      close=blink(t,len*.166)
      break
    case 'Compress':
      Object.assign(w,mixPose({},studyPoses.compress,q))
      close=hold(u,.12,.33,.62,.855)*amount
      break
    case 'Stretch':
    case 'Laugh':
    case 'Pucker':
    case 'Surprise': {
      const pose=studyPoses[mode.toLowerCase()]
      if(mode==='Laugh'){
        const voice=1-.12*pulse(u,.358,.031)-.20*pulse(u,.55,.051)
        Object.assign(w,mixPose(smilePose(q,expressive),pose,hold(u,.10,.32,.55,.856)))
        w.jawOpen*=voice
        close=.57*blink(t,len*.59)
      }else Object.assign(w,mixPose({},pose,q))
      break
    }
    case 'Speech': {
      const [jaw,funnel,spread,up,down,press]=speech(t).map(x=>x*amount)
      const beat=pulse(t,.75,.49)+pulse(t,2.2,.36)+pulse(t,4.35,.44)
      // Each fitted arch already reproduces its own vowel aperture.
      w.jawOpen=jaw
      w.mouthFunnel=funnel*.784
      w.mouthPucker=funnel*1.05
      both('mouthStretch',spread*.88)
      both('mouthUpperUp',up)
      both('mouthLowerDown',down*.72)
      w.mouthShrugLower=Math.min(.59,1.15*jaw+.36*funnel)
      both('mouthPress',press)
      w.mouthRollLower=(pulse(t,1.74,.07)+pulse(t,3.12,.071))*.26*amount
      w.mouthClose=press*.019+funnel*.140
      w.tongueOut=.132*(pulse(t,.62,.079)+pulse(t,2.49,.065)+pulse(t,4.28,.071))*amount
      w.jawLeft=.09*beat*amount*smooth(.03,.24,jaw)
      w.browInnerUp=.31*beat*amount
      both('browOuterUp',.15*beat*amount,.61)
      both('eyeSquint',.18*pulse(t,3.5,.51))
      close=blink(t,.99)+blink(t,2.81)+blink(t,5.02)
      break
    }
  }
  both('eyeBlink',close)
  return {weights:resolveMouth(w),motion:movement(t,mode)}
}
function movement(t,mode) {
  const phase=2*Math.PI*t/duration[mode]
  const speech=mode==='Speech'||mode==='Reel'
  const energy=speech?1.64:1
  const alive=mode==='Idle'||speech
  const glance=alive?(hold(t,.33,.45,1.08,1.2)-.65*hold(t,3.06,3.14,3.85,3.96)):0
  return {
    breath:Math.sin(phase*(mode==='Reel'?5:mode==='Idle'?2:1)),
    yaw:.042*energy*Math.sin(phase*2)+glance*.033,
    pitch:.025*energy*Math.sin(phase*3)+.014*Math.sin(phase*2),
    roll:.016*energy*Math.sin(phase),
    gazeX:glance*.065+.008*Math.sin(phase*4),
    gazeY:.013*Math.sin(phase*3)+glance*.016,
  }
}
// Four registered smile observations share their weights with the mesh.
// Keep a manual unilateral smile local to that side of the face.
export function strainWeights(w){
  const gentle=(w.__gentle||0)+.41*(w.__closedSmile||0)
  const result=[gentle,w.__full||0,w.__laugh||0,w.__stretch||0]
  const sum=result.reduce((a,b)=>a+b,0)
  if(sum>1)return result.map(x=>x/sum)
  return result
}
// Lower-face strain continues with the lips shut. Treat neutral as the
// unoccupied interval, leaving room for the first strip as the smile opens.
// A simple blink must not recruit the nasolabial and mentalis observations.
export function pressureWeights(w,side){
  const closed=clamp(w.__closedSmile||0)
  const compress=clamp(w.__compress||0)
  const frown=clamp(w.__anger||0)
  const named=closed+compress+frown
  if(named>=1)return [0,closed/named,compress/named,frown/named]
  const spend=Math.min(1,(w.__gentle||0)+(w.__full||0)+(w.__laugh||0)+(w.__stretch||0))
  const free=Math.max(0,1-spend-named)
  const nose=clamp(w['noseSneer'+side]||0)
  const sad=clamp(w['mouthFrown'+side]||0)
  const raise=nose*(1-sad)
  return [free*(1-raise-sad),closed,compress+raise*free,frown+sad*free]
}
// Hard compression, brow tension, surprise and open smile. The named
// studies interpolate exactly. Partial ARKit controls contribute only
// the motion not already explained by a study. A blink alone adds none.
export function upperWeights(w,side){
  const hard=squeeze(w,side)
  const u=[hard,w.__anger||0,w.__surprise||0,w.__stretch||0]
  const sum=u.reduce((a,b)=>a+b,0)
  if(sum>=1)return u.map(x=>x/sum)
  const get=k=>clamp(w[k+side]||0)
  const down=get('browDown'),up=.61*get('browOuterUp')+.39*clamp(w.browInnerUp||0)
  const force=clamp(down+.25*get('noseSneer')+.34*get('eyeSquint')*(1-get('mouthSmile')))
  const free=1-sum
  u[1]+=free*force
  u[2]+=free*(1-force)*up
  return u
}
export function creaseWeights(w){
  const mean=k=>((w[k+'Left']||0)+(w[k+'Right']||0))*.5
  return [
    clamp(mean('browDown')+.52*mean('noseSneer')),
    clamp(.87*mean('cheekSquint')+.31*mean('eyeBlink')+.51*mean('eyeSquint')),
    clamp(.64*(w.browInnerUp||0)+.56*mean('browOuterUp')+.13*mean('eyeWide')),
    clamp(mean('mouthSmile')+.46*mean('mouthFrown')+.49*mean('noseSneer')+.29*(w.jawOpen||0))
  ]
}
export function gazePitch(weights,pitchByPose={}){
  // A registered expression may include a small change of focus. Keep
  // both eyes coupled, and yield to explicit gaze and blink controls.
  let pitch=0
  for(const [pose,angle] of Object.entries(pitchByPose))pitch+=angle*(weights['__'+pose]||0)
  const amount=Math.max(...['Left','Right'].flatMap(side=>['eyeLookUp','eyeLookDown','eyeLookIn','eyeLookOut'].map(k=>weights[k+side]||0)))
  const blink=Math.min(weights.eyeBlinkLeft||0,weights.eyeBlinkRight||0)
  return Math.max(-.09,Math.min(.09,pitch))*(1-clamp(amount*2.5))*(1-clamp(blink))
}
export function poseRig(root,weights,motion,intensity,gaze=[0,.016],pitchByPose={}){
  const shift=gazePitch(weights,pitchByPose)
  const m=motion||{pitch:0,yaw:0,roll:0,breath:0,gazeX:0,gazeY:0}
  const bone=k=>root.getObjectByName(k)
  const b=intensity
  bone('Head').rotation.set(m.pitch*b,m.yaw*b,m.roll*b)
  bone('Neck').rotation.set(m.pitch*b*.2,m.yaw*b*.24,m.roll*b*.24)
  const spine=bone('Spine2')
  if(spine)spine.rotation.x=-m.breath*.006*b
  for(const [side,s] of [['Left',1],['Right',-1]]){
    const shoulder=bone(side+'Shoulder')
    if(shoulder)shoulder.rotation.z=m.breath*b*.01*s
    const x=(weights['eyeLookOut'+side]||0)-(weights['eyeLookIn'+side]||0)
    const y=(weights['eyeLookUp'+side]||0)-(weights['eyeLookDown'+side]||0)
    bone('Eye'+side).rotation.set((-m.pitch*1.2-m.gazeY)*b-y*.21-gaze[1]-shift,(m.gazeX-m.yaw*1.24)*b+gaze[0]+s*x*.28-s*.022,0)
  }
}
export function bindFace(root){
  const meshes=[],names=new Set()
  root.traverse(o=>{
    if(!o.morphTargetDictionary)return
    const list=Object.entries(o.morphTargetDictionary)
    list.forEach(([k])=>{if(!k.startsWith('__'))names.add(k)})
    meshes.push([o,list])
  })
  return {names:[...names].sort(), apply(weights){
    for(const [o,list] of meshes)for(const [key,i] of list)o.morphTargetInfluences[i]=clamp(weights[key]||0)
  }}
}
