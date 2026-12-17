import {correctiveNames,studyPoses,mixPose} from '../web/poses.js'
import assert from 'node:assert/strict'
import {test} from 'node:test'
import {duration,frame,speechKeys,resolveMouth,creaseWeights,strainWeights,upperWeights,pressureWeights,peak,poseRig} from '../web/performance.js'
import {Bone,Group} from 'three'
import {readFileSync} from 'node:fs'
const face=new Set(Object.keys(JSON.parse(readFileSync('templates/packs/faceunits01.json','utf8'))))
test('The cheek stays with the dental arch through smiles and releases in a glide',()=>{
  const support=w=>[w.__buccal_gentle||0,w.__buccal_full||0]
  for(let i=0;i<=100;i++){
    const u=i/100,pose=mixPose(studyPoses.gentle,studyPoses.full,u)
    const [a,b]=support(resolveMouth(pose))
    assert.ok(Math.abs(a+b-1)<1e-6)
    assert.ok(Math.abs(b-u)<1e-5)
    for(const key of ['jawLeft','jawRight','jawForward','tongueOut']){
      assert.deepEqual(support(resolveMouth({...pose,[key]:1})),[0,0])
    }
  }
  for(const [name,w] of Object.entries(studyPoses))if(!['full','gentle'].includes(name)){
    assert.deepEqual(support(resolveMouth(w)),[0,0])
  }
})
test('A played smile crests between the fitted smiles, with the full pose still accessible',()=>{
  for(const expressive of [true,false]){
    const clip=u=>frame('Smile',u*duration.Smile,1,expressive).weights
    const at=clip(peak.Smile)
    const full=resolveMouth(studyPoses.full)
    const gentle=frame('Soft',peak.Soft*duration.Soft,1,expressive).weights
    for(const k of ['mouthSmileLeft','mouthSmileRight','jawOpen','cheekSquintLeft']){
      assert.ok(Math.abs(at[k]-(gentle[k]+full[k])/2)<1e-6,k)
      for(const dt of [-.04,.04])assert.ok(clip(peak.Smile+dt)[k]<at[k],k)
      const t=3+peak.Smile*(6.1-3)
      assert.ok(Math.abs(at[k]-frame('Reel',t,1,expressive).weights[k])<1e-6)
      assert.equal(clip(.999)[k],0)
    }
    assert.ok(full.__full>.9999)
    assert.ok(Math.abs(at.__gentle-.5)<1e-5&&Math.abs(at.__full-.5)<1e-5)
  }
})
test('Portrait skeleton animates without body joints',()=>{
  const root=new Group()
  for(const name of ['Head','Neck','EyeLeft','EyeRight'])root.add(Object.assign(new Bone(),{name}))
  const {weights,motion}=frame('Reel',3.24,1,true)
  poseRig(root,weights,motion,1)
  for(const joint of root.children){
    assert.ok(joint.quaternion.toArray().every(Number.isFinite))
    assert.notEqual(joint.quaternion.w,1)
  }
})
test('Interpolated closing corrections cannot use more than the available opening',()=>{
  const arch=Object.entries(studyPoses).filter(([,p])=>p.jawOpen>=.10)
  function check(w){
    const weights=resolveMouth(w)
    const travel=arch.reduce((sum,[key,p])=>sum+p.jawOpen*(weights['__'+key]||0),0)
    assert.ok(travel<=(weights.jawOpen||0)+1.00001e-6,'Residual at closed bite '+travel)
    return weights
  }
  for(const [key,p] of arch)assert.ok(check(p)['__'+key]>.9999,key)
  for(const mode of ['Idle','Reel','Speech']){
    for(let i=0;i<576;i++)check(frame(mode,i/30,1,true).weights)
  }
  for(let i=0;i<=120;i++){
    const w=mixPose(studyPoses.closedSmile,studyPoses.full,i/120)
    for(const jawOpen of [0,.001,.012,.09])check({...w,jawOpen})
  }
})
test('Inner cheek turns through the free jaw, open vowels and broad smiles without breaking the seal',()=>{
  const active=w=>Object.entries(resolveMouth(w)).filter(([k,v])=>k.startsWith('__lining_')&&v>0)
  for(const [k,w] of Object.entries(studyPoses)){
    const expect=['jaw','laugh','stretch','A','E','surprise'].includes(k)
    assert.deepEqual(active(w).map(([key])=>key),expect?['__lining_'+(k==='surprise'?'A':k)]:[])
    if(expect)assert.ok(active(w)[0][1]>.9999)
    if(['parted','F'].includes(k))assert.ok(resolveMouth(w).__liningArc_A>0)
    if(['A','surprise'].includes(k)){
      assert.ok(resolveMouth(w).__liningEnd_A>.9999)
      assert.ok(resolveMouth(w).__liningEase_A>.9999)
    }
    if(['neutral','closedSmile','M','pucker','O','U'].includes(k))
      assert.ok(!Object.keys(resolveMouth(w)).some(key=>key.startsWith('__lining')))
    for(let i=0;i<=100;i++){
      const weights=active(mixPose(w,{jawOpen:1},i/100))
      const total=weights.reduce((sum,[,value])=>sum+value,0)
      if(k==='jaw')assert.ok(total>.95,'Backing withdrew while the jaw was open')
      assert.ok(total<=1+1e-12)
      assert.ok(weights.every(([,value])=>value<=1))
      const state=resolveMouth(mixPose(w,{jawOpen:1},i/100))
      const wide=total-(state.__lining_A||0)-(state.__lining_E||0)
      for(const [key,u] of weights)if(key!=='__lining_A'){
        const swing=key==='__lining_E'?4*u*(1-u):4*u*(1-wide)
        assert.ok(Math.abs(state[key.replace('lining_','liningArc_')]-swing)<4e-7)
      }
      assert.ok(total+(state.__liningArc_A||0)<=1+1e-12)
      assert.ok((state.__liningEnd_A||0)<=(state.__lining_A||0))
      assert.ok((state.__liningEase_A||0)<=(state.__liningEnd_A||0)+1e-12)
      assert.ok((state.__liningLead_A||0)+(state.__liningTurn_A||0)<=(state.__liningArc_A||0)+1e-12)
    }
  }
  assert.deepEqual(active({jawOpen:.54}),[['__lining_A',1]])
  assert.equal(resolveMouth({jawOpen:.54}).__liningEnd_A,0)
  assert.equal(resolveMouth({jawOpen:.54}).__liningEase_A,0)
  assert.ok(resolveMouth({jawOpen:.32}).__liningLead_A>.85)
  assert.ok(resolveMouth(mixPose(studyPoses.full,studyPoses.A,.68)).__liningTurn_A>.60)
  assert.deepEqual(active({jawOpen:1}),[['__lining_hinge',1]])
  assert.deepEqual(active({jawOpen:1,tongueOut:.8}),[])
  assert.deepEqual(active({jawOpen:1,jawLeft:1}),[])
  for(let i=0;i<=100;i++){
    const between=active(mixPose(studyPoses.laugh,studyPoses.stretch,i/100))
    assert.ok(between.every(([k])=>['__lining_laugh','__lining_stretch'].includes(k)))
    assert.ok(Math.abs(between.reduce((sum,[,u])=>sum+u,0)-1)<1e-6)
  }
  for(const pose of [studyPoses.stretch,studyPoses.laugh,studyPoses.A,studyPoses.surprise,studyPoses.E]){
    for(const obstacle of ['tongueOut','jawLeft','jawRight','jawForward']){
      assert.deepEqual(active({...pose,[obstacle]:1}),[])
    }
  }
  for(const name of ['Speech','Reel','Stretch','Laugh','Surprise']){
    let activeFrames=0
    for(let i=0;i<duration[name]*30;i++){
      const {weights}=frame(name,i/30,1,true)
      const fold=Object.keys(weights).filter(k=>k.startsWith('__lining')&&weights[k]>0)
      if(fold.length)activeFrames++
      assert.ok(fold.every(k=>k.endsWith('_stretch')||k.endsWith('_laugh')||k.endsWith('_A')||k.endsWith('_E')))
      if(name==='Speech')assert.ok(fold.every(k=>k.endsWith('_A')||k.endsWith('_E')))
      if(name==='Surprise')assert.ok(fold.every(k=>k.endsWith('_A')))
    }
    assert.ok(activeFrames>0)
  }
})
test('A vowel starts inside the cheek and transfers continuously into the open jaw',()=>{
  const keys=['__liningArc_A','__lining_A','__liningEnd_A','__liningLead_A','__liningTurn_A',
    '__liningEase_A','__lining_hinge','__lining_E','__liningArc_E']
  for(const [from,to] of [[{},studyPoses.A],[studyPoses.full,studyPoses.A],
      [studyPoses.A,studyPoses.E],[studyPoses.E,{jawOpen:1}],[studyPoses.E,studyPoses.stretch],
      [studyPoses.surprise,{jawOpen:1}],[studyPoses.A,{jawOpen:1}],[studyPoses.A,studyPoses.surprise]]){
    let last=resolveMouth(from)
    for(let i=1;i<=600;i++){
      const step=resolveMouth(mixPose(from,to,i/600))
      for(const key of keys)assert.ok(Math.abs((step[key]||0)-(last[key]||0))<.055,key)
      last=step
    }
  }
})
test('Tongue approaches E during lip spread and rolls back through rounding',()=>{
  assert.equal(resolveMouth(studyPoses.E).__blade_E,1)
  for(const [name,w] of Object.entries(studyPoses)){
    if(name!=='E')assert.equal(resolveMouth(w).__blade_E,undefined,name)
  }
  const other=Object.entries(studyPoses).filter(([k])=>k!=='E')
  for(const [a,from] of other)for(const [b,to] of other){
    for(let i=1;i<12;i++)
      assert.equal(resolveMouth(mixPose(from,to,i/12)).__blade_E,undefined,a+' to '+b)
  }
  const half=resolveMouth(mixPose(studyPoses.E,studyPoses.O,.5))
  assert.ok(half.__blade_E>.3 && !half.__lining_E)
  assert.equal(resolveMouth({...studyPoses.E,tongueOut:.8}).__blade_E,undefined)
  // Watch the entire clip. The last syllable can hit a different limit
  // than the first E, even when both endpoint shapes agree.
  for(const rate of [30,120]){
    let before=0
    for(let i=0;i<duration.Speech*rate;i++){
      const step=frame('Speech',i/rate).weights
      const blade=step.__blade_E||0
      assert.ok(Math.abs(blade-before)<12/rate)
      assert.ok(Math.abs(4*blade*(1-blade)-(step.__bladeArc_E||0))<1e-10)
      before=blade
    }
  }
})
test('Curve values in range across the two facial performances',()=>{
  for(const expressive of [true,false]){
    for(const [key,len] of Object.entries(duration)){
      for(let i=0;i<Math.ceil(len*60);i++){
        const {weights,motion}=frame(key,i/60,1,expressive)
        for(const [k,v] of Object.entries(weights)){
          assert.ok(face.has(k)||[...correctiveNames,'__jawArc','__lipClear','__smileSquint','__smileSpeech','__tongueLift'].includes(k),'unbound key '+k)
          assert.ok(v>=0&&v<=1,k+' out of range')
        }
        assert.ok(Object.values(motion).every(Number.isFinite))
        assert.ok(creaseWeights(weights).every(v=>v>=0&&v<=1))
      }
      const neutral=frame(key,len*.42,0,expressive).weights
      assert.ok(Object.values(neutral).every(v=>v===0))
    }
  }
})
test('Mouth motion uses a single tongue control, including manual posing',()=>{
  for(const t of [0,.16,.36,.55,1]){
    const q=resolveMouth({tongueOut:t})
    assert.deepEqual(resolveMouth(q),q)
    const jaw=resolveMouth({jawOpen:1,tongueOut:t})
    assert.equal(jaw.jawOpen,1)
  }
  assert.equal(resolveMouth({tongueOut:.36}).__tongueLift,1)
  assert.equal(resolveMouth({tongueOut:1}).__tongueLift,0)
})
test('Blink closure and four independently activated regions',()=>{
  assert.equal(frame('Blink',duration.Blink*peak.Blink).weights.eyeBlinkLeft,1)
  assert.deepEqual(creaseWeights({}),[0,0,0,0])
  for(const [i,k] of ['browDownLeft','eyeBlinkLeft','browInnerUp','mouthSmileLeft'].entries()){
    const regions=creaseWeights({[k]:1})
    assert.ok(regions[i]>0)
    assert.equal(regions.filter(v=>v>0).length,1)
  }
})
test('Skin and shadow integrations match the installed Three.js shaders',async()=>{
  await import('../web/materials.js')
})
test('Opposing lateral controls do not double jaw travel',()=>{
  assert.deepEqual(resolveMouth({jawLeft:1,jawRight:1}),{jawLeft:0,jawRight:0})
  assert.deepEqual(resolveMouth({mouthLeft:.5,mouthRight:.75}),{mouthLeft:0,mouthRight:.25})
})

test('A closed pucker releases continuously into a small rounded opening',()=>{
  for(let i=0;i<=100;i++){
    const t=i*.01,w=resolveMouth(mixPose(studyPoses.pucker,studyPoses.U,t))
    assert.ok(Math.abs((w.__pucker||0)-(1-t))<1e-6)
    assert.ok(Math.abs((w.__U||0)-t)<1e-6)
  }
})
test('Closed-mouth blends retain the seal and wide releases follow their own endpoints',()=>{
  const closed=['closedSmile','pucker','anger','compress','M']
  const paths=closed.flatMap((a,i)=>closed.slice(i+1).map(b=>[a,b]))
  paths.push(['pucker','O'],['laugh','jaw'],['stretch','jaw'],['stretch','A'],['stretch','pucker'])
  for(const [a,b] of paths){
    for(let i=0;i<=100;i++){
      const u=i/100
      const input=mixPose(studyPoses[a],studyPoses[b],u)
      const w=resolveMouth(input)
      for(const [key,target] of [[a,1-u],[b,u]]){
        assert.ok(Math.abs((w['__'+key]||0)-target)<1e-6,`${a} to ${b} at ${u}: ${key}`)
      }
      assert.equal(w.__lipClear,undefined)
      assert.deepEqual(resolveMouth(w),w)
      // Independent eye motion must leave the lip interpolation alone.
      const wink=resolveMouth({...input,eyeBlinkLeft:1})
      for(const key of [a,b])assert.equal(wink['__'+key],w['__'+key])
      if(closed.includes(a)&&closed.includes(b))for(const amount of [.5,.8]){
        const soft=mixPose({},input,amount)
        const result=resolveMouth(soft)
        for(const key of [a,b])
          assert.ok(Math.abs((result['__'+key]||0)-amount*(w['__'+key]||0))<1e-6)
        assert.deepEqual(resolveMouth(result),result)
        const uneven={...soft,mouthPressLeft:soft.mouthPressLeft*.95}
        assert.equal(resolveMouth(uneven).mouthPressLeft,uneven.mouthPressLeft)
      }
    }
  }
})
test('An uneven press keeps the acting and eases the symmetric lip correction',()=>{
  const pose=mixPose(studyPoses.closedSmile,studyPoses.anger,.4)
  for(const side of ['Left','Right']){
    const key='mouthPress'+side
    let prev=resolveMouth(pose)
    for(const delta of [.01,.02,.03,.04]){
      const input={...pose,[key]:pose[key]+delta}
      const w=resolveMouth(input)
      assert.equal(w.mouthPressLeft,input.mouthPressLeft)
      assert.equal(w.mouthPressRight,input.mouthPressRight)
      assert.ok(w.__closedSmile>0&&w.__closedSmile<prev.__closedSmile)
      assert.ok(w.__anger>0&&w.__anger<prev.__anger)
      assert.deepEqual(resolveMouth(w),w)
      prev=w
    }
  }
})
test('A wide jaw release holds the cheek without recruiting it on isolated or unilateral controls',()=>{
  for(const key of ['laugh','stretch']){
    const pose=mixPose(studyPoses[key],studyPoses.jaw,.5)
    const w=resolveMouth(pose)
    assert.ok(w.mouthStretchLeft>.3&&w.mouthStretchLeft===w.mouthStretchRight)
    const stronger={...pose,mouthStretchRight:.7}
    assert.equal(resolveMouth(stronger).mouthStretchRight,.7)
    const oneSide=resolveMouth({...pose,mouthSmileLeft:0})
    assert.equal(oneSide.mouthStretchLeft,pose.mouthStretchLeft)
    assert.deepEqual(resolveMouth({...w}),w)
  }
  for(const w of [{jawOpen:.78},{mouthSmileLeft:1},{mouthStretchRight:1}]){
    const result=resolveMouth(w)
    for(const side of ['Left','Right'])assert.equal(result['mouthStretch'+side],w['mouthStretch'+side])
  }
})
test('The lip wall releases between the measured smiles without moving either endpoint',()=>{
  let prev=0
  for(let i=0;i<=100;i++){
    const t=i/100
    const w=resolveMouth(mixPose(studyPoses.closedSmile,studyPoses.gentle,t))
    assert.ok(Math.abs((w.__gentle||0)-t)<1e-6)
    assert.ok(Math.abs((w.__closedSmile||0)-(1-t))<1e-6)
    assert.ok(Math.abs((w.__lipClear||0)-4*t*(1-t))<1e-6)
    assert.ok((w.__gentle||0)>=prev)
    assert.deepEqual(resolveMouth(w),w)
    prev=w.__gentle||0
  }
  for(const key of ['mouthPressLeft','mouthPressRight','mouthSmileLeft','mouthSmileRight']){
    const w=resolveMouth({[key]:1})
    assert.equal(w.__M,undefined)
    assert.equal(w.__lipClear,undefined)
  }
})

test('A wink releases expression compression only at the closing eye',()=>{
  for(const pose of ['full','laugh','stretch','surprise']){
    for(const side of ['Left','Right']){
      const keep=side==='Left'?'Right':'Left'
      const key='__lid_'+pose
      const ref=resolveMouth(studyPoses[pose])
      assert.ok(ref[key+keep]>.99)
      for(const amount of [.1,.5,.75,1]){
        const w=resolveMouth({...studyPoses[pose],['eyeBlink'+side]:amount})
        assert.equal(w[key+keep],ref[key+keep])
        assert.ok(Math.abs((w[key+side]||0)-(1-amount)*ref[key+side])<.00001)
        assert.deepEqual(resolveMouth(w),w)
      }
    }
  }
})

test('The two relief strips interpolate their own observations exactly',()=>{
  const strips=[
    [['gentle','full','laugh','stretch'],strainWeights],
    [['compress','anger','surprise','stretch'],w=>upperWeights(w,'Left')],
    [['compress','anger','surprise','stretch'],w=>upperWeights(w,'Right')]
  ]
  for(const [keys,weights] of strips){
    for(const k of keys){
      const w=weights(resolveMouth(studyPoses[k]))
      assert.ok(w.every((v,i)=>Math.abs(v-Number(keys[i]===k))<1e-10))
    }
    for(const k of ['neutral','blink'])assert.deepEqual(weights(resolveMouth(studyPoses[k])),[0,0,0,0])
    for(const [clip,seconds] of Object.entries(duration)){
      for(let f=0;f<=seconds*30;f++){
        const w=weights(frame(clip,f/30,1,true).weights)
        assert.ok(w.every(v=>Number.isFinite(v)&&v>=-1e-8))
        assert.ok(w.reduce((a,b)=>a+b,0)<=1.000001)
      }
    }
  }
})
test('Unilateral brow pressure and a wink are resolved separately',()=>{
  for(const side of ['Left','Right']){
    const other=side==='Left'?'Right':'Left'
    const push={['eyeBlink'+side]:.8,['browDown'+side]:.8,['cheekSquint'+side]:.72}
    assert.deepEqual(upperWeights({['eyeBlink'+side]:1},side),[0,0,0,0])
    const w=resolveMouth(push)
    assert.ok(upperWeights(w,side)[0]>.4)
    assert.deepEqual(upperWeights(w,other),[0,0,0,0])
  }
})

test('The pressure arc lifts only the lid that closes under load',()=>{
  for(const side of ['Left','Right']){
    const other=side==='Left'?'Right':'Left'
    for(const level of [0,.25,.5,.75,1]){
      const w=resolveMouth({...studyPoses.compress,['eyeBlink'+side]:level})
      assert.equal(w['__squeeze'+side]||0,level)
      assert.equal(w['__squeeze'+other],1)
      assert.deepEqual(resolveMouth(w),w)
      assert.equal(upperWeights(w,side)[0],level)
    }
  }
  assert.ok(!resolveMouth(studyPoses.blink).__squeezeLeft)
})

test('The cheek fields survive lip closure, stay local and release into a smile',()=>{
  const keys=['neutral','closedSmile','compress','anger']
  for(const side of ['Left','Right']){
    keys.forEach((key,i)=>{
      const w=pressureWeights(resolveMouth(studyPoses[key]),side)
      assert.ok(w.every((x,j)=>Math.abs(x-Number(i===j))<1e-8))
    })
    for(const k of ['full','laugh','stretch','gentle']){
      const p=pressureWeights(resolveMouth(studyPoses[k]),side)
      assert.ok(p.every(v=>Math.abs(v)<1e-6))
    }
    const sneer={['noseSneer'+side]:.94}
    const other=side==='Left'?'Right':'Left'
    assert.ok(pressureWeights(sneer,side)[2]>.9)
    assert.deepEqual(pressureWeights(sneer,other),[1,0,0,0])
    assert.deepEqual(pressureWeights(resolveMouth(studyPoses.blink),side),[1,0,0,0])
    for(const [clip,seconds] of Object.entries(duration)){
      for(let f=0;f<=seconds*30;f++){
        const w=frame(clip,f/30,1,true).weights
        const p=pressureWeights(w,side)
        assert.ok(p.every(v=>v>=-1e-8&&Number.isFinite(v)))
        assert.ok(p.reduce((a,b)=>a+b,0)<=1.000001)
      }
    }
  }
})


import {oralProfile,applyOral} from '../web/oral.js'
test('Oral illumination follows the opening and forward travel even without jaw motion',()=>{
  const arc=[-20,-10,0,10,20]
  const points=(up,lo,z)=>[up,lo].flatMap(a=>arc.flatMap(x=>[x,a*(1-x*x/400),z]))
  const base=points(0,0,0)
  const offset=(up,lo,z)=>points(up,lo,z).map((v,i)=>v-base[i])
  const trace=oralProfile({originMeters:[0,0,0],unit:1000,split:5,rest:base,incisors:Array(33).fill(-1),
    deltas:{mouthUpperUpLeft:offset(5,-3,0),mouthPucker:offset(0,0,7)}})
  const rest=trace.update({}),open=trace.update({mouthUpperUpLeft:1})
  assert.ok(open>rest+.5)
  assert.equal(trace.samples.value[64],5)
  assert.equal(trace.samples.value[65],-3)
  assert.ok(trace.update({mouthUpperUpLeft:1,mouthPucker:1})<open)
  assert.equal(trace.update({jawOpen:.8}),rest)
  assert.equal(oralProfile(null),null)
})

test('Wet returns follow both depth and height even where lateral coordinates repeat',()=>{
  const upper=[-18,0,-12,-18,0,-6,0,0,0,18,0,-6,18,0,-12]
  const moves=[0,0,0,0,6,-6,0,6,0,0,6,-6,0,0,0]
  const spec={originMeters:[0,0,0],unit:1000,split:5,rest:[...upper,...upper],
    incisors:Array(33).fill(-1),deltas:{smile:[...moves,...Array(15).fill(0)]}}
  const sample=oralProfile(spec)
  sample.update({__lining_E:1})
  assert.equal(sample.articulated.value,1)
  sample.update({__lining_A:.25,__lining_E:.5,__liningTurn_A:.125})
  assert.equal(sample.articulated.value,.875)
  sample.update({__liningLead_A:.75,__lining_A:.55})
  assert.equal(sample.articulated.value,1)
  sample.update({})
  assert.equal(sample.articulated.value,0)
  const t=sample.turns.value
  assert.deepEqual(Array.from(t.slice(0,6)),[-18,0,-12,-18,0,-7.5])
  assert.deepEqual(Array.from(t.slice(15,21)),[18,0,-12,18,0,-7.5])
  assert.deepEqual(sample.seal.value.toArray(),[1,1,1])
  sample.update({smile:1})
  assert.deepEqual(Array.from(t.slice(3,6)),[-18,4.5,-12])
  assert.deepEqual(Array.from(t.slice(9,12)),[-18,0,-7.5])
  assert.deepEqual(Array.from(t.slice(18,21)),[18,4.5,-12])
  assert.deepEqual(Array.from(t.slice(24,27)),[18,0,-7.5])
  sample.update({})
  assert.equal(t[4],0)
  assert.deepEqual(sample.roll.value.toArray(),[1,1,1,1])
  const tuned=oralProfile({...spec,contactContrast:[.62,.45,23.],tongueShade:[.4,1.3,.52,.7]})
  for(const name of ['Skin','Gingiva','Teeth','Mouth','Tongue']){
    const shader={uniforms:{},vertexShader:'#include <morphtarget_vertex>',fragmentShader:'#include <opaque_fragment>'}
    applyOral(shader,tuned,name)
    assert.equal(shader.uniforms.lipTurn,tuned.turns)
    assert.deepEqual(shader.uniforms.sealContrast.value.toArray(),[.62,.45,23.])
    assert.deepEqual(shader.uniforms.tongueShade.value.toArray(),[.4,1.3,.52,.7])
    if(['Teeth','Gingiva'].includes(name)){
      assert.match(shader.fragmentShader,/float upper=1\.-step\(\.5,vMapUv\.y\)/)
    }
    assert.match(shader.fragmentShader,/rollDistance\(vMouth\)/)
  }
})


test('The F geometry check samples the actual speech key times',()=>{
  const keys=speechKeys(),peaks=keys.filter(k=>k.phone==='f')
  assert.ok(peaks.length>=2)
  assert.ok(keys.every((item,i)=>i===0||item.time>keys[i-1].time))
  for(const key of peaks)assert.ok(frame('Speech',key.time).weights.__F>.97)
  keys[0].phone='changed'
  assert.equal(speechKeys()[0].phone,'rest')
})
