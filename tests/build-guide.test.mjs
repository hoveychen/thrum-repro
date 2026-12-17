import test from 'node:test'
import assert from 'node:assert/strict'
import {buildSteps,planCommand,stageFor} from '../web/build-guide.js'

const info={subject:{faceOnly:true},fitting:{cameras:13,poses:19},clips:{Reel:1},levels:{0:{},1:{},2:{}}}
const actor={id:'invented',pipeline:{version:1,concept:'import',
  steps:['init','capture','target','angles','fit-capture','hair-views','hair-volume','rebuild',
         'hair-roots','hair','verify','review','publish'].map(id=>({id}))},
  hair:{style:'reference',anchors:{strands:61994,guides:2600},studies:{'hair-volume':'v','hair-views':'a','hair-mask':'m'}}}

test('Copying an observed style starts a new subject with an offline plan and the same capture choices',()=>{
  const text=planCommand(actor,info)
  assert.equal(text,'python thrum.py create new_character --image portrait.png --fitted --skip-retexture --hair recipe --hair-study-rgb --hair-roots --plan')
  const dense=structuredClone(actor)
  dense.hair.studies['hair-normal']='n'
  dense.hair.studies['hair-depth']='d'
  dense.pipeline.steps.push({id:'retexture'})
  assert.equal(planCommand(dense,{...info,subject:{faceOnly:false}}),
    'python thrum.py create new_character --image portrait.png --recipe templates/recipe-wardrobe.json --fitted --hair recipe --hair-study --hair-roots --plan')
  assert.throws(()=>planCommand({...actor,id:'bad id'},info),/subject ID/)
})

test('Build order follows the actual plan, with study fallback for missing cameras',()=>{
  const chapters=[{id:'concept',plates:[{key:'concept'}]},
    {id:'hair',plates:['hair-views','hair-left','hair-ends','hair-volume','hair-mask'].map(key=>({key}))}]
  const steps=buildSteps(actor,info,chapters)
  assert.deepEqual(steps.map(s=>s.task.id),actor.pipeline.steps.map(s=>s.id))
  assert.equal(stageFor('hair','hair-views',steps).task.id,'hair-views')
  assert.equal(stageFor('hair','hair-left',steps).task.id,'hair-roots')
  assert.equal(stageFor('hair','hair-ends',steps).task.id,'hair')
  assert.match(steps.find(s=>s.task.id==='hair').task.script,/61,994/)
  assert.match(steps.find(s=>s.task.id==='hair-views').task.provider,/Nano Banana/)
  assert.match(steps.find(s=>s.task.id==='hair-volume').task.provider,/Tripo Studio/)
  assert.equal(steps.find(s=>s.task.id==='hair').task.skill,'thrum-hair-review')
  assert.deepEqual(buildSteps({id:'old'},info,chapters),[])
})

test('An offline crop and a face without hair need no capture switches',()=>{
  const face={id:'actor',pipeline:{version:1,steps:[{id:'init'},{id:'publish'}]}}
  assert.equal(planCommand(face,info),'python thrum.py create new_character --image portrait.png --basic --skip-retexture --plan')
  face.hair={style:'crop'}
  face.pipeline.steps.splice(1,0,{id:'hair'})
  assert.match(planCommand(face,info),/--hair crop --plan$/)
})

test('Photographic plans preserve the profile, captured motion and hair study',()=>{
  const photo=structuredClone(actor)
  photo.pipeline.photographic=true
  photo.pipeline.compact=true
  photo.pipeline.steps=photo.pipeline.steps.filter(s=>!['fit-capture','hair-roots'].includes(s.id))
  photo.pipeline.steps.push({id:'retexture'},{id:'hair-mask'})
  photo.hair.studies['hair-normal']='n'
  photo.hair.studies['hair-depth']='d'
  assert.equal(planCommand(photo,info),
    'python thrum.py create new_character --image portrait.png --photographic --basic --hair recipe --hair-study --plan')
  delete photo.pipeline.compact
  photo.pipeline.steps.push({id:'fit-capture'})
  assert.match(planCommand(photo,info),/--photographic --fitted/)
})
