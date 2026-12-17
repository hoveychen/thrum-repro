import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {motion,fibreGeometry,attachHair,attachments,skinFollower,groomBounds} from '../web/hair.js'

test('Camera limits include the fitted chin and the gathered tips in the face rest frame',()=>{
  const bone=new T.Bone()
  const inv=new T.Matrix4().makeTranslation(0,-1.5,.1)
  const geometry=new T.BufferGeometry()
  geometry.setAttribute('position',new T.Float32BufferAttribute([-.08,1.36,-.09,.08,1.59,.07],3))
  const face={geometry,skeleton:{bones:[bone],boneInverses:[inv]},bindMatrix:new T.Matrix4()}
  const strands={origin:[-.1,-.07,-.18],step:[.2/65535,.21/65535,.18/65535]}
  const box=groomBounds(face,bone,{strands})
  assert.ok(Math.abs(box.min.y-1.36)<1e-6)
  assert.ok(Math.abs(box.min.z+.28)<1e-6)
  assert.ok(Math.abs(box.max.y-1.64)<1e-6)
  assert.ok(Math.abs(box.max.z-.07)<1e-6)
  assert.equal(groomBounds(face,bone,{}),null)
  assert.equal(inv.elements[13],-1.5)
})

function initial(){return {time:0,velocity:0,lag:0}}

test('Moving skin carries pins and the undercoat without accumulating or changing width',()=>{
  const head=new T.BufferGeometry()
  head.setAttribute('position',new T.Float32BufferAttribute([0,0,0,1,0,0,0,1,0],3))
  head.setIndex([0,1,2])
  head.morphAttributes.position=[new T.Float32BufferAttribute([0,0,.002,0,0,0,0,0,.001],3)]
  head.morphTargetsRelative=true
  const face=new T.Mesh(head)
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.Float32BufferAttribute([0,0,0,0,0,0,-1,0,.1,1,0,.1,-1,0,.2,1,0,.2],3))
  const data=[[0,32768,32767,0],[0,0,0,65535],[0,0,0,0]].flatMap(row=>[...row,...row])
  g.setAttribute('_scalp',new T.Uint16BufferAttribute(data,4))
  const cards=new T.Mesh(g)
  const under=new T.Mesh(new T.BufferGeometry())
  under.geometry.setAttribute('position',new T.Float32BufferAttribute([0,0,0],3))
  under.geometry.setAttribute('_scalp',new T.Uint16BufferAttribute([0,65535,0,0],4))
  under.name='Undercoat'
  cards.add(under)
  const update=skinFollower(face,cards),p=g.attributes.position
  const original=p.array.slice()
  face.morphTargetInfluences[0]=1
  assert.equal(update(),true)
  assert.equal(update(),false)
  assert.ok(Math.abs(p.getZ(0)-.001)<1e-7)
  assert.ok(Math.abs(p.getZ(2)-.101)<1e-7)
  assert.equal(p.getZ(2),p.getZ(3))
  assert.ok(Math.abs(under.geometry.attributes.position.getZ(0)-.002)<1e-7)
  assert.equal(p.getZ(5),original[17])
  face.morphTargetInfluences[0]=0
  update()
  assert.deepEqual(p.array,original)
  g.attributes._scalp.setX(0,30)
  assert.throws(()=>skinFollower(face,cards),/Invalid scalp/)
})

test('Hair motion holds on pause and settles without wind',()=>{
  const state=initial()
  motion(state,1/60,0,0,1,true)
  const result=motion(state,1/60,.22,0,1,true)
  assert.ok(result[0]<.56)
  for(let i=0;i<5;i++)assert.deepEqual(motion(state,0,.22,0,1,true),result)
  assert.equal(motion(state,0,.22,0,1,false)[0],.56)
  for(let i=0;i<230;i++)motion(state,1/60,.22,0,0,true)
  assert.ok(Math.abs(state.lag)<1e-8)
})

test('Gust bases match the Blender phase and reverse for negative wind',()=>{
  const state=initial()
  for(let i=0;i<120;i++){
    const [a,b,c]=motion(state,1/60,0,0,-.8,false)
    const phase=.25-.92*.81
    assert.ok(Math.abs(a+b*Math.cos(phase)+c*Math.sin(phase)
      +.8*(.56+.44*Math.sin(state.time*Math.PI+phase)))<1e-10)
  }
  for(const dt of [-1,Infinity,NaN,1e9]){
    const result=motion(state,dt,4,-3,.75,true)
    assert.ok(result.every(Number.isFinite)&&Math.abs(result[0])<1.1)
  }
})

test('Instanced fibres keep guide IDs and share the card wind buffers',()=>{
  const g=new T.BufferGeometry()
  const positions=[],uv=[]
  for(let j=0;j<2;j++)for(let y=0;y<2;y++)for(const x of [-1,1]){
    positions.push(j*4+x,y,0)
    uv.push(x,y)
  }
  g.setAttribute('position',new T.Float32BufferAttribute(positions,3))
  g.setAttribute('uv',new T.Float32BufferAttribute(uv,2))
  g.morphAttributes.position=[new T.Float32BufferAttribute(positions,3)]
  g.morphTargetsRelative=true
  g.setIndex([0,1,3,0,3,2,4,5,7,4,7,6])
  const h=fibreGeometry(g,10)
  assert.equal(h.instanceCount,10)
  assert.equal(h.index,g.index)
  assert.equal(h.morphAttributes,g.morphAttributes)
  assert.equal(h.attributes.position,g.attributes.position)
  for(let i=0;i<8;i++){
    assert.equal(h.attributes.bundle.getW(i),i<4?1:2)
    assert.equal(h.attributes.bundle.getX(i),1)
  }
  const dots=attachments(g)
  assert.deepEqual([...dots.geometry.attributes.position.array],[0,0,0,4,0,0])
  assert.equal(h.attributes._groom.itemSize,3)
})

test('A matching high resolution head cannot authorize unrelated lower levels',async()=>{
  const a={obj:new T.Group(),level:2,info:{resources:{'lod0.glb':'a','lod2.glb':'c'}},
    appearance:async()=>{},dispose:()=>{}}
  attachHair(a,{head:'a',heads:['a','b','wrong']})
  await assert.rejects(a.appearance('combined',true),/different level/)
  a.dispose()
})

test('A mismatched head cannot fetch an accessory and the original face remains usable',async()=>{
  const events=[]
  const a={obj:new T.Group(),info:{resources:{'lod0.glb':'a'}},appearance:async(...args)=>events.push(args),dispose:()=>events.push('released')}
  const original=a.appearance
  attachHair(a,null)
  assert.equal(a.appearance,original)
  attachHair(a,{head:'b'})
  await assert.rejects(a.appearance('combined',true),/different head/)
  assert.equal(a.hair.visible,false)
  await a.appearance('original',false,'combined')
  assert.deepEqual(events[1],['original',false,'combined'])
  a.dispose()
  assert.equal(events.at(-1),'released')
})
