import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {beardLayer} from '../web/beard.js'

function sample(){
  const head=new T.Bone()
  const g=new T.BufferGeometry()
  const attr=v=>new T.Float32BufferAttribute(v,3)
  g.setAttribute('position',attr([0,0,0,.01,0,0,0,.01,0]))
  g.setIndex([0,1,2])
  g.morphAttributes.position=[attr([0,0,0,0,0,0,0,0,.005])]
  g.morphTargetsRelative=true
  const face=new T.SkinnedMesh(g)
  face.bind(new T.Skeleton([head]))
  const info={ipd:.0625,pupilSpanMm:62.5,resources:{'lod0.glb':'a','beard.bin':'b'},
    beard:{count:1,format:1,mesh:'a',file:'beard.bin',sha256:'b'}}
  const data=new Float32Array([0,.25,.5,1,0,3,.1,.4,.1,45,38,33])
  return {face,head,info,data}
}
test('beard tracks the barycentric root and tilts with the moving triangle',()=>{
  const {face,head,info,data}=sample()
  const layer=beardLayer(face,head,info,data.buffer)
  const {position,normal,spread}=layer.mesh.geometry.attributes
  assert.equal(layer.mesh.material.transparent,true)
  assert.equal(layer.mesh.material.depthWrite,false)
  for(const w of [0,.5,1,.25,0]){
    face.morphTargetInfluences[0]=w
    layer.update()
    const mid=new T.Vector3().fromBufferAttribute(position,0)
      .lerp(new T.Vector3().fromBufferAttribute(position,1),.5)
    assert.ok(mid.distanceTo(new T.Vector3(.0025,.005,.0025*w))<1e-8)
    assert.ok(Math.abs(normal.getY(0)+w*.5/Math.hypot(1,w*.5))<1e-6)
    for(let i=0;i<8;i+=2){
      const centre=j=>new T.Vector3().fromBufferAttribute(position,j)
        .sub(new T.Vector3().fromBufferAttribute(spread,j))
      assert.ok(centre(i).distanceTo(centre(i+1))<1e-8)
      assert.equal(spread.getW(i),1)
      assert.equal(spread.getW(i+1),-1)
    }
  }
  layer.dispose()
  assert.equal(head.children.length,0)
})
test('a symmetric stretch does not spin a hair around its anchor',()=>{
  const {face,head,info,data}=sample()
  info.beard.format=2
  face.geometry.morphAttributes.position[0].setXYZ(1,.002,.003,0).setXYZ(2,.003,-.002,0)
  const layer=beardLayer(face,head,info,data.buffer)
  const {position}=layer.mesh.geometry.attributes
  const relative=()=>new T.Vector3().fromBufferAttribute(position,6)
    .sub(new T.Vector3().fromBufferAttribute(position,0))
  const initial=relative()
  for(const w of [1,.5,.75,0]){
    face.morphTargetInfluences[0]=w
    layer.update()
    assert.ok(relative().distanceTo(initial)<1e-8)
  }
  layer.dispose()
})
test('beard rejects stale meshes, truncated records and invalid roots',()=>{
  const {face,head,info,data}=sample()
  const make=()=>beardLayer(face,head,info,data.buffer)
  assert.throws(()=>beardLayer(face,head,info,data.buffer.slice(4)))
  for(const [index,bad] of [[0,2],[1,1],[4,2],[6,NaN],[8,-.1]]){
    const value=data[index]
    data[index]=bad
    assert.throws(make)
    data[index]=value
  }
  info.resources['lod0.glb']='different'
  assert.throws(make)
})

test('free ends follow the root frame and preserve the measured tip through curl',()=>{
  const {face,head,info,data}=sample()
  info.beard.format=3
  const rows=new Float32Array([...data,2,1,6,.83])
  assert.throws(()=>beardLayer(face,head,info,data.buffer))
  for(const [k,value] of [[12,29],[13,NaN],[14,-.2],[15,1.9]]){
    const bad=rows.slice()
    bad[k]=value
    assert.throws(()=>beardLayer(face,head,info,bad.buffer))
  }
  const layer=beardLayer(face,head,info,rows.buffer)
  const {position,fibre}=layer.mesh.geometry.attributes
  const center=v=>new T.Vector3().fromBufferAttribute(position,v)
    .lerp(new T.Vector3().fromBufferAttribute(position,v+1),.5)
  const axis=center(6).sub(center(0))
  assert.ok(axis.distanceTo(new T.Vector3(.005,.0013,.00708))<1e-8)
  for(const w of [0,.5,1,.25,0]){
    face.morphTargetInfluences[0]=w
    layer.update()
    const root=center(0)
    assert.ok(root.distanceTo(new T.Vector3(.0025,.005,.0025*w))<1e-8)
    assert.ok(Math.abs(center(6).distanceTo(root)-axis.length())<1e-8)
    for(let i=0;i<8;i++){
      assert.ok(Math.abs(new T.Vector3().fromBufferAttribute(fibre,i).length()-1)<.01)
      assert.ok(fibre.getW(i)>0)
    }
  }
  layer.dispose()
})
