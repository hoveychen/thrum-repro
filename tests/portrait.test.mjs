import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {Studio} from '../web/studio.js'

// An asymmetric brow, chin, ears and occiput. Use the actual Studio camera
// placement and the projection for a 24 mm vertical film gate.
function shot(width,height,focal,top,bottom,requested='Portrait'){
  const positions=new T.Float32BufferAttribute([
    0,1.746,-.06, 0,1.468,.03, .088,1.6,-.035,
    -.095,1.6,-.02, .012,1.718,-.162],3)
  const face={geometry:{attributes:{position:positions}}}
  const camera=new T.PerspectiveCamera(2*Math.atan(12/focal)*180/Math.PI,width/height,.005,45)
  const model={
    canvas:{clientHeight:height,clientWidth:width},camera,portraitRoom:{top,bottom},
    active:{
      eyes:new T.Vector3(0,1.6,0),info:{subject:{faceOnly:true,height:1.75}},
      obj:{getObjectByName:k=>{assert.equal(k,'Face');return face}},
    },
    controls:{getAzimuthalAngle:()=>0},
    fly(target,offset){
      camera.position.copy(target).add(offset)
      camera.lookAt(target)
      camera.updateMatrixWorld()
    }
  }
  Studio.prototype.preset.call(model,requested,false)
  const points=Array.from({length:positions.count},(_,i)=>
    new T.Vector3().fromBufferAttribute(positions,i).project(camera))
  return points.map(p=>(1-p.y)*.5)
}

test('Portrait keeps the crown and chin clear of the controls at different focal lengths',()=>{
  for(const [w,h] of [[1512,940],[1280,720],[390,844]]){
    const top=81/h,bottom=121/h
    for(const lens of [35,110,180]){
      const y=shot(w,h,lens,top,bottom)
      assert.ok(Math.min(...y)>=top-1e-6)
      assert.ok(Math.max(...y)<=1-bottom+1e-6)
    }
  }
})
test('Interface margins leave close cameras alone',()=>{
  for(const key of ['Face','Eyes','Mouth','Profile']){
    const frame=(pad)=>shot(1160,820,110,pad,pad*1.1,key)
    assert.deepEqual(frame(0),frame(.16))
  }
})
