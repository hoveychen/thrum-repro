// Stream the actual Three.js beard buffers in bind space for numerical review.
// Textures are immaterial to this pass. Keep every vertex, target, joint,
// weight and bind transform from the published binary.
import {readFile} from 'node:fs/promises'
import {resolve} from 'node:path'
import {once} from 'node:events'
import {createHash} from 'node:crypto'
import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {beardLayer} from '../web/beard.js'
import {bindFace,poseRig,resolveMouth} from '../web/performance.js'

function geometryOnly(glb){
  if(glb.toString('ascii',0,4)!=='glTF')throw Error('Missing glTF header')
  const n=glb.readUInt32LE(12)
  const doc=JSON.parse(glb.toString('utf8',20,20+n))
  if(doc.buffers.some(b=>b.uri!==undefined))throw Error('Expected embedded buffers')
  delete doc.textures
  delete doc.images
  delete doc.samplers
  doc.materials=doc.materials.map(({name})=>({name}))
  const json=Buffer.from(JSON.stringify(doc))
  if(json.length>n)throw Error('Invalid glTF manifest')
  glb.fill(32,20,20+n)
  json.copy(glb,20)
  return glb.buffer.slice(glb.byteOffset,glb.byteOffset+glb.byteLength)
}

const dir=resolve(process.argv[2])
const info=JSON.parse(await readFile(resolve(dir,'asset.json')))
const input=[]
for await(const chunk of process.stdin)input.push(chunk)
const frames=JSON.parse(Buffer.concat(input))
async function load(file,hash){
  const bytes=await readFile(resolve(dir,file))
  if(createHash('sha256').update(bytes).digest('hex')!==hash)throw Error('Stale '+file)
  return bytes
}
const glb=await load('lod0.glb',info.beard.mesh)
const bytes=await load('beard.bin',info.beard.sha256)
const data=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength)
const {scene}=await new GLTFLoader().parseAsync(geometryOnly(glb),'')
const face=scene.getObjectByName('Face'),head=scene.getObjectByName('Head')
const rig=bindFace(scene)
const layer=beardLayer(face,head,info,data)
const mm=info.pupilSpanMm/info.ipd
const record=new Float32Array(data)
const tri=face.geometry.index.array
const {index,attributes}=layer.mesh.geometry
const pos=attributes.position
const strip=[0,1,2,2,1,3,2,3,4,4,3,5,4,5,6,6,5,7]
const count=info.beard.count
const stride=info.beard.format===3?16:12
if(index.count!==18*count||pos.count!==8*count)throw Error('Unexpected ribbon topology')
const used=new Map()
for(let i=0;i<count;i++){
  for(let j=0;j<18;j++)if(index.getX(18*i+j)!==8*i+strip[j])throw Error('Ribbon connectivity changed')
  for(let j=0;j<3;j++){
    const v=tri[3*record[stride*i]+j]
    if(!used.has(v))used.set(v,new T.Vector3())
  }
}
const attr=new Float32Array(pos.count*3)
const origin=new T.Vector3(...info.eye)
const point=new T.Vector3(),root=new T.Vector3(),end=new T.Vector3()
const transform=new T.Matrix4(),back=new T.Matrix4()
async function write(bytes){
  if(!process.stdout.write(bytes))await once(process.stdout,'drain')
}
for(const {controls,motion} of frames){
  const weights=resolveMouth(controls)
  rig.apply(weights)
  layer.update()
  poseRig(scene,weights,motion,1,info.ocular?.gaze,info.ocular?.pitchByPose)
  scene.updateMatrixWorld(true)
  for(const [v,p] of used)face.getVertexPosition(v,p).applyMatrix4(face.matrixWorld)
  let slip=0
  for(let i=0;i<count;i++){
    const at=i*stride,a=record[at+1],b=record[at+2],j=3*record[at]
    root.copy(used.get(tri[j])).multiplyScalar(1-a-b)
      .addScaledVector(used.get(tri[j+1]),a).addScaledVector(used.get(tri[j+2]),b)
    point.fromBufferAttribute(pos,i*8).lerp(end.fromBufferAttribute(pos,i*8+1),.5)
      .applyMatrix4(layer.mesh.matrixWorld)
    slip=Math.max(slip,root.distanceTo(point)*mm)
  }
  // Remove only common rigid head motion. Root drift above is evaluated
  // independently against Three's full CPU skinning in world coordinates.
  back.copy(face.bindMatrixInverse).multiply(head.matrixWorld)
    .multiply(face.skeleton.boneInverses[face.skeleton.bones.indexOf(head)])
    .multiply(face.bindMatrix)
  transform.copy(face.matrixWorld).multiply(back).invert().multiply(layer.mesh.matrixWorld)
  for(let i=0;i<pos.count;i++){
    point.fromBufferAttribute(pos,i).applyMatrix4(transform).sub(origin).multiplyScalar(mm)
      .toArray(attr,3*i)
  }
  if(!Number.isFinite(slip))throw Error('Nonfinite root')
  await write(JSON.stringify({weights,slip,count})+'\n')
  // A small groom fits under stdout's high-water mark. write() can
  // return true while the previous frame is still queued in the pipe.
  // Own these bytes before reusing attr for the next pose.
  await write(Buffer.copyBytesFrom(attr))
}
layer.dispose()
