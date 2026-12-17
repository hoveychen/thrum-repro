import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {beardLayer} from '../web/beard.js'
const $=id=>document.getElementById(id)
async function show(){
  const {info,data}=window.study
  const buffer=key=>Uint8Array.from(atob(data[key]),x=>x.charCodeAt(0)).buffer
  const {scene:actor}=await new GLTFLoader().parseAsync(buffer('lod0.glb'),'')
  const face=actor.getObjectByName('Face')
  const layer=beardLayer(face,actor.getObjectByName('Head'),info,buffer('beard.bin'))
  if(location.hash==='#verify'){
    // Measure against Three's complete skinned position in world space.
    // This uses a separate path from the beard's local triangle solver.
    const records=new Float32Array(buffer('beard.bin'))
    const stride=info.beard.format===3?16:12
    const index=face.geometry.index.array
    const pos=layer.mesh.geometry.attributes.position
    const point=new T.Vector3(),root=new T.Vector3(),delta=new T.Vector3()
    let maxMm=0,checked=0
    const head=layer.mesh.parent
    const w=face.morphTargetInfluences
    for(let i=-1;i<w.length;i++){
      w.fill(0)
      if(i>=0)w[i]=1
      head.rotation.set(.16*Math.sin(i),.64*Math.cos(i),.04)
      layer.update()
      actor.updateMatrixWorld(true)
      const points=new Map()
      for(let j=0;j<info.beard.count;j++){
        const k=stride*j,a=records[k+1],b=records[k+2]
        root.set(0,0,0)
        for(let l=0;l<3;l++){
          const v=index[3*records[k]+l]
          if(!points.has(v))points.set(v,face.localToWorld(face.getVertexPosition(v,new T.Vector3())))
          root.addScaledVector(points.get(v),[1-a-b,a,b][l])
        }
        point.fromBufferAttribute(pos,j*8).lerp(delta.fromBufferAttribute(pos,j*8+1),.5)
        maxMm=Math.max(maxMm,layer.mesh.localToWorld(point).distanceTo(root)*info.pupilSpanMm/info.ipd)
        checked++
      }
    }
    window.attachmentTest={maxMm,checked,poses:w.length+1,roots:info.beard.count}
    head.rotation.set(0,0,0)
    w.fill(0)
  }
  const skin=face.material,clay=new T.MeshStandardMaterial({color:0xb8a796,roughness:.92})
  const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,.005,3)
  scene.background=new T.Color(0x262c2e)
  const key=new T.DirectionalLight(0xfffaf5,2.1)
  key.position.set(-2,3,4)
  scene.add(actor,key,new T.HemisphereLight(0xfffaff,0xded7cf,1.66))
  const canvas=document.querySelector('canvas'),renderer=new T.WebGLRenderer({canvas,antialias:true})
  const focus=new T.Vector3(0,info.center[1]-.008,info.center[2]-.028)
  function render(){
    const theta=+$('turn').value*Math.PI/180
    for(const [k,i] of Object.entries(face.morphTargetDictionary)){
      face.morphTargetInfluences[i]=k==='jawOpen'?+$('jaw').value/100:
        /^mouthSmile(Left|Right)$/.test(k)?+$('smile').value/100:0
    }
    layer.mesh.visible=$('fibres').ariaPressed==='true'
    face.material=$('clay').ariaPressed==='true'?clay:skin
    layer.update()
    camera.position.set(Math.sin(theta),-.016,Math.cos(theta)).add(focus)
    camera.lookAt(focus)
    renderer.render(scene,camera)
  }
  function size(){
    const w=canvas.clientWidth,h=canvas.clientHeight,span=Math.max(.045,.078*h/w)
    renderer.setPixelRatio(Math.min(2,devicePixelRatio))
    renderer.setSize(w,h,false)
    Object.assign(camera,{top:span,bottom:-span,left:-span*w/h,right:span*w/h})
    camera.updateProjectionMatrix()
    render()
  }
  for(const id of ['turn','smile','jaw'])$(id).oninput=render
  for(const id of ['fibres','clay'])$(id).onclick=()=>{$(id).ariaPressed=String($(id).ariaPressed!=='true');render()}
  $('reset').onclick=()=>{
    for(const id of ['turn','smile','jaw'])$(id).value=0
    $('fibres').ariaPressed='true'
    $('clay').ariaPressed='false'
    render()
  }
  canvas.onpointerdown=e=>canvas.setPointerCapture(e.pointerId)
  canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId)){
    $('turn').value=+$('turn').value-e.movementX*.32
    render()
  }}
  window.onresize=size
  size()
  $('status').textContent=info.beard.count.toLocaleString('en')+' strands attached to the face · Neutral camera study'
}
show().catch(e=>{$('status').textContent=e.message;throw e})
