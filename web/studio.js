import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {finish} from './materials.js'
import {beardLayer} from './beard.js'
import {readAsset,readMap,checkLayouts,AssetMismatch} from './assets.js'
import {duration,frame,peak,bindFace,poseRig,creaseWeights,strainWeights,upperWeights,pressureWeights,resolveMouth} from './performance.js'

export const views=['Beauty','Albedo','Normals','Tangent','Creases','Wire','Depth','Clay']
export const lights={
  Study:[2.24,1.137,.617,.529,1.752,1.072],
  Studio:[4.339,.792,.423,.424,.870,1.072],
  Raking:[3.9,.18,1.3,.28,.40,1.20],
  Soft:[1.65,1.05,.82,.95,1.42,1.10]
}
const rad=Math.PI/180
const zero=new T.Vector3()

async function loadSubject(id,level=0){
  const path='/characters/'+id+'/'
  const tex=new T.TextureLoader()
  const info=await fetch(path+'asset.json',{cache:'no-cache'}).then(r=>r.json())
  // A new portrait can be inspected before its distance meshes are ready.
  if(level&&!info.levels[level])level=0
  const map=file=>readMap(tex,path,file,info.resources)
  const [gltf,wrinkle,lidMap,lipAtlas,orbital,strain]=await Promise.all([
    readAsset(path,'lod'+level+'.glb',info.resources).then(bytes=>new GLTFLoader().parseAsync(bytes,path)),
    map('wrinkles.png'),map('blink.png'),
    info.lipAtlas?Promise.all([info.lipAtlas.albedo,info.lipAtlas.normal].map(map)):[],
    level===0&&info.orbitalAtlas?map(info.orbitalAtlas.file):null,
    info.strainAtlas?map(info.strainAtlas.file):null
  ])
  checkLayouts(info,lipAtlas,strain,orbital)
  const obj=gltf.scene
  wrinkle.flipY=lidMap.flipY=false
  lidMap.colorSpace=T.SRGBColorSpace
  // GLTFLoader resolves materials asynchronously. With equal depth at a
  // contact seam, the last opaque draw wins. Fix this order so switching
  // actors cannot flip pixels between gum and enamel. Skin covers both.
  const inside=['Mouth','Tongue','Gingiva','Teeth']
  obj.traverse(o=>{
    if(!o.isMesh)return
    const order=inside.indexOf(o.material.name)
    if(order>=0)o.renderOrder=order-inside.length
    o.castShadow=!['Iris','Teeth','Gingiva','Tongue','Mouth','Lashes'].includes(o.material.name)
    o.receiveShadow=!['Teeth','Tongue','Gingiva','Mouth'].includes(o.material.name)
  })
  for(const [side,s] of [['Left',1],['Right',-1]]){
    const arm=obj.getObjectByName(side+'Arm'),forearm=obj.getObjectByName(side+'ForeArm')
    if(arm)arm.rotation.z=-s*.51
    if(forearm)forearm.rotation.x=.47
  }
  const face=obj.getObjectByName('Face'),groom=obj.getObjectByName('Groom')
  const scalp=face.material.map,samples=new Map()
  lipAtlas.forEach((t,i)=>{
    t.flipY=false
    t.colorSpace=i===0?T.SRGBColorSpace:T.NoColorSpace
    t.anisotropy=4
  })
  if(orbital){
    orbital.flipY=false
    orbital.colorSpace=T.NoColorSpace
    orbital.anisotropy=4
  }
  if(strain){
    strain.flipY=false
    strain.colorSpace=T.NoColorSpace
    strain.userData.turn=info.strainAtlas.turn
    strain.anisotropy=4
  }
  const surface=finish(obj,wrinkle,lidMap,lipAtlas,info.oralLight,info.orbital,info.ocular,orbital,strain)
  const beard=level===0&&info.beard?beardLayer(face,obj.getObjectByName('Head'),info,
    await readAsset(path,info.beard.file,info.resources)):null
  let version=0
  function study(key){
    if(!key)return Promise.resolve(scalp)
    if(!samples.has(key)){
      const suffix=key==='combined'&&level>0&&info.sizes?.[level]?'-lod'+level:''
      const area=key.startsWith('coverage-')?'process/':'surfaces/'
      const file=area+key+suffix+'.jpg'
      const image=(key==='combined'?map(file):tex.loadAsync(path+file)).then(img=>{
        const size=key==='combined'&&info.sizes?.[level]
        if(size&&(img.image.width!==size||img.image.height!==size))
          throw new AssetMismatch('Wrong skin resolution in '+file)
        img.flipY=false
        img.colorSpace=T.SRGBColorSpace
        img.anisotropy=8
        return img
      }).catch(e=>{if(samples.get(key)===image)samples.delete(key);throw e})
      samples.set(key,image)
    }
    return samples.get(key)
  }
  async function appearance(source='combined',hair=false,compare='combined'){
    const request=++version
    const choices=info.surfaces||[]
    const preview=['coverage-front','coverage-angle','coverage-side','coverage-rear'].includes(source)
    const key=preview||choices.includes(source)?source:choices[0]
    const right=choices.includes(compare)?compare:choices[0]
    const [map,alt]=await Promise.all([study(hair&&key==='combined'?null:key),study(right)])
    if(request!==version)return
    face.material.map=map
    if(beard)beard.combined=key==='combined'
    surface.comparison.value=alt
    surface.labialEnabled.value.set(+(key==='combined'&&lipAtlas.length>0),+(right==='combined'&&lipAtlas.length>0))
    if(groom)groom.visible=hair||!key
    // Keep only the current study pair. A discarded in-flight image is
    // released on completion, and cannot overwrite a newer pair.
    for(const [k,p] of samples)if(k!==key&&k!==right){
      samples.delete(k)
      p.then(img=>img.dispose(),()=>{})
    }
  }
  await appearance()
  function dispose(){
    beard?.dispose()
    ++version
    const textures=new Set([wrinkle,lidMap,scalp,...lipAtlas])
    if(orbital)textures.add(orbital)
    if(strain)textures.add(strain)
    for(const [mesh,mat] of surface.cache){
      for(const prop of Object.values(mat))if(prop?.isTexture)textures.add(prop)
      mat.dispose()
      mesh.geometry.dispose()
      mesh.skeleton?.dispose()
    }
    for(const t of textures)t.dispose()
    for(const p of samples.values())p.then(t=>t.dispose(),()=>{})
    samples.clear()
  }
  return {id,level,info,obj,gltf,face:bindFace(obj),surface,appearance,dispose,beard,
    eyes:new T.Vector3(...info.eye),expressive:info.subject.performance!=='quiet'}
}

export class Studio {
  constructor(canvas,test=false,lens=null){
    this.canvas=canvas
    this.test=test
    this.active=null
    this.resources=new Map()
    const gl=this.gl=new T.WebGLRenderer({canvas,antialias:true,alpha:true,preserveDrawingBuffer:test,powerPreference:'high-performance'})
    gl.toneMapping=T.AgXToneMapping
    gl.shadowMap.enabled=true
    gl.shadowMap.type=T.PCFShadowMap
    this.stage=new T.Scene()
    // 24 mm vertical gate. Keep the 26° calibration for legacy test distances.
    this.autoLens=!lens&&!test
    const mm=lens?T.MathUtils.clamp(+lens||110,35,180):test?12/Math.tan(13*rad):110
    this.camera=new T.PerspectiveCamera(2*Math.atan(12/mm)/rad,1,.005,45)
    const controls=this.controls=new OrbitControls(this.camera,canvas)
    controls.minDistance=.088
    controls.maxDistance=32
    controls.zoomSpeed=.84
    controls.rotateSpeed=.55
    controls.addEventListener('start',()=>{this.flight=null;this.aligned=null;this.onPreset=false})
    this.rig=new T.Group()
    this.stage.add(this.rig)
    this.lamps=[[2.86,2.64,4.4,0xffefe3],[-3,1,2,0xe3eeff],[-3,2,-3,0xfff1de],[2,.4,-1.7,0xa7c8ff]].map(([x,y,z,color],i)=>{
      const l=new T.DirectionalLight(color)
      l.position.set(x,y,z)
      this.rig.add(l,l.target)
      if(!i){
        l.castShadow=true
        l.shadow.mapSize.set(1536,1536)
        Object.assign(l.shadow.camera,{left:-.29,right:.29,top:.27,bottom:-.31,near:3.85,far:7.8})
        l.shadow.camera.updateProjectionMatrix()
        l.shadow.bias=-.00017
        l.shadow.normalBias=.00067
        l.shadow.radius=3.1
        l.shadow.intensity=.79
      }
      return l
    })
    this.bounce=new T.HemisphereLight(0xfffaf7,0xf7f5fa)
    this.stage.add(this.bounce)
    this.light('Studio',0)
    this.resize()
  }
  light(style,angle){
    const capture=style==='Capture',study=style==='Study'
    const meter=capture&&this.active?.info.captureLight
    const side=meter?.side===-1?-1:1
    // The energy split follows measured key contrast. A weak or missing
    // reading falls back to the fixed, repeatable Studio calibration.
    const values=Object.values(meter?.rightMinusLeft||{}).filter(Number.isFinite).map(Math.abs).sort((a,b)=>a-b)
    const contrast=values.length>=2?values[Math.floor(values.length/2)]:0
    const contrastWeight=meter?T.MathUtils.smoothstep(contrast,13,57)*(meter.confidence||0):0
    const settings=capture?lights.Studio.map((v,i)=>T.MathUtils.lerp(v,[3.98,.22,.43,.45,1.235,1.072][i],contrastWeight)):lights[style]
    this.lamps.forEach((v,i)=>{v.intensity=settings[i]})
    // Keep the panel at a fixed distance for the full cast
    // so the field stays within the shadow camera's clipping planes.
    // Mirror the full softbox rig as a unit when the observed key is
    // on the other side. Studio remains identical across all subjects.
    const key=this.lamps[0],portrait=capture||style==='Studio'
    this.lamps[1].position.x=-3*side
    this.lamps[2].position.x=-3*side
    this.lamps[3].position.x=2*side
    if(study){
      // A shared fill-heavy rig for registered side photos. Keep this
      // separate from the frontal concept and the free-turntable rig.
      key.position.set(.533,.410,1).setLength(Math.hypot(2.86,2.64,4.4))
      key.color.setRGB(1.,.74,.66)
    }else if(portrait){
      key.position.set(side*(.857+.138*contrastWeight),.670-.16*contrastWeight,1).setLength(Math.hypot(2.86,2.64,4.4))
      key.color.setRGB(1.,.861+.002*contrastWeight,.758+.056*contrastWeight)
    }else{
      key.position.set(2.86,2.64,4.4)
      key.color.setHex(0xffefe3)
    }
    key.shadow.intensity=study?.647:portrait?.878-.247*contrastWeight:.79
    this.panelEnergy=study?.54:portrait?1.358:1.
    if(this.active)this.active.surface.reflection.value=this.panelEnergy
    this.bounce.intensity=settings[4]
    this.gl.toneMappingExposure=settings[5]
    this.rig.rotation.y=angle*rad
  }
  resize(dx=0,dy=0,w=innerWidth,h=innerHeight,other=0,portraitRoom=null){
    this.portraitRoom=portraitRoom
    this.gl.setPixelRatio(this.test?1:Math.min(devicePixelRatio,1.65,Math.sqrt(2350000/((w+other)*h))))
    this.gl.setSize(w+other,h)
    this.camera.setViewOffset(w,h,Math.round(dx),Math.round(dy),w,h)
    this.camera.updateProjectionMatrix()
  }
  async acquire(id,level){
    const key=id+':'+level
    if(!this.resources.has(key))this.resources.set(key,loadSubject(id,level))
    const entry=this.resources.get(key)
    try{
      const subject=await entry
      if(this.resources.get(key)===entry){
        this.resources.delete(key)
        this.resources.set(key,entry)
      }
      return subject
    }catch(error){
      if(this.resources.get(key)===entry)this.resources.delete(key)
      throw error
    }
  }
  trim(){
    // The active subject may be the least recently loaded when changing
    // comparison partners. Keep both visible rigs and evict older ones.
    for(const [key,entry] of this.resources){
      if(this.resources.size<=2)break
      if(key===this.current)continue
      this.resources.delete(key)
      entry.then(s=>{if(s!==this.active)s.dispose()},()=>{})
    }
  }
  async partner(id){
    if(id===this.active.id)throw Error('Choose a different comparison subject')
    const rig=await this.acquire(id,0)
    this.trim()
    await rig.appearance('combined',false)
    rig.surface.divider.value=-1
    return rig
  }
  async load(id,level=0){
    const key=id+':'+level
    const request=this.request=Symbol(key)
    let next
    try {next=await this.acquire(id,level)}
    catch(e){if(this.request===request)throw e;return}
    if(this.request!==request)return
    if(this.active)this.stage.remove(this.active.obj)
    this.active=next
    this.current=key
    if(this.autoLens){
      // The tight bust crop on a short lens moves the camera closer and
      // foreshortens the jaw. Keep a similar working distance to a
      // clothed portrait. Explicit focal lengths and fit cameras win.
      const mm=next.info.subject.faceOnly?160:110
      this.camera.fov=2*Math.atan(12/mm)/rad
      this.camera.updateProjectionMatrix()
    }
    next.surface.reflection.value=this.panelEnergy
    this.trim()
    this.rig.position.copy(next.eyes)
    this.stage.add(next.obj)
    this.home=next.eyes.clone().add(new T.Vector3(0,-.013,0))
    this.preset(this.shot||'Face',false)
    return next
  }
  preset(key,animate=true){
    this.shot=key
    const a=this.active
    if(!a)return
    const height=a.info.subject.height
    // The control drawer shares the canvas on wide screens. Fit against
    // the unobstructed width when a resized portrait becomes very narrow.
    const free=Math.max(1,this.canvas.clientWidth-2*(this.camera.view?.offsetX||0))
    const tall=this.canvas.clientHeight/free
    const narrow=T.MathUtils.smoothstep(tall,1.26,1.94)
    // A bust and a clothed upper body use different vertical margins.
    // On a narrow phone, centre the mass of a turned skull horizontally.
    const ratio=key==='Portrait' ? (a.info.subject.faceOnly ? .736 : .603) : .79
    const portrait=Math.max(1,ratio*tall)
    const fit=a.info.framing||{}
    const dFace=fit.faceDistance||.601,cy=fit.centerY??-.012
    const [mx,my,mz]=fit.mouth||[0,-.062,.018]
    const side=key==='LeftEar'?1:-1
    const ear=a.hair?.profile.ears?.[side>0?1:0]||[side*.073,-.02,-.082]
    const gathering=a.hair?.profile.gather
    const lens={
      Portrait:a.info.subject.faceOnly?[0,cy+.007,0,dFace*.916,0]:[0,-.023,0,.92,0],
      Face:[0,cy,0,dFace*(a.info.subject.faceOnly ? .845 : 1),-.075],
      Eyes:[0,-.001,.01,fit.eyeDistance||.245,0],
      Mouth:[mx,my,mz,fit.mouthDistance||.23,0],
      Brow:[0,.017,.007,.28,.17],
      Profile:[0,cy,fit.pivotZ??-.056,dFace,Math.PI/2],
      Rear:[0,cy,fit.pivotZ??-.056,dFace,Math.PI],
      Turn:[0,cy,fit.pivotZ??-.063,.963*dFace,this.controls.getAzimuthalAngle()],
      Hairline:[0,.05,.005,.331,-.36],
      LeftEar:[ear[0],ear[1]+.014,ear[2]+.01,.318,1.52],
      RightEar:[ear[0],ear[1]+.014,ear[2]+.01,.318,-1.52],
      Crown:[0,.081,ear[2]-.007,.51,Math.PI,.97],
      Temple:[Math.abs(ear[0]),ear[1]-.02,ear[2]+.021,.39,.04],
      Nape:[0,ear[1]-.037,ear[2]-.072,.51,2.1],
      Gather:gathering?[...gathering.center,T.MathUtils.clamp(gathering.radius*9.5,.31,.67),gathering.yaw]:
        [0,ear[1]-.037,ear[2]-.072,.51,Math.PI],
      Full:[0,height*.497-a.eyes.y,-a.eyes.z,2.49*height,.19],
    }[key]
    // Leave room for the lifted crown and back of a separate groom. The
    // matched facial studies and the original hairless framing stay fixed.
    if(a.hair?.visible){
      if(['Rear','Profile','Turn'].includes(key)){
        const bounds=a.hair.bounds
        if(bounds){
          const center=bounds.getCenter(new T.Vector3()).sub(a.eyes)
          const size=bounds.getSize(new T.Vector3())
          lens[1]=center.y
          lens[2]=center.z
          const span=Math.max(size.y,size.z,size.x)
          lens[3]=Math.max(lens[3],1.16*span/(2*Math.tan(13*rad)))
        }else{
          lens[1]+=.008
          lens[3]*=1.16
        }
      }
      if(key==='Portrait'&&a.info.subject.faceOnly){
        lens[1]+=.012
        lens[3]*=1.17
      }
    }
    const [x,y,z,d,t,elevation=0]=lens
    const headShift=key==='Portrait'||key==='Face'?-Math.tan(t)*(fit.pivotZ??-.056)*narrow:0
    const target=a.eyes.clone().add(new T.Vector3(x+headShift,y,z))
    const factor=Math.tan(13*rad)/Math.tan(this.camera.fov*rad*.5)
    const offset=new T.Vector3(Math.sin(t)*Math.cos(elevation),Math.sin(elevation),
      Math.cos(t)*Math.cos(elevation)).multiplyScalar(d*factor*portrait)
    // Retain a clear view of the chin and crown between the two trays.
    // In a perspective projection, every vertex bounds the permissible
    // target height at a given distance from the orbit pivot.
    if(key==='Portrait'&&a.info.subject.faceOnly&&this.portraitRoom){
      const {top,bottom}=this.portraitRoom
      const tan=2*Math.tan(this.camera.fov*rad*.5)
      const alpha=tan*(.5-top),beta=tan*(.5-bottom)
      const attr=a.obj.getObjectByName('Face').geometry.attributes.position
      const axis=offset.clone().normalize()
      let upper=-Infinity,lower=Infinity
      for(let i=0;i<attr.count;i++){
        const py=attr.getY(i)
        const depth=(attr.getX(i)-target.x)*axis.x+(attr.getZ(i)-target.z)*axis.z
        upper=Math.max(upper,py+alpha*depth)
        lower=Math.min(lower,py-beta*depth)
      }
      if(a.hair?.visible)upper=Math.max(upper,a.hair.bounds?.max.y??upper+.031)
      const distance=Math.max(offset.length(),(upper-lower)/(alpha+beta))
      offset.setLength(distance)
      target.y=.5*(upper+lower+distance*(beta-alpha))
    }
    this.fly(target,offset,animate)
    this.onPreset=true
  }
  skinView(study){
    const target=this.active.eyes.clone().add(new T.Vector3(...study.offset))
    const a=study.angle*rad
    const h=study.height*Math.max(1,.86/this.camera.aspect)
    const distance=h/(2*Math.tan(this.camera.fov*rad*.5))
    this.fly(target,new T.Vector3(Math.sin(a),0,Math.cos(a)).multiplyScalar(distance),false)
    this.onPreset=false
  }
  saveCamera(){
    return {target:this.controls.target.clone().sub(this.active.eyes),
      offset:this.camera.position.clone().sub(this.controls.target),
      shot:this.shot,onPreset:this.onPreset}
  }
  restoreCamera(saved){
    // A dialog can interrupt an active flight. Restore a named shot from
    // its destination, leaving the precise free-orbit framing untouched.
    this.shot=saved.shot
    this.fly(saved.target.clone().add(this.active.eyes),saved.offset,false)
    this.onPreset=saved.onPreset
  }
  // Match the parallel rays of the fitting and baking cameras. Keep a
  // perspective lens at the same focal plane for the first orbit gesture.
  registerView(target,angle,height,parallel=true){
    const lens=this.camera
    lens.fov=Math.atan(height/8)*360/Math.PI
    lens.updateProjectionMatrix()
    this.fly(target,new T.Vector3(Math.sin(angle),0,Math.cos(angle)).multiplyScalar(4),false)
    if(!parallel)return
    const x=height*lens.aspect*.5,y=height*.5
    const c=this.aligned=new T.OrthographicCamera(-x,x,y,-y,.05,9.)
    c.position.copy(lens.position)
    c.quaternion.copy(lens.quaternion)
    c.updateMatrixWorld()
  }
  fly(target,offset,animate){
    this.onPreset=false
    this.aligned=null
    const ctl=this.controls,cam=this.camera
    this.flight=null
    if(animate){
      const from=new T.Spherical().setFromVector3(cam.position.clone().sub(ctl.target))
      const to=new T.Spherical().setFromVector3(offset)
      to.theta=from.theta+Math.atan2(Math.sin(to.theta-from.theta),Math.cos(to.theta-from.theta))
      this.flight={start:performance.now(),from,focus:ctl.target.clone(),to,target}
    }else{
      ctl.target.copy(target)
      cam.position.copy(target).add(offset)
      ctl.update()
    }
  }
  turn(angle=0,distance=.61,dy=0){
    this.fly(this.home,new T.Vector3(distance*Math.sin(angle),dy,distance*Math.cos(angle)),false)
  }
  orbitAt(angle){
    const p=this.camera.position,t=this.controls.target
    const rho=Math.hypot(p.x-t.x,p.z-t.z)
    p.set(t.x+Math.sin(angle)*rho,p.y,t.z+Math.cos(angle)*rho)
    this.controls.update()
  }
  pose(y,d){this.fly(new T.Vector3(0,y,0),new T.Vector3(0,0,d),false)}
  debug(key){
    this.active.surface.view(views.indexOf(key))
    if(this.active.beard)this.active.beard.beauty=key==='Beauty'
  }
  apply(weights,motion,detail=1,move=1){
    const {face,surface,obj}=this.active
    weights=resolveMouth(weights)
    face.apply(weights)
    const beard=this.active.beard
    if(beard){
      beard.mesh.visible=beard.combined&&beard.beauty!==false
      beard.update()
    }
    const tracedAperture=surface.trace?.update(weights)
    surface.orbit.update(weights)
    surface.lids.value.set(weights.eyeBlinkLeft||0,weights.eyeBlinkRight||0)
    const smile=((weights.mouthSmileLeft||0)+(weights.mouthSmileRight||0))*.5
    const jaw=weights.jawOpen||0, purse=Math.max(weights.mouthFunnel||0,weights.mouthPucker||0)
    surface.labialWeights.value.set(weights.mouthSmileLeft||0,weights.mouthSmileRight||0,
      T.MathUtils.smoothstep(jaw,.22,.53),purse)
    surface.aperture.value=tracedAperture??(.19+.837*T.MathUtils.smoothstep(jaw+.398*smile,.015,.529))*(1-.73*purse)
    poseRig(obj,weights,motion,move,this.active.info.ocular?.gaze,this.active.info.ocular?.pitchByPose)
    const left=obj.getObjectByName('EyeLeft').rotation,right=obj.getObjectByName('EyeRight').rotation
    surface.eyePose.value.set(left.y,-left.x,right.y,-right.x)
    const narrow=side=>(weights['eyeSquint'+side]||0)+.46*(weights['cheekSquint'+side]||0)-.81*(weights['eyeWide'+side]||0)
    surface.narrow.value.set(narrow('Left'),narrow('Right'))
    const flex=side=>.74*(weights['mouthSmile'+side]||0)+.29*narrow(side)
    surface.ocularFlex.value.set(flex('Left'),flex('Right'))
    surface.closedSmile.value=weights.__closedSmile||0
    const voice=this.active.info.lipAtlas?.voiceRow?.states
    if(voice)for(let i=0;i<voice.length;i++)surface.speechLips.value[i]=weights['__'+voice[i]]||0
    surface.namedSmile.value.set(weights.__gentle||0,weights.__full||0,weights.__laugh||0,weights.__stretch||0)
    surface.strainWeights.value.fromArray(strainWeights(weights)).multiplyScalar(detail)
    surface.upperLeft.value.fromArray(upperWeights(weights,'Left')).multiplyScalar(detail)
    surface.upperRight.value.fromArray(upperWeights(weights,'Right')).multiplyScalar(detail)
    surface.holdLeft.value.fromArray(pressureWeights(weights,'Left')).multiplyScalar(detail)
    surface.holdRight.value.fromArray(pressureWeights(weights,'Right')).multiplyScalar(detail)
    surface.strainDetail.value=detail
    surface.expression.value.fromArray(creaseWeights(weights)).multiplyScalar(detail*1.38)
    surface.expression.value.w*=this.active.info.lipAtlas?.foldGain??1
    return weights
  }
  drive(key,at,detail=1,move=0,amount=1){
    const data=frame(key,duration[key]*(at??peak[key]??0),amount,this.active.expressive)
    return this.apply(data.weights,data.motion,detail,move)
  }
  renderPair(peer,scale,weights,mode,width,height,gap){
    // One WebGL context, camera and orbit control. Each side has its own
    // shadows. Match the eye-line and model scale, preserving facial width.
    const active=this.active,gl=this.gl
    const group=this.comparisonGroup??=new T.Group()
    group.position.copy(active.eyes).addScaledVector(peer.eyes,-scale)
    group.scale.setScalar(scale)
    this.stage.remove(active.obj)
    group.add(peer.obj)
    this.stage.add(group)
    this.active=peer
    try{
      peer.surface.reflection.value=this.panelEnergy
      this.debug(mode)
      this.apply(weights,null,1,0)
      gl.clear()
      gl.setScissorTest(true)
      gl.setScissor(0,0,width,height)
      gl.setViewport(0,0,width,height)
      this.render()
    }finally{
      this.active=active
      this.stage.remove(group)
      group.remove(peer.obj)
      this.stage.add(active.obj)
      gl.setScissorTest(false)
    }
    try{
      gl.setScissorTest(true)
      gl.setScissor(width+gap,0,width,height)
      gl.setViewport(width+gap,0,width,height)
      this.render()
    }finally{
      gl.setScissorTest(false)
      gl.setViewport(0,0,2*width+gap,height)
    }
  }
  render(){
    const f=this.flight
    if(f){
      const u=Math.min(1,(performance.now()-f.start)/440),t=u*u*(3-2*u)
      this.controls.target.lerpVectors(f.focus,f.target,t)
      const axis=k=>T.MathUtils.lerp(f.from[k],f.to[k],t)
      this.camera.position.setFromSphericalCoords(axis('radius'),axis('phi'),axis('theta')).add(this.controls.target)
      this.controls.update()
      if(u===1)this.flight=null
    }
    if(this.active?.surface.debug.value===6)
      this.active.surface.depthCenter.value=this.controls.getDistance()
    const view=this.aligned||this.camera
    const key=this.active?.surface.trace?.key
    if(key){
      view.updateMatrixWorld()
      this.lamps[0].getWorldPosition(key.value)
      key.value.transformDirection(view.matrixWorldInverse)
    }
    this.active?.hair?.conform()
    this.gl.render(this.stage,view)
  }
}
