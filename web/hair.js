import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {readAsset,AssetMismatch} from './assets.js'
import {decodeRoots,rootPositions,strands} from './strands.js'

// Use the transported fibre direction for the two longitudinal highlights.
// Keep Three's incident light colours, attenuation, shadows and tone mapping.
const response=T.ShaderChunk.lights_physical_pars_fragment.replace(
  'reflectedLight.directSpecular += irradiance * BRDF_GGX_Multiscatter( directLight.direction, geometryViewDir, geometryNormal, material );',
  `vec3 strand = normalize(hairFlow);
   vec3 halfWay = normalize(geometryViewDir + directLight.direction);
   float variation = clamp(sqrt(material.diffuseContribution.r)*5.,.04,1.);
   float longitudinal = dot(strand,halfWay)+.107*(variation-.43);
   float rough = clamp(material.roughness,.35,.86);
   float primary = exp(-pow(abs(longitudinal + .072)/rough,2.)*12.);
   float secondary = exp(-pow(abs(longitudinal - .12)/rough,2.)*5.);
   vec3 glint = vec3(.017)*primary + sqrt(material.diffuseContribution)*.038*secondary;
   glint *= mix(.43,1.53,variation);
   glint *= mix(.27,1.,smoothstep(.08,.72,hairVisibility));
   reflectedLight.directSpecular += directLight.color*(.12+.88*dotNL)*glint;`)

function material(mesh,length){
  // The root texture sits just above the skin. It receives the locks'
  // shadow and contributes diffuse colour beneath their highlights.
  const bed=mesh.getObjectByName('Undercoat')
  if(bed){
    const base=bed.material
    bed.receiveShadow=true
    bed.material=new T.MeshLambertMaterial({map:base.map,color:base.color,side:base.side,
      transparent:true,vertexColors:true,depthWrite:base.depthWrite,opacity:base.opacity})
    base.dispose()
  }
  const mat=mesh.material
  mat.userData.baseOpacity=mat.opacity
  mat.map.anisotropy=8
  mat.alphaToCoverage=false
  mat.alphaTest=.13
  mat.transparent=true
  mat.forceSinglePass=true
  mat.depthWrite=true
  mesh.renderOrder=1
  mat.customProgramCacheKey=()=>'thrum-cortex'
  const cut=shader=>{
    shader.uniforms.hairLength=length
    shader.fragmentShader='uniform float hairLength;\n'+shader.fragmentShader
      .replace('#include <alphatest_fragment>',`
        diffuseColor.a*=1.-smoothstep(hairLength-.028,hairLength,vMapUv.y);
        #ifdef ALPHA_TO_COVERAGE
          diffuseColor.a = smoothstep(.08,.98,diffuseColor.a);
          if(diffuseColor.a<.02)discard;
        #else
          #include <alphatest_fragment>
        #endif`)
  }
  mat.onBeforeCompile=shader=>{
    cut(shader)
    shader.vertexShader='attribute vec3 _flow; varying vec3 hairFlow; varying float hairVisibility;\n'+shader.vertexShader
      .replace('#include <begin_vertex>',`#include <begin_vertex>
        hairVisibility=color.r;
        hairFlow=normalMatrix*_flow;`)
    shader.fragmentShader='varying vec3 hairFlow; varying float hairVisibility;\n'+shader.fragmentShader
      .replace('#include <lights_physical_pars_fragment>',response)
      .replace('#include <normal_fragment_begin>',T.ShaderChunk.normal_fragment_begin.replace('normal *= faceDirection;', ''))
  }
  const depth=mesh.customDepthMaterial=new T.MeshDepthMaterial({
    depthPacking:T.RGBADepthPacking,map:mat.map,alphaTest:.32,side:T.DoubleSide
  })
  depth.onBeforeCompile=cut
  mesh.castShadow=mesh.receiveShadow=true
}

// The highest level also draws individual, view-facing filaments. Reuse
// the GLB buffers and morph deltas. Only an across vector and stable ID are
// added per vertex, independent of how many fibres the GPU interpolates.
export function fibreGeometry(source,count){
  const geom=new T.InstancedBufferGeometry()
  geom.setIndex(source.index)
  for(const [name,attr] of Object.entries(source.attributes))geom.setAttribute(name,attr)
  geom.morphAttributes=source.morphAttributes
  geom.morphTargetsRelative=source.morphTargetsRelative
  geom.instanceCount=count
  const p=source.attributes.position,uv=source.attributes.uv
  const detail=new Float32Array(p.count*4)
  const half=new T.Vector3(),a=new T.Vector3()
  let lock=0
  for(let i=0;i<p.count;i+=2){
    if(uv.getY(i)===0)lock++
    half.fromBufferAttribute(p,i+1).sub(a.fromBufferAttribute(p,i)).multiplyScalar(.5)
    for(const j of [i,i+1]){
      half.toArray(detail,j*4)
      detail[j*4+3]=lock
    }
  }
  geom.setAttribute('bundle',new T.BufferAttribute(detail,4))
  const control=geom.attributes._groom
  if(control?.itemSize!==3){
    const data=new Float32Array(p.count*3).fill(1)
    if(control)for(let i=0;i<p.count;i++){
      data[i*3]=control.getX(i)
      data[i*3+1]=control.getY(i)
    }
    geom.setAttribute('_groom',new T.BufferAttribute(data,3))
  }
  return geom
}

export function copies(profile){
  return profile.style==='swept'?12:10
}

// All scalp triangles are rigidly skinned to Head, the accessory's parent.
// Evaluate the face's local shape deltas once, then interpolate them onto
// the nearby cards. The shared positions drive shadows and filaments too.
export function skinFollower(face,root,all=false){
  if(!root.geometry.attributes._scalp)return null
  const g=face.geometry,shape=g.morphAttributes.position,tri=g.index.array
  if(!shape?.length||!g.morphTargetsRelative)throw new AssetMismatch('Missing facial shape deltas')
  const size=g.attributes.position.count,delta=new Float32Array(size*3)
  const changes=new Uint8Array(size),used=new Uint8Array(size)
  const layers=[]
  for(const a of shape)for(let i=0;i<size;i++){
    if(a.getX(i)||a.getY(i)||a.getZ(i))changes[i]=1
  }
  for(const layer of [root,root.getObjectByName('Undercoat')]){
    if(!layer)continue
    const {_scalp:pin,position:p}=layer.geometry.attributes
    if(pin?.itemSize!==4||pin.count!==p.count||pin.normalized||p.isInterleavedBufferAttribute)
      throw new AssetMismatch('Missing scalp correspondence')
    const ids=[],indices=[],weights=[]
    const stride=layer===root?2:1
    for(let i=0;i<p.count;i+=stride){
      const start=pin.getX(i)*3,a=tri[start],b=tri[start+1],c=tri[start+2]
      const x=pin.getY(i),y=pin.getZ(i),z=pin.getW(i),sum=x+y+z
      if(c===undefined||sum>65536)throw new AssetMismatch('Invalid scalp triangle or weights')
      if(!sum||!(changes[a]||changes[b]||changes[c]))continue
      const scale=1/(sum>=65534?sum:65535)
      used[a]=used[b]=used[c]=1
      ids.push(i*3)
      indices.push(a*3,b*3,c*3)
      weights.push(x*scale,y*scale,z*scale)
    }
    layers.push({p,base:p.array.slice(),stride,ids:Uint32Array.from(ids),
      indices:Uint32Array.from(indices),weights:Float32Array.from(weights)})
    p.setUsage(T.DynamicDrawUsage)
  }
  const fields=shape.map(a=>{
    const id=[],d=[]
    for(let i=0;i<size;i++){
      if(!all&&!used[i])continue
      const x=a.getX(i),y=a.getY(i),z=a.getZ(i)
      if(!x&&!y&&!z)continue
      id.push(i*3)
      d.push(x,y,z)
    }
    return {id:Uint32Array.from(id),d:Float32Array.from(d)}
  })
  const last=new Float64Array(shape.length)
  const conform=()=>{
    const w=face.morphTargetInfluences
    if(!w.some((x,i)=>x!==last[i]))return false
    last.set(w)
    delta.fill(0)
    for(let i=0;i<fields.length;i++){
      if(!w[i])continue
      const {id,d}=fields[i]
      for(let j=0;j<id.length;j++){
        const k=id[j]
        delta[k]+=w[i]*d[j*3]
        delta[k+1]+=w[i]*d[j*3+1]
        delta[k+2]+=w[i]*d[j*3+2]
      }
    }
    for(const {p,base,stride,ids,indices,weights} of layers){
      const pos=p.array
      for(let i=0;i<ids.length;i++){
        const v=ids[i],k=3*i,a=indices[k],b=indices[k+1],c=indices[k+2]
        for(let j=0;j<3;j++){
          const d=weights[k]*delta[a+j]+weights[k+1]*delta[b+j]+weights[k+2]*delta[c+j]
          pos[v+j]=base[v+j]+d
          if(stride===2)pos[v+j+3]=base[v+j+3]+d
        }
      }
      p.needsUpdate=true
    }
    return true
  }
  conform.delta=delta
  return conform
}

function pins(source,target){
  const {position:p,normal,uv}=source.attributes
  const a=new T.Vector3(),b=new T.Vector3()
  let j=0
  for(let i=0;i<p.count;i+=2){
    if(uv.getY(i)!==0)continue
    a.fromBufferAttribute(p,i).add(b.fromBufferAttribute(p,i+1)).multiplyScalar(.5)
    if(normal)a.addScaledVector(b.fromBufferAttribute(normal,i),.00046)
    target.setXYZ(j++,a.x,a.y,a.z)
  }
  target.needsUpdate=true
}

export function attachments(source,anchors=null,kind='cards'){
  const {uv}=source.attributes
  let count=0
  if(anchors&&kind!=='cards')count=anchors[kind]
  else for(let i=0;i<uv.count;i+=2)if(uv.getY(i)===0)count++
  const geom=new T.BufferGeometry()
  geom.setAttribute('position',new T.Float32BufferAttribute(count*3,3))
  if(kind==='cards')pins(source,geom.attributes.position)
  const dense=kind==='strands'
  const dots=new T.Points(geom,new T.PointsMaterial({color:kind==='guides'?0xffc475:kind==='cards'?0x9ecfff:0x84fbe7,size:dense?.00042:.00155,
    transparent:true,opacity:.94,depthWrite:false,toneMapped:false}))
  dots.material.onBeforeCompile=shader=>{
    shader.vertexShader=shader.vertexShader.replace('#include <logdepthbuf_vertex>',`
      gl_PointSize=clamp(gl_PointSize*projectionMatrix[1][1],${dense?'1.':'2.'},10.);
      gl_Position.z-=.00003*gl_Position.w;
      #include <logdepthbuf_vertex>`)
    shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`
      if(length(gl_PointCoord-.5)>.49)discard;
      #include <opaque_fragment>`)
  }
  dots.name=kind==='cards'?'Card roots':kind==='guides'?'Guide roots':'Strand roots'
  dots.frustumCulled=false
  dots.renderOrder=3
  return dots
}

function filaments(cards,length,profile){
  const count=copies(profile)
  const geometry=fibreGeometry(cards.geometry,count)
  const mat=new T.MeshStandardMaterial({roughness:.43,vertexColors:true,side:T.DoubleSide,transparent:true,depthWrite:true})
  mat.forceSinglePass=true
  const pigment=new T.Color(profile.color||'#30231c')
  mat.customProgramCacheKey=()=>'thrum-strands'
  mat.onBeforeCompile=shader=>{
    shader.uniforms.hairLength=length
    shader.uniforms.hairColor={value:pigment}
    shader.uniforms.greyRatio={value:profile.silver||0}
    shader.vertexShader=`
      attribute vec4 bundle;
      attribute vec3 _groom;
      attribute vec3 _flow;
      uniform vec3 hairColor;
      uniform float greyRatio;
      varying vec3 hairFlow; varying float hairVisibility;
      varying vec3 arc;
      float randomHair(uint key) {
        key=(key^(key>>16u))*0x7feb352du;
        key=(key^(key>>15u))*0x846ca68bu;
        key=key^(key>>16u);
        return float(key>>8u)*(1./16777216.);
      }
    `+shader.vertexShader
      .replace('#include <begin_vertex>',`
        uint seed=(uint(bundle.w)*13u+uint(gl_InstanceID))*8u;
        float hue=randomHair(seed+3u);
        float lane=randomHair(seed)*2.-1.;
        float phase=randomHair(seed+1u)*6.283;
        float elevation=randomHair(seed+2u);
        float edge=2.*float(gl_VertexID%2)-1.;
        float fine=step(.625,uv.x);
        float taper=1.-.78*smoothstep(.72,1.,uv.y);
        float amplitude=mix(1.,.51,fine);
        float spread=mix(.78,1.33-.58*uv.y,_groom.x);
        vec3 axis=normalize(_flow);
        vec3 radial=cross(bundle.xyz,axis);
        radial/=max(1e-8,length(radial));
        vec3 transformed=position-bundle.xyz*edge;
        float frizz=sin(uv.y*13.+phase)*.0011+sin(uv.y*23.+6.*phase)*.00044;
        float lift=(elevation*elevation*.0037+frizz)*amplitude;
        transformed+=bundle.xyz*(_groom.z*(lane*spread+sin(phase+uv.y*8.)*mix(.08,.26,_groom.x)))
                    +radial*lift*smoothstep(.0,.13,uv.y)*_groom.x;
        hairVisibility=color.r;
        hairFlow=normalMatrix*(axis+radial*.07*cos(uv.y*16.+phase));
        vec3 dye=mix(hairColor,vec3(.46,.43,.39),1.-step(greyRatio,hue));
        vColor.rgb*=dye*(.51+1.41*randomHair(seed+4u))*(.39+.65*smoothstep(0.,.35,uv.y));
        arc=vec3(uv.y,1.-.14*pow(elevation,3.),_groom.y);
      `)
      .replace('#include <project_vertex>',`
        vec4 mvPosition=modelViewMatrix*vec4(transformed,1.);
        vec2 lateral=normalize(vec2(-hairFlow.y,hairFlow.x)+vec2(1e-6));
        mvPosition.xy+=edge*lateral*.000083*taper*amplitude*(.74+.54*hue)*mix(.68,1.,_groom.y);
        gl_Position=projectionMatrix*mvPosition;
      `)
    shader.fragmentShader='varying vec3 hairFlow; varying float hairVisibility; varying vec3 arc; uniform float hairLength;\n'+shader.fragmentShader
      .replace('#include <lights_physical_pars_fragment>',response)
      .replace('#include <normal_fragment_begin>',T.ShaderChunk.normal_fragment_begin.replace('normal *= faceDirection;', ''))
      .replace('#include <alphatest_fragment>',`
        if(arc.x>hairLength*arc.y)discard;
        diffuseColor.a=.71*arc.z*smoothstep(0.,.093,arc.x)*(1.-smoothstep(.77,1.,arc.x/(hairLength*arc.y)));
        if(diffuseColor.a<.02)discard;
      `)
  }
  const lines=new T.Mesh(geometry,mat)
  lines.name='Interpolated fibres'
  lines.renderOrder=2
  lines.morphTargetInfluences=cards.morphTargetInfluences
  lines.receiveShadow=true
  lines.frustumCulled=false
  cards.add(lines)
  return lines
}

export function motion(state,dt,yaw,roll,wind,follow){
  // Damped, bounded angular lag in head space. A paused or scrubbed shot
  // holds still, and a discontinuous pose change cannot extrapolate a large step.
  dt=Number.isFinite(dt)?T.MathUtils.clamp(dt,0,.1):0
  const turn=yaw-.68*roll
  const speed=dt>0&&state.previous!=null?T.MathUtils.clamp((turn-state.previous)/dt,-1.7,1.7):0
  state.previous=turn
  state.time+=dt
  const steps=Math.ceil(dt*120)
  for(let i=0;i<steps;i++){
    const step=dt/steps
    state.velocity+=(-77*state.lag-11*state.velocity-42*speed)*step
    state.lag+=state.velocity*step
  }
  const inertia=follow?T.MathUtils.clamp(state.lag,-.62,.62):0
  return [.56*wind+inertia,.44*wind*Math.sin(Math.PI*state.time),.44*wind*Math.cos(Math.PI*state.time)]
}

// Measure the whole neutral groom, including its loose ends. The encoded
// box is in Head space. Transform once into the rest space of the Face so
// camera framing is stable through poses and across levels of detail.
export function groomBounds(face,bone,profile){
  if(!profile.strands)return null
  const {origin,step}=profile.strands
  const lo=new T.Vector3(...origin)
  const hi=new T.Vector3(...step).multiplyScalar(65535).add(lo)
  const inv=face.skeleton.boneInverses[face.skeleton.bones.indexOf(bone)]
  const box=new T.Box3(lo,hi).applyMatrix4(inv.clone().multiply(face.bindMatrix).invert())
  return box.union(new T.Box3().setFromBufferAttribute(face.geometry.attributes.position))
}

export function attachHair(active,profile){
  if(active.hair||!profile)return
  const primary=profile
  const bone=active.obj.getObjectByName('Head')
  const length={value:1}
  let pending,mesh,lines,dots,followSkin,inspecting=false,disposed=false,version=0,loadId=0,detail=true
  let anchors=null,kind='strands',traces=false,bounds=null
  const state={time:0,velocity:0,lag:0}
  const original=active.appearance
  const dispose=active.dispose
  const release=root=>root.traverse(m=>{
    if(!m.isMesh&&!m.isPoints)return
    m.geometry.dispose()
    m.material.map?.dispose()
    m.material.dispose()
    m.customDepthMaterial?.dispose()
  })
  function unload(){
    ++loadId
    ++version
    if(mesh){mesh.removeFromParent();release(mesh)}
    mesh=lines=dots=followSkin=pending=anchors=bounds=null
  }
  function refreshDots(){
    const target=dots.geometry.attributes.position
    if(!anchors||kind==='cards')pins(mesh.geometry,target)
    else rootPositions(anchors,kind,followSkin.delta,target)
  }
  function display(){
    if(!mesh)return
    if(inspecting&&!dots){
      dots=attachments(mesh.geometry,anchors,anchors?kind:'cards')
      mesh.add(dots)
    }
    if(inspecting)refreshDots()
    if(dots)dots.visible=inspecting
    mesh.castShadow=!inspecting
    // A subpixel fibre can update depth before its neighbours colour the
    // sample. Accumulate the interior of the same locks behind the detail
    // pass. Keeping their depth read-only preserves the individual strands.
    mesh.material.visible=!inspecting
    const layered=detail&&!!lines?.userData.deform
    mesh.material.depthWrite=false
    mesh.material.opacity=mesh.material.userData.baseOpacity*(layered?.82:1.)
    if(lines)lines.visible=detail&&!inspecting
    if(lines?.userData.traceCount)lines.material.uniforms.traced.value=traces
  }
  active.dispose=()=>{
    disposed=true
    unload()
    dispose()
  }
  async function load(){
    const request=++loadId
    if(profile.head&&profile.head!==active.info.resources?.['lod0.glb'])
      throw new AssetMismatch('The groom belongs to a different head')
    if(profile.heads&&profile.heads[active.level]!==active.info.resources?.['lod'+active.level+'.glb'])
      throw new AssetMismatch('The groom belongs to a different level of the head')
    const path='/characters/'+active.id+(profile===primary?'/hair/':'/hair-styles/'+profile.style+'/')
    const [bytes,pins,cloud]=await Promise.all([
      readAsset(path,'lod'+active.level+'.glb',profile.resources),
      !active.level&&profile.anchors?readAsset(path,'roots.bin',profile.resources):null,
      !active.level&&profile.strands?readAsset(path,'strands.bin',profile.resources):null])
    if(disposed||request!==loadId)return
    const asset=await new GLTFLoader().parseAsync(bytes,path)
    const result=asset.scene.getObjectByName('Hair')
    if(!result?.geometry?.attributes._flow||result.morphTargetInfluences?.length!==3||
       (profile.attachment==='triangle'&&!result.geometry.attributes._scalp))
      throw new AssetMismatch('Missing hair flow or motion data')
    if(disposed||request!==loadId){release(result);return}
    const face=active.obj.getObjectByName('Face')
    try{
      bounds=groomBounds(face,bone,profile)
      followSkin=skinFollower(face,result,!!pins)
      if(pins)anchors=decodeRoots(face,bone,profile,pins)
      if(cloud)lines=strands(face,result,anchors,cloud,profile,length)
    }
    catch(e){release(result);throw e}
    material(result,length)
    if(!active.level&&detail&&!lines)lines=filaments(result,length,profile)
    result.visible=false
    bone.add(result)
    mesh=result
    display()
  }
  // Existing face studies call appearance(..., false). Always hide legacy
  // jacket cards when a separate groom has been selected for this subject.
  active.appearance=async(source,enabled=false,compare)=>{
    const token=++version
    if(mesh)mesh.visible=false
    await original(source,false,compare)
    if(!enabled||token!==version||disposed)return
    const job=pending??=load()
    try{await job}
    catch(error){
      if(pending===job)pending=null
      if(token===version&&!disposed)throw error
      return
    }
    if(token===version&&!disposed&&mesh)mesh.visible=true
  }
  active.hair={
    // The walkthrough can show the primary groom and pause the wind without
    // changing the artist's selected style, layer visibility or gust phase.
    savePreview(){
      const style=profile.style,fibres=detail,roots=inspecting,cut=length.value,markers=kind
      const overlay=traces
      const drive={...state},weights=mesh?.morphTargetInfluences.slice()
      return ()=>{
        if(disposed)return
        this.style=style
        this.fibres=fibres
        this.rootKind=markers
        this.roots=roots
        this.traces=overlay
        length.value=cut
        Object.assign(state,drive)
        if(mesh&&weights)weights.forEach((v,i)=>mesh.morphTargetInfluences[i]=v)
      }
    },
    get profile(){return profile},
    get bounds(){return bounds},
    get primary(){return primary.style},
    set style(key){
      const variant=Object.hasOwn(primary.variants||{},key)&&primary.variants[key]
      const next=variant&&/^(swept|knot|curls|crop)$/.test(key)&&variant.style===key?variant:primary
      if(next===profile)return
      unload()
      profile=next
      Object.assign(state,{time:0,velocity:0,lag:0,previous:null})
    },
    get visible(){return !!mesh?.visible},
    get traceCount(){return lines?.userData.traceCount||0},
    get traces(){return traces&&!!this.traceCount&&detail&&!inspecting},
    set traces(toggle){traces=!!toggle;display()},
    get rootCount(){return dots?.geometry.attributes.position.count||0},
    get rootKind(){return anchors?kind:'cards'},
    set rootKind(key){
      if(kind===key||!['cards','strands','guides'].includes(key))return
      kind=key
      if(dots){dots.removeFromParent();release(dots);dots=null}
      display()
    },
    get roots(){return inspecting},
    set roots(enabled){inspecting=enabled;display()},
    get triangles(){
      if(inspecting)return mesh?.getObjectByName('Undercoat')?.geometry.index.count/3||0
      const base=profile.levels[active.level]
      return base+(lines?.visible?lines.geometry.index.count/3*lines.geometry.instanceCount:0)
    },
    set fibres(enabled){
      detail=enabled
      if(detail&&mesh&&!active.level&&!lines)lines=filaments(mesh,length,profile)
      display()
    },
    conform(){
      if(mesh?.visible&&followSkin?.()){
        lines?.userData.deform?.(followSkin.delta)
        if(inspecting)refreshDots()
      }
    },
    update(dt,wind,cut,follow){
      if(!mesh?.visible)return
      length.value=cut
      const {y,z}=bone.rotation
      const weights=motion(state,dt,y,z,wind,follow)
      weights.forEach((v,i)=>{mesh.morphTargetInfluences[i]=v*cut*cut})
    }
  }
}
