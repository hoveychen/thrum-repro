// Individual strand centres exported from the same curves that feed Blender.
// The camera-facing strip represents the diameter of one hair.
import * as T from 'three'
import {AssetMismatch} from './assets.js'

const width=2048
function texture(buffer,unsigned=true){
  const h=Math.ceil(buffer.length/(4*width))
  const data=new buffer.constructor(h*width*4)
  data.set(buffer)
  const map=new T.DataTexture(data,width,h,unsigned?T.RGBAIntegerFormat:T.RGBAFormat,
    unsigned?T.UnsignedShortType:T.FloatType)
  map.needsUpdate=true
  return map
}

export function decodeRoots(face,bone,profile,bytes){
  const {guides,strands}=profile.anchors
  const g=face.geometry,index=g.index.array
  if(!Number.isInteger(guides)||!Number.isInteger(strands)||guides<1||strands<1||
    bytes.byteLength!==8*(guides+strands))throw new AssetMismatch('Incorrect root count')
  const pins=new Uint16Array(bytes)
  const rest=face.skeleton.boneInverses[face.skeleton.bones.indexOf(bone)].clone().multiply(face.bindMatrix)
  const vertices=new Float32Array(g.attributes.position.count*3)
  const q=new T.Vector3()
  for(let i=0;i<g.attributes.position.count;i++)
    q.fromBufferAttribute(g.attributes.position,i).applyMatrix4(rest).toArray(vertices,i*3)
  const base=new Float32Array((guides+strands)*3)
  function apply(out,values,offset=0){
    for(let i=0,j=offset*4;i<out.length;i+=3,j+=4){
      const k=pins[j]*3
      const x=pins[j+1],y=pins[j+2],z=pins[j+3],sum=x+y+z
      if(k+2>=index.length||sum<65534||sum>65536)throw new AssetMismatch('Invalid strand attachment')
      const a=3*index[k],b=3*index[k+1],c=3*index[k+2]
      for(let d=0;d<3;d++)out[i+d]=(values[a+d]*x+values[b+d]*y+values[c+d]*z)/sum
    }
  }
  apply(base,vertices)
  return {pins,base,apply,guides,strands}
}

export function rootPositions(anchors,kind,delta,target){
  const skip=kind==='guides'?0:anchors.guides
  const rest=anchors.base.subarray(skip*3,skip*3+target.array.length)
  anchors.apply(target.array,delta,skip)
  for(let i=0;i<rest.length;i++)target.array[i]+=rest[i]
  target.needsUpdate=true
}

function decode(bytes,anchors,meta,tri){
  const {points,format,links}=meta,n=anchors.strands
  const header=n*(format===2?20:16)
  if((format!==1&&format!==2)||!Number.isInteger(points)||points<2||points>128||
     !Number.isInteger(links)||links<0||links>points*n||
     bytes.byteLength!==header+8*(points*n+links))throw new AssetMismatch('Invalid fibre data')
  const traits=new Float32Array(bytes,0,n*4)
  // v2 carries the same signed pigment sample as the Blender curves.
  // Legacy files use zero to request the original procedural distribution.
  const tone=format===2?new Float32Array(bytes,n*16,n).slice():new Float32Array(n)
  if(format===2&&tone.some(v=>!Number.isFinite(v)||!v||Math.abs(v)>1))
    throw new AssetMismatch('Invalid strand pigment')
  const controls=new Uint16Array(bytes,header,n*points*4)
  const thin=new Uint16Array(bytes,header+n*points*8,links*4)
  const packed=new Uint16Array(n*points*4)
  let j=0
  for(let i=0;i<controls.length;i+=4){
    if(controls[i+3]<32768)continue
    if(3*thin[j]+2>=tri.length||j>=thin.length)throw new AssetMismatch('Invalid fibre triangle')
    packed[i]=thin[j++]
    packed[i+1]=thin[j++]
    packed[i+2]=thin[j++]
    packed[i+3]=thin[j++]
  }
  if(j!==thin.length)throw new AssetMismatch('Unexpected fibre links')
  return {tone,traits:traits.slice(),controls:texture(controls),skin:texture(packed)}
}

export function strands(face,cards,anchors,bytes,profile,length){
  const meta=profile.strands
  const tri=face.geometry.index.array
  const {controls,skin,traits,tone}=decode(bytes,anchors,meta,tri)
  const pose=texture(new Float32Array(tri.length*4),false)
  const geom=new T.InstancedBufferGeometry()
  const point=meta.points
  const indices=[]
  for(let i=0;i<point-1;i++){
    const j=i*2
    indices.push(j,j+1,j+3,j,j+3,j+2)
  }
  geom.setIndex(indices)
  geom.setAttribute('position',new T.BufferAttribute(new Float32Array(point*6),3))
  geom.setAttribute('anchor',new T.InstancedBufferAttribute(anchors.base.slice(anchors.guides*3),3))
  geom.setAttribute('tone',new T.InstancedBufferAttribute(tone,1))
  geom.setAttribute('traits',new T.InstancedBufferAttribute(traits,4))
  geom.instanceCount=anchors.strands
  const vec=a=>new T.Vector3().fromArray(a)
  const uniforms={...T.UniformsUtils.clone(T.UniformsLib.lights),
    fibreData:{value:controls},skinData:{value:skin},poseData:{value:pose},
    lower:{value:vec(meta.origin)},stepSize:{value:vec(meta.step)},wind:{value:vec(meta.wind)},
    drive:{value:new T.Vector3()},pixels:{value:1},cut:length,traced:{value:false},
    fibreRoughness:{value:profile.roughness??.32},
    hairColor:{value:new T.Color(profile.color)},silver:{value:profile.silver||0}}
  const mat=new T.ShaderMaterial({lights:true,transparent:true,side:T.DoubleSide,
    uniforms,defines:{NODES:point},vertexShader,fragmentShader})
  mat.forceSinglePass=true
  const mesh=new T.Mesh(geom,mat)
  mesh.name='Render Strands'
  let count=0
  for(let i=3;i<traits.length;i+=4)if(traits[i]>1.5)count++
  mesh.userData.traceCount=count
  mesh.frustumCulled=false
  mesh.renderOrder=2
  const viewport=new T.Vector2()
  mesh.onBeforeRender=renderer=>{
    uniforms.pixels.value=.5*renderer.getDrawingBufferSize(viewport).y
    uniforms.drive.value.fromArray(cards.morphTargetInfluences)
  }
  mesh.userData.deform=delta=>{
    const dst=pose.image.data
    for(let i=0;i<tri.length;i++){
      const j=tri[i]*3
      dst[4*i]=delta[j]
      dst[4*i+1]=delta[j+1]
      dst[4*i+2]=delta[j+2]
    }
    pose.needsUpdate=true
  }
  mat.addEventListener('dispose',()=>{controls.dispose();skin.dispose();pose.dispose()})
  cards.add(mesh)
  return mesh
}

const vertexShader=`
  uniform highp usampler2D fibreData;
  uniform highp usampler2D skinData;
  uniform highp sampler2D poseData;
  uniform vec3 lower,stepSize,wind,drive;
  uniform float pixels;
  uniform bool traced;
  attribute vec4 traits;
  attribute float tone;
  attribute vec3 anchor;
  varying vec3 fibreAxis;
  varying vec3 radial;
  varying vec3 viewDir;
  varying vec4 attributes;
  varying vec2 stroke;
  varying float loose;
  ivec2 at(int k){return ivec2(k & 2047, k >> 11);}
  vec3 skinAt(int i){
    uvec4 pin=texelFetch(skinData,at(i),0);
    int base=int(pin.x)*3;
    vec3 w=vec3(pin.yzw);
    float sum=w.x+w.y+w.z;
    w/=sum>=65534.?sum:65535.;
    return texelFetch(poseData,at(base),0).xyz*w.x+
           texelFetch(poseData,at(base+1),0).xyz*w.y+
           texelFetch(poseData,at(base+2),0).xyz*w.z;
  }
  vec3 center(int idx,int j,out float ao){
    uvec4 record=texelFetch(fibreData,at(idx+j),0);
    vec3 p=j==0?anchor:lower+vec3(record.xyz)*stepSize;
    if(record.w>=32768u)p+=skinAt(idx+j);
    ao=float((record.w>>10u)&31u)/31.;
    float phase=traits.x*.21-float(j)*(.92/float(NODES-1));
    float load=dot(drive,vec3(1.,cos(phase),sin(phase)));
    return p+wind*(load*float(record.w&1023u)/768.);
  }
  float noise1(uint q){
    q=(q^(q>>16u))*0x7feb352du;
    q=(q^(q>>15u))*0x846ca68bu;
    return float((q^(q>>16u))>>8u)*(1./16777216.);
  }
  void main(){
    int j=gl_VertexID/2;
    int idx=gl_InstanceID*NODES;
    float t=float(j)/float(NODES-1),ao,unused;
    vec3 p=center(idx,j,ao);
    vec3 nextPoint=center(idx,min(j+1,NODES-1),unused);
    vec3 backPoint=center(idx,max(j-1,0),unused);
    vec3 d=nextPoint-backPoint;
    vec4 mv=modelViewMatrix*vec4(p,1.);
    fibreAxis=normalize(normalMatrix*d);
    viewDir=normalize(-mv.xyz);
    float rand=tone==0.?noise1(uint(gl_InstanceID)):abs(tone);
    float taper=traits.w>1.5?.89:.72;
    float radius=mix(traits.z,traits.y,smoothstep(.0,.08,t))*(1.-.14*t-.81*smoothstep(taper,1.,t));
    float nativeRadius=pixels*projectionMatrix[1][1]*radius/max(-mv.z,.0001);
    // Cover a subpixel strand continuously and conserve area with opacity.
    float halfWidth=max(nativeRadius+.5,1.14);
    loose=step(1.5,traits.w);
    if(traced&&loose>.5)halfWidth=max(halfWidth,1.5);
    float side=float(gl_VertexID&1)*2.-1.;
    vec2 axis=fibreAxis.xy-viewDir.xy*fibreAxis.z/max(viewDir.z,.0001);
    vec2 normal=vec2(-axis.y,axis.x)/max(.00001,length(axis));
    gl_Position=projectionMatrix*mv;
    gl_Position.xy+=normal*side*halfWidth*gl_Position.w/pixels*
      vec2(projectionMatrix[0][0]/projectionMatrix[1][1],1.);
    vec3 outward=normalize(p-(lower+stepSize*32767.5));
    vec3 bend=(p-backPoint)/max(1e-6,length(p-backPoint))-(nextPoint-p)/max(1e-6,length(nextPoint-p));
    bend*=smoothstep(.0,.11,t)*(1.-smoothstep(.92,1.,t));
    radial=normalize(normalMatrix*(outward+bend*(.44/max(.166,length(bend)))));
    // Followers share a guide and a correlated base pigment.
    float family=.5+.5*sin(traits.x);
    attributes=vec4(ao,mix(rand,family,.246),t,clamp(nativeRadius/halfWidth,.01,1.));
    stroke=vec2(side,tone==0.?noise1(uint(gl_InstanceID)+200071u):(tone<0.?1.:-1.));
  }
`


const fragmentShader=`
  #include <common>
  #include <lights_pars_begin>
  uniform vec3 hairColor;
  uniform float silver,cut,fibreRoughness;
  uniform bool traced;
  varying float loose;
  varying vec3 fibreAxis;
  varying vec3 radial;
  varying vec3 viewDir;
  varying vec4 attributes;
  varying vec2 stroke;
  void main(){
    if(attributes.z>cut)discard;
    // At a dense crossing the depth buffer keeps the frontmost fibre.
    // Include the local opacity of the fibres just underneath it. Preserve
    // analytic subpixel coverage for isolated strands and wispy ends.
    float coverage=smoothstep(.0,.09,1.-attributes.x);
    float taper=loose*smoothstep(.56,.96,attributes.z);
    coverage*=1.-.88*taper;
    float alpha=min(1.,attributes.w*mix(2.94-1.82*taper,12.,coverage))*(1.-smoothstep(.19,1.03,abs(stroke.x)));
    if(traced&&loose>.5)alpha=1.-smoothstep(.34,1.,abs(stroke.x));
    if(alpha<.265*coverage)discard;
    alpha=max(alpha,.67*coverage);
    alpha*=1.-smoothstep(cut-.026,cut,attributes.z);
    if(alpha<.025)discard;
    vec3 axis=normalize(fibreAxis);
    vec3 eye=normalize(viewDir);
    vec3 outward=normalize(radial);
    float hue=attributes.y;
    float ao=attributes.x;
    float root=mix(.39,1.,smoothstep(.0,.22,attributes.z))*(1.+.09*smoothstep(.43,1.,attributes.z));
    vec3 pigment=mix(hairColor,vec3(.54,.51,.47),step(1.-silver,stroke.y));
    vec3 color=pigment*(.234+2.22*hue*hue)*root*mix(.45,.94,smoothstep(.03,.095,hairColor.r));
    // Width follows the authored roughness. Compensate the peak as
    // the lobe broadens, and scatter more transmitted light at free ends.
    float spread=clamp(fibreRoughness,.18,.60)/.32;
    float density=1.-smoothstep(.50,1.,ao);
    // A broad white reflection can wash out dark, nearly neutral locks.
    // Preserve more of the warm scattered light in saturated dark fibres.
    // Use the unlit pigment so turning the head cannot change hair type.
    float highest=max(.001,max(hairColor.r,max(hairColor.g,hairColor.b)));
    float lowChroma=smoothstep(.35,.8,min(hairColor.r,min(hairColor.g,hairColor.b))/highest);
    float dark=lowChroma*(1.-smoothstep(.021,.068,highest));
    float soft=(1.-smoothstep(.009,.034,highest))*(1.-lowChroma);
    float warm=smoothstep(.04,.12,highest)*(1.-lowChroma);
    vec3 result=color*.237;
    #if NUM_DIR_LIGHTS > 0
    for(int i=0;i<NUM_DIR_LIGHTS;i++){
      vec3 l=directionalLights[i].direction;
      vec3 h=normalize(eye+l);
      float transmission=sqrt(max(.0,1.-dot(l,axis)*dot(l,axis)));
      float dotNL=.137+.735*max(.0,dot(l,outward));
      float a=dot(axis,h)+.09*(hue-.5);
      float primary=exp(-pow(abs(a+.066)/spread,2.)*146.);
      float secondary=exp(-pow(abs(a-.109)/spread,2.)*58.);
      // Separate the neutral surface glint from light that has travelled
      // through pigment twice. Preserve highlights on the illuminated
      // side without a veil of grey on the shadowed side of a lock.
      vec3 spec=(vec3(.037,.036,.0345)*primary+sqrt(pigment)*vec3(.127,.119,.086)*secondary)*(.19+1.48*hue)*(1.-.43*dark+.17*soft);
      float rim=max(0.,-dot(l,eye))*(1.-density);
      vec3 scatter=color*pow(transmission,4.35)*(.44*dotNL+.126*rim+.097*warm*smoothstep(.081,.48,attributes.z)*pow(1.-clamp(dot(l,outward),0.,1.),2.));
      result+=directionalLights[i].color*(scatter+dotNL*spec*ao*inversesqrt(spread)*mix(1.,.51+.49*root,warm));
    }
    #endif
    float bounce=.41+.59*max(0.,-outward.y+.1);
    vec3 fill=vec3(1.,.91,.73)*(.212+1.84*hue*hue)*hairColor*bounce*root;
    gl_FragColor=vec4(((result*1.21+fill*.214)*(1.-.096*dark+.185*soft+.073*warm))*pow(ao,1.72-.11*warm)*1.053,alpha);
    if(traced&&loose>.5)gl_FragColor.rgb=vec3(.055,.90,.72);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`
