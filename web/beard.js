import * as T from 'three'
import {AssetMismatch} from './assets.js'

// Most beard tips are thinner than a display pixel, even at portrait
// distance. Integrate a smooth pixel filter across the physical ribbon. The
// integral of its opacity is the projected width. Binary depth writes and
// stochastic discard would make single samples flash between frames.
function filament(extended){
  const material=new T.MeshStandardMaterial({vertexColors:true,roughness:.88,side:T.DoubleSide,
    transparent:true,depthWrite:false,forceSinglePass:true})
  const viewport={value:new T.Vector4()}
  material.onBeforeRender=renderer=>renderer.getCurrentViewport(viewport.value)
  material.customProgramCacheKey=()=>extended?'filament-curved':'filament'
  material.onBeforeCompile=shader=>{
    shader.uniforms.viewRect=viewport
    shader.vertexShader='attribute vec4 spread; varying vec2 band; uniform vec4 viewRect;\n'+shader.vertexShader
      .replace('#include <project_vertex>',`#include <project_vertex>
        vec4 centre=projectionMatrix*modelViewMatrix*vec4(position-spread.xyz,1.);
        vec2 radius=(gl_Position.xy/gl_Position.w-centre.xy/centre.w)*viewRect.zw*.5;
        float width=length(radius);
        band=vec2(spread.w*(width+1.),width);
        gl_Position.xy+=2.*radius/max(width,.0001)*gl_Position.w/viewRect.zw;`)
    shader.fragmentShader='varying vec2 band;\n'+shader.fragmentShader
      .replace('#include <normal_fragment_begin>',T.ShaderChunk.normal_fragment_begin.replace('normal *= faceDirection;', ''))
      .replace('vec3 outgoingLight = totalDiffuse + totalSpecular','vec3 outgoingLight = totalDiffuse + totalSpecular*.18')
      .replace('#include <opaque_fragment>',`
        diffuseColor.a*=smoothstep(-1.,1.,band.x+band.y)-smoothstep(-1.,1.,band.x-band.y);
        #include <opaque_fragment>`)
    if(extended){
      // Reconstruct the derivative in the carried local basis. Free ends
      // catch light like cylinders even when their roots face the floor.
      shader.vertexShader='attribute vec4 fibre; varying vec4 shaft;\n'+shader.vertexShader
        .replace('#include <beginnormal_vertex>',`#include <beginnormal_vertex>
          vec3 across=normalize(spread.xyz)*spread.w;
          vec3 axis=fibre.x*cross(across,normal)+fibre.y*across+fibre.z*normal;
          shaft=vec4(normalMatrix*axis,fibre.w);`)
      shader.fragmentShader='varying vec4 shaft;\n'+shader.fragmentShader
        .replace('#include <normal_fragment_maps>',`#include <normal_fragment_maps>
          vec3 along=shaft.xyz*inversesqrt(max(1.e-8,dot(shaft.xyz,shaft.xyz)));
          vec3 eye=isOrthographic?vec3(0.,0.,1.):normalize(vViewPosition);
          vec3 tube=eye-along*dot(along,eye);
          float facing=smoothstep(.04,.4,length(tube));
          normal=normalize(normal+2.25*shaft.w*facing*tube);`)
    }
  }
  return material
}

// The face has a single Head weight. Rebuild each shaft's local frame on
// its moving triangle, then let Head move all the local coordinates once.
export function beardLayer(face,head,info,bytes) {
  const {beard,resources}=info, index=face.geometry.index.array
  const n=beard.count, extended=beard.format===3, stride=extended?16:12
  const matrix=face.skeleton.boneInverses[face.skeleton.bones.indexOf(head)]
  if(!matrix||!Number.isInteger(n)||n<1||![1,2,3].includes(beard.format)||bytes.byteLength!==n*stride*4||
     beard.mesh!==resources['lod0.glb']||beard.sha256!==resources[beard.file])
    throw new AssetMismatch('Beard belongs to a different face')
  const rest=matrix.clone().multiply(face.bindMatrix)
  const data=new Float32Array(bytes)
  const mm=info.ipd/info.pupilSpanMm
  const vertices=new Map(), anchors=[], indices=[]
  const coeff=beard.format>=2?new Float64Array(2*n):null
  const x=new T.Vector3(),y=x.clone(),z=x.clone(),root=x.clone(),along=x.clone(),across=x.clone(),point=x.clone()
  const geometry=new T.BufferGeometry()
  const position=new T.BufferAttribute(new Float32Array(24*n),3)
  const normal=new T.BufferAttribute(new Float32Array(24*n),3)
  const spread=new T.BufferAttribute(new Float32Array(32*n),4)
  const color=new T.BufferAttribute(new Float32Array(24*n),3)
  const fibre=extended?new T.BufferAttribute(new Int8Array(32*n),4,true):null
  const tint=new T.Color()
  if(data.some(x=>!Number.isFinite(x))||!(mm>0))throw new AssetMismatch('Invalid beard')
  for(let i=0;i<n;i++) {
    const k=stride*i, tri=data[k]
    if(!Number.isInteger(tri)||tri<0||tri*3+2>=index.length||
       data[k+1]<-1e-5||data[k+2]<-1e-5||data[k+1]+data[k+2]>1.00001||
       Math.abs(Math.hypot(data[k+3],data[k+4])-1)>.001||
       data[k+5]<=0||data[k+5]>5||Math.abs(data[k+6])>.3||
       data[k+7]<0||data[k+7]>.6||data[k+8]<=0||data[k+8]>.15||
       Math.min(data[k+9],data[k+10],data[k+11])<0||Math.max(data[k+9],data[k+10],data[k+11])>255)
      throw new AssetMismatch('Invalid beard root')
    if(extended){
      const length=Math.hypot(data[k+12],data[k+13],data[k+14])
      if(length>.25*info.pupilSpanMm+.0001||data[k+14]<0||Math.abs(data[k+15])>.19*length+.0001)
        throw new AssetMismatch('Invalid free beard end')
      for(let j=0;j<=3;j++){
        const t=j/3, base=data[k+5], d=.68+.64*t
        point.set(base+d*data[k+12],2*t*base*data[k+6]+d*data[k+13]+4*(1-2*t)*data[k+15],
          base*(1.4-t)*data[k+7]+d*data[k+14]).normalize()
        const exposed=Math.min(1,length/base)*(.44+.56*t)
        for(let l=0;l<=1;l++)fibre.setXYZW(8*i+2*j+l,point.x,point.y,point.z,exposed)
      }
    }
    for(let j=0;j<3;j++){
      const id=index[tri*3+j]
      if(!vertices.has(id))vertices.set(id,new T.Vector3()
        .fromBufferAttribute(face.geometry.attributes.position,id).applyMatrix4(rest))
      anchors.push(vertices.get(id))
    }
    if(coeff){
      const a=anchors[3*i]
      x.subVectors(anchors[3*i+1],a)
      y.subVectors(anchors[3*i+2],a)
      const area=z.crossVectors(x,y).length()
      if(!(area>0))throw new AssetMismatch('Degenerate facial hair anchor')
      coeff[i*2]=area/x.lengthSq()
      coeff[i*2+1]=x.dot(y)/x.lengthSq()
    }
    tint.fromArray(data,k+9).multiplyScalar(1/255).convertSRGBToLinear()
    for(let j=0;j<8;j++)color.setXYZ(8*i+j,tint.r,tint.g,tint.b)
    for(let j=8*i;j<8*i+6;j+=2)indices.push(j,j+1,j+2,j+2,j+1,j+3)
  }
  geometry.setIndex(indices)
  geometry.setAttribute('position',position)
  geometry.setAttribute('normal',normal)
  geometry.setAttribute('spread',spread)
  geometry.setAttribute('color',color)
  if(fibre)geometry.setAttribute('fibre',fibre)
  const material=filament(extended)
  const mesh=new T.Mesh(geometry,material)
  mesh.name='Beard'
  mesh.frustumCulled=false
  head.add(mesh)
  const last=new Float64Array(face.morphTargetInfluences.length).fill(NaN)
  let dirty=true
  function update(){
    if(!mesh.visible)return
    const weights=face.morphTargetInfluences
    if(!dirty&&!weights.some((w,i)=>w!==last[i]))return
    dirty=false
    last.set(weights)
    for(const [id,p] of vertices)T.Mesh.prototype.getVertexPosition.call(face,id,p).applyMatrix4(rest)
    for(let i=0;i<n;i++){
      const a=anchors[3*i],b=anchors[3*i+1],c=anchors[3*i+2],k=stride*i
      x.subVectors(b,a)
      y.subVectors(c,a)
      root.copy(a).addScaledVector(x,data[k+1]).addScaledVector(y,data[k+2])
      z.crossVectors(x,y).normalize()
      // Transport by the polar rotation of both edges. A symmetric
      // stretch at a lip corner should have no spin of its own.
      if(coeff){
        y.addScaledVector(x,-coeff[i*2+1]).cross(z)
        x.multiplyScalar(coeff[i*2]).add(y)
      }
      x.normalize()
      y.crossVectors(z,x)
      along.copy(x).multiplyScalar(data[k+3]).addScaledVector(y,data[k+4])
      across.crossVectors(z,along)
      for(let j=0;j<=3;j++){
        const t=j/3, s=mm*data[k+5]*t
        point.copy(root).addScaledVector(along,s).addScaledVector(across,s*t*data[k+6])
          .addScaledVector(z,s*(1.4-.5*t)*data[k+7])
        if(extended){
          const d=mm*t*(.68+.32*t)
          point.addScaledVector(along,d*data[k+12])
            .addScaledVector(across,d*data[k+13]+mm*4*t*(1-t)*data[k+15])
            .addScaledVector(z,d*data[k+14])
        }
        for(let l=0;l<=1;l++){
          const v=8*i+2*j+l, r=(.5-l)*mm*data[k+8]*(1.-.9*t)
          position.setXYZ(v,point.x+r*across.x,point.y+r*across.y,point.z+r*across.z)
          spread.setXYZW(v,r*across.x,r*across.y,r*across.z,1-2*l)
          normal.setXYZ(v,z.x,z.y,z.z)
        }
      }
    }
    position.needsUpdate=normal.needsUpdate=spread.needsUpdate=true
  }
  update()
  return {mesh,update,dispose(){mesh.removeFromParent();geometry.dispose();material.dispose()}}
}
