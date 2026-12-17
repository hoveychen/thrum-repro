import * as T from 'three'

// A taper at normal portrait distance can cover less than a quarter of
// one pixel. Rasterising that geometry directly leaves a string of dots.
// Integrate the projected width of each ribbon over the pixel, retaining
// the authored silhouette and the ordinary glTF strip for other engines.
export function filterLashes(mesh,lids) {
  const pos=mesh.geometry.attributes.position
  const indices=mesh.geometry.index
  if(!pos||pos.count%2||!indices)return
  // The exporter emits paired vertices with common skinning and shape
  // displacements. Reject unrelated lash topology on imported assets.
  // Along the shaft every shape translates its root rigidly except blink.
  // Compute one open tangent and one curl displacement for each segment.
  const morph=mesh.geometry.morphAttributes.position, names=mesh.morphTargetDictionary
  const left=morph?.[names?.eyeBlinkLeft], right=morph?.[names?.eyeBlinkRight]
  if(!left||!right||!mesh.geometry.morphTargetsRelative)return
  const link=new Uint8Array(pos.count/2)
  for(let i=0;i<indices.count;i+=3){
    const a=indices.getX(i)>>1,b=indices.getX(i+1)>>1,c=indices.getX(i+2)>>1
    const lo=Math.min(a,b,c)
    if(Math.max(a,b,c)!==lo+1)return
    link[lo]=1
  }
  const axes=new Float32Array(pos.count*3)
  const curls=new Float32Array(pos.count*4)
  const point=(attr,i)=>new T.Vector3().fromBufferAttribute(attr,i)
  const halves=new Float32Array(pos.count*4)
  for(let i=0;i<pos.count;i+=2){
    const shift=new T.Vector3().fromBufferAttribute(pos,i+1)
      .sub(new T.Vector3().fromBufferAttribute(pos,i)).multiplyScalar(.5)
    if(shift.length()>.0004)return
    const a=link[i/2-1]?i-2:i, b=link[i/2]?i+2:i
    if(a===b)return
    const tangent=point(pos,b).add(point(pos,b+1)).sub(point(pos,a)).sub(point(pos,a+1)).multiplyScalar(.5)
    const blink=point(left,b).sub(point(left,a))
    const fold=point(right,b).sub(point(right,a))
    const eye=blink.lengthSq()>fold.lengthSq()?1:0
    const curl=eye?blink:fold
    for(let j=0;j<2;j++){
      tangent.toArray(axes,(i+j)*3)
      curls.set([curl.x,curl.y,curl.z,eye],(i+j)*4)
      const side=2*j-1
      halves.set([shift.x*side,shift.y*side,shift.z*side,side],(i+j)*4)
    }
  }
  mesh.geometry.setAttribute('lashHalf',new T.BufferAttribute(halves,4))
  mesh.geometry.setAttribute('lashAxis',new T.BufferAttribute(axes,3))
  mesh.geometry.setAttribute('lashCurl',new T.BufferAttribute(curls,4))
  // A paired fitting study renders into two viewports on one canvas.
  const size={value:new T.Vector2()}, viewport=new T.Vector4()
  mesh.onBeforeRender=renderer=>{
    renderer.getCurrentViewport(viewport)
    size.value.set(viewport.z,viewport.w)
  }
  const mat=mesh.material
  mat.transparent=true
  mat.depthWrite=false
  mat.forceSinglePass=true
  mat.onBeforeCompile=shader=>{
    shader.uniforms.lashResolution=size
    shader.uniforms.lashBlink=lids
    shader.vertexShader=`attribute vec4 lashHalf;
      attribute vec3 lashAxis;
      attribute vec4 lashCurl;
      uniform vec2 lashResolution,lashBlink;
      varying vec2 filament;
    `+shader.vertexShader.replace('#include <project_vertex>',`#include <project_vertex>
      mat3 frame=mat3(modelViewMatrix)*mat3(skinMatrix);
      vec3 sideOffset=frame*lashHalf.xyz;
      vec4 centre=mvPosition-vec4(sideOffset,0.);
      float closed=mix(lashBlink.y,lashBlink.x,lashCurl.w);
      vec3 shaft=frame*(lashAxis+closed*lashCurl.xyz);
      vec3 sight=isOrthographic?vec3(0.,0.,1.):normalize(-centre.xyz);
      vec3 across=cross(sight,shaft);
      float radius=length(sideOffset)*.94;
      // Preserve round coverage in profile when the flat strip would
      // turn edge-on. Its axis, root position and physical taper stay put.
      vec3 normalView=across/max(1.e-7,length(across));
      vec4 midpoint=projectionMatrix*centre;
      gl_Position=projectionMatrix*(centre+vec4(normalView*radius*lashHalf.w,0.));
      vec2 span=(gl_Position.xy/gl_Position.w-midpoint.xy/midpoint.w)*lashResolution*.5;
      float width=length(span);
      float bound=width+.79;
      gl_Position.xy+=span/max(width,.013)*1.58*gl_Position.w/lashResolution;
      filament=vec2(lashHalf.w*bound,width);
    `)
    shader.fragmentShader='varying vec2 filament;\n'+shader.fragmentShader
      .replace('#include <opaque_fragment>',`
        float start=filament.x-filament.y;
        float end=filament.x+filament.y;
        float coverage=smoothstep(-.79,.79,end)-smoothstep(-.79,.79,start);
        diffuseColor.a*=min(1.,coverage);
        #include <opaque_fragment>
      `)
  }
}
