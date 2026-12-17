import {oralProfile,applyOral} from './oral.js'
import {eyeShader,lidProfile,tearFilm} from './cornea.js'
import {sampleOcular} from './ocular.js'
import * as T from 'three'
import {filterLashes} from './lash.js'

// Light wrapping approximates single scattering. It is intentionally kept in
// the viewer, so the authored glTF remains a regular metallic/roughness asset.
const grade=`
  #ifdef TONE_MAPPING
    vec3 incoming=max(gl_FragColor.rgb,vec3(0.));
    vec3 graded=mix(AgXToneMapping(incoming),ACESFilmicToneMapping(incoming*.655),.37);
    gl_FragColor.rgb=graded;
  #endif
`
// The stage has one luminous panel and a set of diffuse bounce lights.
// Resolve a narrow oil lobe on the moving pore normal and a wider panel
// lobe on a smoother normal. Only the key represents a visible emitter.
const oil='reflectedLight.directSpecular += irradiance * BRDF_GGX_Multiscatter( directLight.direction, geometryViewDir, geometryNormal, material );'
const reflectionModel=`
   vec3 micro=BRDF_GGX_Multiscatter( directLight.direction, geometryViewDir, geometryNormal, material );
   vec3 halfVector=normalize(geometryViewDir+directLight.direction);
   vec3 panelNormal=normalize(mix(geometryNormal,tissueNormal,.36));
   float reflectCos=max(.001,dot(panelNormal,halfVector));
   float rough2=material.roughness*material.roughness;
   float width2=.042+.73*rough2*rough2;
   float cosine2=reflectCos*reflectCos;
   float distribution=exp2(1.442695*(cosine2-1.)/max(width2*cosine2,.001))/
       max(.003,PI*width2*cosine2*cosine2);
   float viewN=clamp(dot(panelNormal,geometryViewDir),0.,1.);
   float incidentN=clamp(dot(panelNormal,directLight.direction),0.,1.);
   float visible=distribution/(4.*mix(.34,1.,viewN)*mix(.34,1.,incidentN));
   vec3 wide=material.specularColorBlended*visible;
   float panel=step(.9999,dot(directLight.direction,directionalLights[0].direction));
   reflectedLight.directSpecular+=irradiance*(mix(.16,.42,panel)*micro+.97*panel*wide);
`
const pigmentFootprint=split=>`
// Estimate how much skin a screen pixel covers in model millimetres.
// Use two filtered samples to soften resolved pigment up close
// and recover contrast lost to minification at a distance.
// Leave tangent relief, reflected light and the raw map intact.
vec3 mmX=1000.*dFdx(vViewPosition), mmY=1000.*dFdy(vViewPosition);
float pitch=sqrt(max(1.e-6,min(dot(mmX,mmX),dot(mmY,mmY))));
float nearSkin=1.-smoothstep(.143,.235,pitch);
float farSkin=smoothstep(.256,.496,pitch)*(1.-smoothstep(.73,1.34,pitch));
if(displayMode==0 && nearSkin+farSkin>.001) {
  float blurScale=clamp(.346/pitch,1.82,7.);
  vec2 dx=uvDx*blurScale, dy=uvDy*blurScale;
  vec3 under=textureGrad(map,vMapUv,dx,dy).rgb;
  ${split?`if(divider>=0.0 && gl_FragCoord.x>=divider)
      under=textureGrad(comparison,vMapUv,dx,dy).rgb;`:''}
  vec3 band=clamp(under-diffuseColor.rgb,-.34*diffuseColor.rgb,.37*diffuseColor.rgb);
  diffuseColor.rgb+=band*(vec3(.333,.239,.174)*nearSkin*skinScatter-.29*farSkin);
}
`
const softSkin=`
vec3 tissueNormal;
#ifdef TISSUE_TRANSPORT
varying vec4 tissueTransport;
uniform float tissueMix;
#endif
vec3 skinPanel(vec3 energy,float wetness){
  return skinReflection*(.876-wetness*.316)*energy/(1.+energy*.561);
}
`+T.ShaderChunk.lights_physical_pars_fragment.replace(
  'reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseContribution );',
  `float nl=dot(geometryNormal,directLight.direction);
   float broad=dot(tissueNormal,directLight.direction);
   vec3 surf=mix(vec3(nl),vec3(broad),vec3(.55,.28,.14));
   vec3 wrap=vec3(.32,.147,.097);
   vec3 diffusion=pow(clamp((surf+wrap)/(1.0+wrap),0.,1.),vec3(1.11));
   #ifdef TISSUE_TRANSPORT
     float curve=tissueTransport.y*tissueMix;
     float convex=smoothstep(.018,.19,curve);
     float recessed=smoothstep(.02,.18,-curve);
     // A wider cone of incident directions illuminates the rounded edge.
     vec3 blur=vec3(.078,.039,.022)*convex;
     diffusion+=blur*clamp(1.-broad*broad*1.35,0.,1.);
     // The far side of the tissue contributes mostly longer wavelengths.
     float behind=max(0.,-.012-broad);
     float thin=tissueTransport.x*tissueMix;
     float edge=pow(clamp(dot(-directLight.direction,geometryViewDir)*.78+.22,0.,1.),2.);
     diffusion+=vec3(.94,.174,.061)*thin*behind*(.6+.95*edge);
     diffusion+=vec3(.058,.024,.013)*recessed*(1.-max(0.,broad));
   #endif
   reflectedLight.directDiffuse += mix(irradiance, directLight.color*diffusion, skinScatter) * BRDF_Lambert( material.diffuseContribution );`).replace(oil,reflectionModel)
// Orthographic key, 0.58 m over 1536 samples and 3.95 m deep. Separate
// contact and distant blockers using differences of shadow comparisons.
// A single cutoff for each disk embossed two outlines on the skin behind
// the ear. Crossfade the disks over 2.5–12.9 mm and 14.8–39.5 mm instead.
const softShadow=T.ShaderChunk.shadowmap_pars_fragment.replace(
  /vec2 texelSize = vec2\( 1\.0 \) \/ shadowMapSize;[\s\S]*?\) \* 0\.2;/,
  `vec2 pixel=1./shadowMapSize;
   vec2 st=shadowCoord.xy;
   float z=shadowCoord.z;
   float phi=interleavedGradientNoise(gl_FragCoord.xy)*PI2;
   // Jitter the depth transitions independently of the angular samples.
   // Shared strata preserve full shadow when the whole disk is blocked.
   float phase=interleavedGradientNoise(gl_FragCoord.yx+vec2(2.31,7.27));
   float nearBlock=0.;
   for(int i=0;i<6;i++) {
      float t=fract(float(i)/6.+phase);
      float medium=z-mix(.00063,.00327,t);
      vec2 uv=st+pixel*vogelDiskSample(i,6,phi)*shadowRadius;
      nearBlock+=texture(shadowMap,vec3(uv,medium))-texture(shadowMap,vec3(uv,z));
   }
   float midBlock=0.;
   for(int i=0;i<12;i++){
      float t=fract(float(i)/6.+phase);
      float u=fract(float(i)*.8333333-phase);
      float medium=z-mix(.00063,.00327,t);
      float distant=z-mix(.00375,.0100,u);
      vec2 uv=st+pixel*vogelDiskSample(i,12,phi+.19)*shadowRadius*4.8;
      midBlock+=texture(shadowMap,vec3(uv,distant))-texture(shadowMap,vec3(uv,medium));
   }
   float farShadow=0.;
   for(int i=0;i<18;i++){
      float u=fract(float(i)*.8333333-phase);
      float distant=z-mix(.00375,.0100,u);
      vec2 uv=st+pixel*vogelDiskSample(i,18,phi+.62)*shadowRadius*13.8;
      farShadow+=texture(shadowMap,vec3(uv,distant));
   }
   shadow=clamp(farShadow/18.-midBlock/12.-nearBlock/6.,0.,1.);`)
if(softShadow===T.ShaderChunk.shadowmap_pars_fragment||!softSkin.includes("float broad=")||!softSkin.includes(reflectionModel)){
  throw new Error('Review the pinned Three.js skin and PCF shader hooks')
}

const wrinkles=`
  vec2 stepUV=vec2(1./2048.,0.);
  vec4 a=texture2D(wrinkleMap,vNormalMapUv-stepUV.xy);
  vec4 b=texture2D(wrinkleMap,vNormalMapUv+stepUV.xy);
  vec4 c=texture2D(wrinkleMap,vNormalMapUv-stepUV.yx);
  vec4 d=texture2D(wrinkleMap,vNormalMapUv+stepUV.yx);
  vec4 zoneWeights=expression;
  float pressure=0.;
  float upperPressure=0.;
  float browTint=0.;
  vec2 profileSlope=vec2(0.);
  #ifdef STRAIN_ATLAS
    // Measurements are in the UV chart of the moving mesh. A stretch
    // and a laugh can have the same gape with quite different creases.
    vec2 sq=(vNormalMapUv-vec2(.26,.345))/.48;
    vec2 sx=dFdx(sq),sy=dFdy(sq);
    float sideSmile=mix(labialWeights.y,labialWeights.x,smoothstep(.43,.57,vMapUv.x));
    float otherSmile=mix(labialWeights.x,labialWeights.y,smoothstep(.43,.57,vMapUv.x));
    vec4 activeFold=poseRelief;
    activeFold.y+=max(0.,sideSmile-otherSmile-.032)*reliefGain;
    #ifdef LOWER_RELIEF
      vec4 activeHold=mix(holdRight,holdLeft,smoothstep(.454,.546,vMapUv.x));
      activeFold.x=max(0.,activeFold.x-.41*activeHold.y);
    #endif
    float totalFold=dot(activeFold,vec4(1.));
    #ifdef LOWER_RELIEF
      // The reference contour is already registered separately for each
      // pose. Keep only the broad component of the shared smile field.
      zoneWeights.a=min(expression.a,1.26*totalFold)*.19;
    #else
      zoneWeights.a=min(expression.a,1.26*totalFold)*.49;
    #endif
    #ifdef UPPER_RELIEF
      vec4 activeUpper=mix(upperRight,upperLeft,smoothstep(.454,.546,vMapUv.x));
      vec2 uq=(vNormalMapUv-vec2(.26,.295))/vec2(.48,.30);
      float reliefSize=float(textureSize(foldAtlas,0).y);
      vec2 uvScale=vec2(1.,1536./reliefSize);
      sx*=uvScale; sy*=uvScale;
      float press=dot(activeUpper,vec4(1.));
      zoneWeights.rgb*=max(vec3(.12),vec3(1.)-.79*press);
      if(press>.0001 && max(abs(uq.x-.5),abs(uq.y-.5))<.5){
        vec2 st=vec2(uq.x,(1536.+960.*uq.y)/reliefSize);
        vec2 tap=1./vec2(1536.,reliefSize);
        vec4 u0=textureGrad(foldAtlas,st-vec2(tap.x,0.),sx,sy);
        vec4 u1=textureGrad(foldAtlas,st+vec2(tap.x,0.),sx,sy);
        vec4 u2=textureGrad(foldAtlas,st-vec2(0.,tap.y),sx,sy);
        vec4 u3=textureGrad(foldAtlas,st+vec2(0.,tap.y),sx,sy);
        profileSlope=vec2(dot(u0-u1,activeUpper),dot(u2-u3,activeUpper))*1.13*foldResponse.x;
        upperPressure=dot((u0+u1+u2+u3)*.25-vec4(128./255.),activeUpper)*(255./216.)*foldResponse.y;
        pressure=upperPressure;
        #ifdef BROW_TINT
          if(uq.y<528./960.){
            vec2 toneUv=vec2(uq.x,(3568.+960.*uq.y)/reliefSize);
            vec4 hue=textureGrad(foldAtlas,toneUv,sx,sy)-vec4(128./255.);
            browTint=dot(hue,activeUpper)*(255./370.)*foldResponse.y;
          }
        #endif
      }
    #endif
    #ifdef LOWER_RELIEF
      // Neutral, closed smile, compression and frown occupy a cropped
      // continuation of the lower chart with unchanged texel pitch.
      float reserved=dot(activeHold,vec4(1.));
      vec2 contactUv=(vNormalMapUv-vec2(.26,.49))/vec2(.48,.335);
      if(reserved>.0001 && totalFold<.99999 && max(abs(contactUv.x-.5),abs(contactUv.y-.5))<.5){
        activeHold*=min(1.,max(0.,reliefGain-totalFold)/reserved);
        vec2 st=vec2(contactUv.x,(2496.+1072.*contactUv.y)/reliefSize);
        vec2 tap=1./vec2(1536.,reliefSize);
        vec4 u0=textureGrad(foldAtlas,st-vec2(tap.x,0.),sx,sy);
        vec4 u1=textureGrad(foldAtlas,st+vec2(tap.x,0.),sx,sy);
        vec4 u2=textureGrad(foldAtlas,st-vec2(0.,tap.y),sx,sy);
        vec4 u3=textureGrad(foldAtlas,st+vec2(0.,tap.y),sx,sy);
        profileSlope+=vec2(dot(u0-u1,activeHold),dot(u2-u3,activeHold))*1.28*foldResponse.x;
        pressure+=dot((u0+u1+u2+u3)*.25-vec4(128./255.),activeHold)*(255./216.)*foldResponse.y;
      }
    #endif
    // Reserve the coefficient chart above the first active skin texel.
    #ifdef CHEEK_TURN
      bool onCheek=sq.y>.154;
    #else
      bool onCheek=true;
    #endif
    if(totalFold>0.0001 && onCheek && max(abs(sq.x-.5),abs(sq.y-.5))<.5){
      #ifdef UPPER_RELIEF
        sq*=uvScale;
      #endif
      vec2 texel=vec2(1./1536.,0.);
      vec2 vertical=texel.yx;
      #ifdef UPPER_RELIEF
        vertical*=uvScale;
      #endif
      vec4 f0=textureGrad(foldAtlas,sq-texel.xy,sx,sy);
      vec4 f1=textureGrad(foldAtlas,sq+texel.xy,sx,sy);
      vec4 f2=textureGrad(foldAtlas,sq-vertical,sx,sy);
      vec4 f3=textureGrad(foldAtlas,sq+vertical,sx,sy);
      float rolled=0.;
      #ifdef CHEEK_TURN
        // Optical pressure varies with visibility of the near fold. The
        // head axis is skinned, so a nod and a camera orbit agree.
        float sideCamera=dot(normalize(lateralHead),isOrthographic?vec3(0.,0.,1.):normalize(vViewPosition));
        float grazingView=smoothstep(.03,.72,sideCamera*sign(vMapUv.x-.5));
        vec2 along=(vNormalMapUv-vec2(.34,.565))/vec2(.32,.20);
        if(min(along.x,along.y)>0. && max(along.x,along.y)<1.){
          vec2 st=along*vec2(384.,224.)/vec2(1536.,4096.);
          vec4 factors=(textureLod(foldAtlas,st,0.)-vec4(128./255.))*(255./127.);
          rolled=clamp(dot(factors,activeFold)/max(.001,totalFold),0.,1.)*grazingView;
        }
      #elif defined(LOWER_RELIEF)
        // A frontal pressure measurement does not describe the far
        // shoulder of the crease. Blend toward relief alone as the
        // cheek turns, retaining the pressure of the visible valley.
        float sideCamera=dot(normalize(lateralHead),isOrthographic?vec3(0.,0.,1.):normalize(vViewPosition));
        float roll=smoothstep(.08,.98,sideCamera*sign(vMapUv.x-.5));
        float cheek=smoothstep(.011,.058,abs(vMapUv.x-.5));
        rolled=roll*cheek*.61;
      #endif
      float shade=dot((f0+f1+f2+f3)*.25-vec4(128./255.),activeFold)*(255./216.);
      profileSlope+=vec2(dot(f0-f1,activeFold),dot(f2-f3,activeFold))*1.31*foldResponse.x*(1.-.49*rolled);
      pressure+=shade*foldResponse.y*(1.-rolled);
    }
  #endif
  #ifdef UPPER_RELIEF
    if(vNormalMapUv.y>=.58){
      // Interpolated pale filaments are anchored to the rest UV. Glancing
      // light resolves more of the bristle than a front-lit side surface.
      zoneWeights.r=0.;
      float grazing=1.-clamp(dot(normal,(isOrthographic?vec3(0.,0.,1.):normalize(vViewPosition))),0.,1.);
      float visible=smoothstep(.063,.524,grazing);
      float fibre=dot(vec4(a.r,b.r,c.r,d.r),vec4(.25))-128./255.;
      float response=visible*min(1.,dot(activeFold,vec4(.37,1.,1.,.86)));
      if(displayMode!=1)
        diffuseColor.rgb*=exp(vec3(1.84,2.29,2.45)*fibre*response);
      profileSlope+=vec2(a.r-b.r,c.r-d.r)*response*.18;
    }
  #endif
  vec2 detail=vec2(dot(a-b,zoneWeights),dot(c-d,zoneWeights));
  vec4 relief=(a+b+c+d)*.25-vec4(.502);
  vec2 slope=detail*.74+vec2(a.a-b.a,c.a-d.a)*zoneWeights.a*.39+profileSlope;
  normal=normalize(normal+tbn*vec3(slope,0.));
  float height=dot(relief,zoneWeights);
  float creaseContact=smoothstep(.074,.485,-relief.a*zoneWeights.a);
  // The deep contact along a smile groove tapers out before the much
  // shallower folds along the lower lid. Both still perturb the normal.
  creaseContact*=mix(.24,1.,smoothstep(.549,.645,vMapUv.y));
  // A lifted crease shades short wavelengths more strongly. A single
  // grey multiplier leaves the old warm edge in the resting texture.
  vec3 opticalDepth=2.18*(vec3(pressure)+vec3(.76,-.24,-.56)*browTint);
  if(displayMode!=1) diffuseColor.rgb*=clamp(1.0+height*.48,.6,1.18)*exp(opticalDepth);
  creaseContact=max(creaseContact,.41*smoothstep(.107,.525,-pressure));
`
const sampleLabial=`
  float cover=0.;
  vec4 labN=vec4(.5,.5,1.,0.);
  bool rightHand=divider>=0.0 && gl_FragCoord.x>=divider;
  vec2 lipUV=(vMapUv-vec2(.385,.555))/.23;
  float enabled=rightHand?labialEnabled.y:labialEnabled.x;
  // Adjacent fragments outside a tile do not execute the pose blend.
  // Compute derivatives before branching to avoid sampling distant mip
  // levels at the edges of a partially covered 2 x 2 fragment group.
  #ifdef LABIAL_VOICE
    vec2 grid=vec2(.25,.4);
  #elif defined(LABIAL_EIGHT)
    vec2 grid=vec2(.25,.5);
  #elif defined(LABIAL_GRID)
    vec2 grid=vec2(1./3.,.5);
  #else
    vec2 grid=vec2(1.,1./3.);
  #endif
  vec2 lipDx=dFdx(lipUV)*grid, lipDy=dFdy(lipUV)*grid;
  float tile=1.-smoothstep(.458,.493,max(abs(lipUV.x-.5),abs(lipUV.y-.5)));
  if(enabled>.5 && tile>0.){
    float smile=mix(labialWeights.y,labialWeights.x,smoothstep(.35,.65,lipUV.x));
    float pull=smoothstep(.14,.81,smile)*(1.-.52*labialWeights.w);
    #ifdef LABIAL_GRID
    float narrow=smoothstep(.15,.83,labialWeights.w)*(1.-pull);
    float open=(1.-narrow)*labialWeights.z*(1.-smoothstep(.15,.64,smile));
    float onset=smoothstep(.07,.53,smile);
    float full=onset*smoothstep(.53,.89,smile);
    vec3 primary=vec3(1.-onset,full*(1.-labialWeights.z),full*labialWeights.z)*(1.-narrow-open);
    vec3 extra=vec3(narrow,(onset-full)*(1.-narrow-open),open);
    vec2 st=lipUV*grid;
    vec2 stepX=vec2(grid.x,0.),stepY=vec2(0.,grid.y);
    // The tongue and upper/lower crowns are separate surfaces. Coverage is
    // stored per pose to let the wet margin disappear naturally in a press.
    vec4 c0=textureGrad(labialColor,st,lipDx,lipDy);
    vec4 c1=textureGrad(labialColor,st+stepX,lipDx,lipDy);
    vec4 c2=textureGrad(labialColor,st+2.*stepX,lipDx,lipDy);
    vec4 c3=textureGrad(labialColor,st+stepY,lipDx,lipDy);
    vec4 c4=textureGrad(labialColor,st+stepY+stepX,lipDx,lipDy);
    vec4 c5=textureGrad(labialColor,st+stepY+2.*stepX,lipDx,lipDy);
    #ifdef LABIAL_EIGHT
      // The observed mouth actions use the same path interpolation as
      // their correctives. Unregistered combinations use the ARKit mix.
      vec2 endRow=3.*stepX;
      float specified=dot(namedSmile,vec4(1.))+closedSmile;
      float residual=1.-clamp(specified,0.,1.);
      primary=residual*primary+vec3(0.,namedSmile.y,namedSmile.w);
      extra=residual*extra+vec3(0.,namedSmile.x,0.);
      vec4 laughColor=textureGrad(labialColor,st+endRow,lipDx,lipDy);
      vec4 closedColor=textureGrad(labialColor,st+endRow+stepY,lipDx,lipDy);
      vec2 corners=vec2(laughColor.a*namedSmile.z,closedColor.a*closedSmile);
    #endif
    primary*=vec3(c0.a,c1.a,c2.a);
    extra*=vec3(c3.a,c4.a,c5.a);
    cover=dot(primary+extra,vec3(1.));
    #ifdef LABIAL_EIGHT
      cover+=corners.x+corners.y;
      corners/=max(.0001,cover);
    #endif
    primary/=max(.0001,cover);
    extra/=max(.0001,cover);
    vec3 pigment=mat3(c0.rgb,c1.rgb,c2.rgb)*primary+mat3(c3.rgb,c4.rgb,c5.rgb)*extra;
    labN=textureGrad(labialTangent,st,lipDx,lipDy)*primary.x
         +textureGrad(labialTangent,st+stepX,lipDx,lipDy)*primary.y
         +textureGrad(labialTangent,st+2.*stepX,lipDx,lipDy)*primary.z
         +textureGrad(labialTangent,st+stepY,lipDx,lipDy)*extra.x
         +textureGrad(labialTangent,st+stepY+stepX,lipDx,lipDy)*extra.y
         +textureGrad(labialTangent,st+stepY+2.*stepX,lipDx,lipDy)*extra.z;
    #ifdef LABIAL_EIGHT
      pigment+=laughColor.rgb*corners.x+closedColor.rgb*corners.y;
      labN+=textureGrad(labialTangent,st+endRow,lipDx,lipDy)*corners.x
          +textureGrad(labialTangent,st+endRow+stepY,lipDx,lipDy)*corners.y;
    #endif
    #else
    vec3 gain=vec3(1.-pull,pull*(1.-labialWeights.z),pull*labialWeights.z);
    vec2 shift=vec2(0.,1./3.);
    vec2 st=lipUV*grid;
    vec4 c0=textureGrad(labialColor,st,lipDx,lipDy);
    vec4 c1=textureGrad(labialColor,st+shift,lipDx,lipDy);
    vec4 c2=textureGrad(labialColor,st+2.*shift,lipDx,lipDy);
    vec3 contribution=gain*vec3(c0.a,c1.a,c2.a);
    cover=dot(contribution,vec3(1.));
    contribution/=max(cover,.0001);
    vec3 pigment=mat3(c0.rgb,c1.rgb,c2.rgb)*contribution;
    labN=textureGrad(labialTangent,st,lipDx,lipDy)*contribution.x
         +textureGrad(labialTangent,st+shift,lipDx,lipDy)*contribution.y
         +textureGrad(labialTangent,st+2.*shift,lipDx,lipDy)*contribution.z;
    #endif
    #ifdef LABIAL_VOICE
      // Only the moving vermilion uses the compact speech row. Keep the
      // matched full-resolution skin visible beside it and outside the
      // masks. Premultiply before combining two partially exposed poses.
      vec4 spoken=vec4(0.),spokenNormal=vec4(0.);
      vec2 inset=lipUV-vec2(.25,.3125);
      float band=1.-smoothstep(.228,.246,max(abs(inset.x-.25),abs(inset.y-.25)));
      for(int i=0;i<8;i++){
        float w=speechLips[i]*band;
        if(w<=.00001)continue;
        vec2 uvSpoken=inset*grid+vec2(float(i)*.125,.8);
        vec4 colour=textureGrad(labialColor,uvSpoken,lipDx,lipDy);
        float visibility=w*colour.a;
        spoken+=vec4(colour.rgb,1.)*visibility;
        spokenNormal+=textureGrad(labialTangent,uvSpoken,lipDx,lipDy)*visibility;
      }
      if(spoken.a>.00001){
        float baseCover=cover*(1.-min(spoken.a,1.));
        float inv=1./max(.0001,baseCover+spoken.a);
        pigment=(baseCover*pigment+spoken.rgb)*inv;
        labN=(baseCover*labN+spokenNormal)*inv;
        cover=min(baseCover+spoken.a,1.);
      }
    #endif
    cover*=tile;
    diffuseColor.rgb=mix(diffuseColor.rgb,pigment,cover);
  }
  float wetLip=labN.a*cover;
`
export function finish(obj,wrinkleMap,blinkMap,labial=[],oralData=null,ocular=null,optics=null,orbitalMap=null,strainMap=null) {
  const tissueMix={value:1}
  // Eye centres from the skin bind matrices. The head and the orbits
  // have the same object space at rest, regardless of skeleton height.
  const sphere=(side)=>{
    const disabled={value:new T.Vector4(0,0,0,0)}
    const sk=obj.getObjectByName('Face')?.skeleton
    if(!sk)return disabled
    const index=sk.bones.findIndex(b=>b.name==='Eye'+side)
    if(index<0)return disabled
    const center=new T.Vector3().setFromMatrixPosition(sk.boneInverses[index].clone().invert())
    const radii=[]
    obj.traverse(o=>{
      if(!o.isMesh||o.material?.name!=='Iris')return
      const p=o.geometry.getAttribute('position')
      const a=new T.Vector3()
      for(let i=0;i<p.count;i++){
        a.fromBufferAttribute(p,i)
        if(a.x*center.x>0)radii.push(a.distanceTo(center))
      }
    })
    radii.sort((a,b)=>a-b)
    const radius=radii[Math.floor(radii.length*.5)]
    return radius>0?{value:new T.Vector4(center.x,center.y,center.z,radius)}:disabled
  }
  const socketL=sphere('Left'),socketR=sphere('Right')
  const orbit=lidProfile(ocular)
  const ocularFlex={value:new T.Vector2()}
  const upperLeft={value:new T.Vector4(0,0,0,0)},upperRight={value:new T.Vector4(0,0,0,0)}
  const holdLeft={value:new T.Vector4(1,0,0,0)},holdRight={value:new T.Vector4(1,0,0,0)}
  const hasUpper=strainMap&&strainMap.image.height>strainMap.image.width
  const hasLower=strainMap&&strainMap.image.height>=3568
  const hasTint=strainMap&&strainMap.image.height===4096
  const cheekTurn=hasTint&&strainMap.userData?.turn?.width===384&&strainMap.userData.turn.height===224
  const strainWeights={value:new T.Vector4(0,0,0,0)},strainDetail={value:1}
  const tearCentre={value:new T.Vector4(...(optics?.tear??[-11,-2.36,-11,-2.36]))}
  const liningMap={value:obj.getObjectByName('Lid_margin')?.material?.map||null}
  const trace=oralProfile(oralData)
  const grid=labial.length>0&&labial[0].image.width>labial[0].image.height
  const voice=grid&&labial[0].image.width*5===labial[0].image.height*8
  const eight=grid&&(voice||labial[0].image.width===2*labial[0].image.height)
  const speechLips={value:new Float32Array(8)}
  const namedSmile={value:new T.Vector4(0,0,0,0)},closedSmile={value:0}
  const expression={value:new T.Vector4(0,0,0,0)},scatter={value:.88},reflection={value:1},foldResponse={value:new T.Vector2(1,1)},lids={value:new T.Vector2()}
  const eyePose={value:new T.Vector4()},narrow={value:new T.Vector2()}
  const cache=[],debug={value:0},aperture={value:1}
  const comparison={value:null},divider={value:-1}
  const depthCenter={value:0}
  const labialEnabled={value:new T.Vector2()},labialWeights={value:new T.Vector4()}
  obj.traverse(mesh=>{
    if(!mesh.isMesh)return
    const mat=mesh.material
    const skin=mat.name==='Skin', neck=mat.name==='Neck', eye=mat.name==='Iris'
    mesh.frustumCulled=false
    cache.push([mesh,mat])
    if(mat.name==='Lashes')filterLashes(mesh,lids)
    if(mat.name==='Lid margin'&&!mesh.geometry.getAttribute('_wetline')){
      // Older exports preserve the four nested rings in vertex order.
      const count=mesh.geometry.attributes.position.count, n=count/8
      const ring=Float32Array.from({length:count},(_,i)=>(n===28||n===56)?Math.floor(i/n)%4:0.)
      mesh.geometry.setAttribute('_wetline',new T.BufferAttribute(ring,1))
    }
    if(mat.name==='Fibres'){
      mat.alphaToCoverage=true
      mat.alphaTest=.29
      mat.map.anisotropy=8
      mat.customProgramCacheKey=()=>'hair'
      mat.onBeforeCompile=shader=>{
        shader.fragmentShader=shader.fragmentShader
          .replace('#include <normal_fragment_begin>',T.ShaderChunk.normal_fragment_begin.replace('normal *= faceDirection;', ''))
          .replace('vec3 outgoingLight = totalDiffuse + totalSpecular','vec3 outgoingLight = totalDiffuse + totalSpecular*.42')
      }
    }
    if(skin||neck){
      mat.normalScale.set(.84,.84)
      mat.map.anisotropy=8
      if(mat.normalMap)mat.normalMap.anisotropy=8
    }
    if(neck){
      mat.onBeforeCompile=shader=>{
        shader.uniforms.skinScatter=scatter
        shader.uniforms.skinReflection=reflection
        // The two skin charts share a specular response at their seam.
        shader.fragmentShader='uniform float skinScatter,skinReflection;\n'+shader.fragmentShader
          .replace('#include <lights_physical_pars_fragment>',softSkin)
          .replace('#include <map_fragment>',`#include <map_fragment>
            vec2 uvDx=dFdx(vMapUv),uvDy=dFdy(vMapUv);
            ${pigmentFootprint(false)}`)
          .replace('vec3 outgoingLight = totalDiffuse + totalSpecular','vec3 outgoingLight = totalDiffuse + skinPanel(totalSpecular,0.)')
      }
    }
    if(skin||eye){
      mat.onBeforeCompile=shader=>{
        if(skin){
          if(strainMap){
            Object.assign(shader.uniforms,{foldAtlas:{value:strainMap},poseRelief:strainWeights,upperLeft,upperRight,holdLeft,holdRight,foldResponse,reliefGain:strainDetail})
            shader.fragmentShader='uniform sampler2D foldAtlas; uniform vec2 foldResponse; uniform vec4 poseRelief,upperLeft,upperRight,holdLeft,holdRight; uniform float reliefGain;\n'+shader.fragmentShader
          }
          if(orbitalMap){
            Object.assign(shader.uniforms,{ocularFlex,orbitalMap:{value:orbitalMap}})
            shader.fragmentShader='uniform vec2 ocularFlex; uniform sampler2D orbitalMap;\n'+shader.fragmentShader
          }
          Object.assign(shader.uniforms,{namedSmile,closedSmile,speechLips,labialEnabled,labialWeights,labialColor:{value:labial[0]||blinkMap},labialTangent:{value:labial[1]||wrinkleMap}})
          Object.assign(shader.uniforms,{wrinkleMap:{value:wrinkleMap},blinkMap:{value:blinkMap},lids,expression,skinScatter:scatter,skinReflection:reflection,comparison,divider})
          shader.fragmentShader='uniform sampler2D comparison; uniform float divider; uniform sampler2D wrinkleMap; uniform sampler2D blinkMap; uniform vec2 lids; uniform vec4 expression; uniform float skinScatter,skinReflection;\n'+shader.fragmentShader
            .replace('#include <lights_physical_pars_fragment>',softSkin)
            .replace('#include <normal_fragment_maps>','#include <normal_fragment_maps>\n'+wrinkles)
            .replace('#include <map_fragment>',`#include <map_fragment>
            vec2 uvDx=dFdx(vMapUv), uvDy=dFdy(vMapUv);
            if(divider>=0.0 && gl_FragCoord.x>=divider) diffuseColor.rgb=textureGrad(comparison,vMapUv,uvDx,uvDy).rgb;
            ${pigmentFootprint(true)}
            ${sampleLabial}
            vec4 shut=texture2D(blinkMap,vMapUv);
            float blink=mix(lids.y,lids.x,step(.5,vMapUv.x));
            float closure=min(1.,shut.a*${optics?.contact?'1.666667':'1.'})*blink;
            float contactMask=${optics?.contact?'smoothstep(.605,.96,shut.a)':'0.'};
            float lidShadow=contactMask*mix(.13,1.,smoothstep(.48,.965,blink));
            diffuseColor.rgb=mix(diffuseColor.rgb,shut.rgb,closure);
            ${sampleOcular}`)
            .replace('#include <roughnessmap_fragment>','#include <roughnessmap_fragment>\nroughnessFactor=mix(roughnessFactor,.39,wetLip);')
            .replace('#include <normal_fragment_maps>',T.ShaderChunk.normal_fragment_maps.replace('mapN.xy *= normalScale;','mapN=mix(mapN,labN.rgb*2.-1.,cover); mapN.xy *= normalScale * (1.-.86*closure); mapN.xy+=orbital.gb*.316;'))
            .replace('vec3 outgoingLight = totalDiffuse + totalSpecular',`
              vec2 mouthCorner=vec2(abs(vMapUv.x-.5)-.044,vMapUv.y-.687)/vec2(.014,.019);
              float foldAO=1.-.97*exp(-dot(mouthCorner,mouthCorner))*
                (1.-smoothstep(.059,.25,diffuseColor.r));
              // Narrow valleys occlude direct as well as bounced light.
              // The signed pose field is exactly neutral at rest.
              #ifdef STRAIN_ATLAS
                // The broad normal and cast shadow already account for
                // part of the valley. Avoid doubling its extinction on
                // the unlit shoulder as the key travels across the face.
                float ambient=dot(totalDiffuse,vec3(.2126,.7152,.0722))/
                  max(.022,dot(diffuseColor.rgb,vec3(.2126,.7152,.0722)));
                float unlit=1.-smoothstep(.31,1.08,ambient);
                // Occlusion follows the actual posed fold. The older
                // smile-only groove can sit on the opposite shoulder.
                #ifdef LOWER_RELIEF
                  float pinched=smoothstep(.096,.31,-pressure)*unlit*.55;
                #else
                  float pinched=smoothstep(.096,.31,-pressure)*unlit*
                    mix(.12,1.,smoothstep(.056,.198,-relief.a));
                #endif
                creaseContact*=1.-.79*pinched;
                totalDiffuse*=exp(-.85*pinched*pressure);
              #endif
              #ifdef TISSUE_TRANSPORT
                float sheltered=max(0.,tissueTransport.z-.52*tissueTransport.w);
                float softOcclusion=min(.49,sheltered*1.1)*tissueMix*skinScatter;
                totalDiffuse*=1.-softOcclusion*vec3(.69,.86,.92);
                totalSpecular*=1.-softOcclusion;
              #endif
              totalDiffuse*=(1.-.63*creaseContact)*(1.-.52*lidShadow);
              // The orbit and lash roots obstruct the reflected panel. Use
              // the same anatomical support that follows the lids on closure.
              // The eyeball blocks the sky under the moving lid. Use
              // the projected area of its disc and the geometric normal.
              float distanceToEye=max(length(orbitOffset.xyz),.9);
              vec3 radial=orbitOffset.xyz/distanceToEye;
              float surfaceAngle=dot(tissueNormal,radial);
              float closeEye=1.-smoothstep(.939,1.246,distanceToEye);
              float underLid=1.-smoothstep(-1.07,.62,surfaceAngle);
              float socketAO=closeEye*underLid*(.41+.59*smoothstep(-.68,.22,orbitOffset.w));
              totalDiffuse*=1.-socketAO*vec3(.598,.645,.678);
              totalSpecular*=1.-socketAO*.93;
              // The orbital rim returns diffuse light from the cheek under
              // the key. Its opposite side is more sheltered from the sky.
              // Resolve this in the posed head frame, including a mirrored
              // key and a turning head. Keep the lid margin and lashes dark.
              float suborbital=smoothstep(.285,.52,-orbitLocal.y)*
                (1.-smoothstep(.88,1.56,-orbitLocal.y))*
                (1.-smoothstep(.62,1.79,abs(orbitLocal.x)))*
                smoothstep(-.4,.62,orbitLocal.z);
              vec3 panelAxis=directionalLights[0].direction;
              float panelSide=dot(normalize(lateralHead),panelAxis)*orbitLocal.w;
              float exposure=smoothstep(-.56,.63,panelSide);
              float panelPower=min(1.,directionalLights[0].color.r*.25);
              float arc=suborbital*panelPower*skinScatter*(1.-lidShadow);
              totalDiffuse*=1.-.091*(1.-exposure)*arc;
              vec3 returnLight=vec3(.193,.204,.221)*diffuseColor.rgb;
              totalDiffuse+=returnLight*arc*exposure*(.46+.54*smoothstep(-.43,.57,dot(panelAxis,tissueNormal)));
              float hood=smoothstep(.22,.551,shut.a);
              float side=1.-clamp(dot(tissueNormal,isOrthographic?vec3(0.,0.,1.):normalize(vViewPosition)),0.,1.);
              float umbra=max(1.-smoothstep(.028,.28,diffuseColor.r),smoothstep(.0,.48,side));
              totalSpecular*=1.-hood*(.79+.196*umbra);
              totalSpecular*=(1.-.91*creaseContact)*(1.-.997*max(lidShadow,.52*closure));
              // A thin moist layer gives the highest local ridges a
              // narrower reflection than the rough tissue below them.
              if(wetLip>.002){
                vec3 lipEye=isOrthographic?vec3(0.,0.,1.):normalize(vViewPosition);
                vec3 lipR=reflect(-lipEye,normal);
                vec3 panel=normalize(directionalLights[0].direction+vec3(.0,.24,.195));
                float crest=pow(max(0.,dot(panel,lipR)),91.);
                float glimmer=smoothstep(.62,.96,labN.a)*smoothstep(.41,.9,normal.z);
                float softKey=dot(directionalLights[0].color,vec3(.22,.31,.06));
                totalSpecular+=directionalLights[0].color*(.33*glimmer*crest*wetLip);
                vec3 low=diffuseColor.rgb*min(.89,.37+.19*softKey);
                totalDiffuse+=max(vec3(0.),low-totalDiffuse)*.415*wetLip;
              }
              // A thick bed of fibres scatters the skin highlight.
              // Alpha in the packed data texture is exposed skin. RGB
              // maps (legacy or clean-shaven) have full skin response.
              #ifdef USE_ROUGHNESSMAP
                totalSpecular*=mix(.18,1.,texelRoughness.a);
              #endif
              vec3 outgoingLight = totalDiffuse*(1.-.045*wetLip) + foldAO*skinPanel(totalSpecular,wetLip)`)
          shader.fragmentShader='uniform vec4 namedSmile; uniform float closedSmile; uniform float speechLips[8]; uniform sampler2D labialColor; uniform sampler2D labialTangent; uniform vec2 labialEnabled; uniform vec4 labialWeights;\n'+shader.fragmentShader
        }else eyeShader(shader,{eyePose,lids,narrow,liningMap,tearCentre,measured:orbit.measured,curves:orbit.curves,irisRadius:{value:optics?.radius??5.93},irisFill:{value:optics?.fill??.16},
          panelProfile:{value:new T.Vector4(...(optics?.panel??[0,0,1,1]))},
          scleraProfile:{value:new T.Vector3(...(optics?.sclera??[1,.5,.5]))}})
      }
    }
    const edit=mat.onBeforeCompile
    const oral=['Teeth','Tongue','Mouth','Gingiva'].includes(mat.name)
    const transport=skin&&mesh.geometry.hasAttribute('_tissue')
    if(transport)mat.defines={...mat.defines,TISSUE_TRANSPORT:1}
    if(skin&&strainMap)mat.defines={...mat.defines,STRAIN_ATLAS:1}
    if(skin&&hasLower)mat.defines={...mat.defines,LOWER_RELIEF:1}
    if(skin&&cheekTurn)mat.defines={...mat.defines,CHEEK_TURN:1}
    if(skin&&hasTint)mat.defines={...mat.defines,BROW_TINT:1}
    if(skin&&hasUpper)mat.defines={...mat.defines,UPPER_RELIEF:1}
    if(skin&&orbitalMap)mat.defines={...mat.defines,ORBITAL_DETAIL:1}
    if(skin&&voice)mat.defines={...mat.defines,LABIAL_VOICE:1}
    if(skin&&eight)mat.defines={...mat.defines,LABIAL_EIGHT:1}
    if(skin&&grid)mat.defines={...mat.defines,LABIAL_GRID:1}
    if(skin&&optics?.contact)mat.defines={...mat.defines,LID_CONTACT:1}
    mat.customProgramCacheKey=()=>mat.name+'-v7'+(skin&&cheekTurn?'-roll':'')+(voice?'-voice':eight?'-eight':grid?'-six':'')+(skin&&orbitalMap?'-orbital':'')+(skin&&strainMap?'-strain':'')+(skin&&hasUpper?'-upper':'')+(skin&&hasLower?'-lower':'')+(skin&&hasTint?'-tint':'')
    mat.onBeforeCompile=(shader,renderer)=>{
      edit.call(mat,shader,renderer)
      if(transport){
        shader.uniforms.tissueMix=tissueMix
        shader.vertexShader='attribute vec4 _tissue; varying vec4 tissueTransport;\n'+shader.vertexShader
          .replace('#include <begin_vertex>','#include <begin_vertex>\n tissueTransport=_tissue;')
      }
      if(skin){
        Object.assign(shader.uniforms,{socketL,socketR})
        shader.vertexShader='uniform vec4 socketL,socketR; varying vec4 orbitOffset,orbitLocal; varying vec3 lateralHead;\n'+shader.vertexShader
          .replace('#include <morphtarget_vertex>',`#include <morphtarget_vertex>
            vec4 globe=position.x>0.?socketL:socketR;
            vec3 relative=(transformed-globe.xyz)/max(globe.w,1e-7);
            orbitLocal=globe.w>0.?vec4(relative,sign(position.x)):vec4(0.);
            #ifdef USE_SKINNING
              relative=mat3(skinMatrix)*relative;
              lateralHead=normalMatrix*mat3(skinMatrix)*vec3(1.,0.,0.);
            #else
              lateralHead=normalMatrix*vec3(1.,0.,0.);
            #endif
            orbitOffset=globe.w>0.?vec4(normalMatrix*relative,(transformed.x-globe.x)*sign(position.x)/globe.w):vec4(0.,0.,2.,0.);`)
        shader.fragmentShader='varying vec4 orbitOffset,orbitLocal; varying vec3 lateralHead;\n'+shader.fragmentShader
      }
      shader.uniforms.displayMode=debug
      shader.uniforms.depthCenter=depthCenter
      shader.fragmentShader=shader.fragmentShader.replace('#include <tonemapping_fragment>',skin||neck?grade.replace('gl_FragColor.rgb=graded;',`
        vec3 luma=vec3(.2126,.7152,.0722);
        float grey=dot(graded,luma);
        float shoulder=smoothstep(.15,.698,grey);
        // Keep part of the pre-film chromaticity as short wavelengths
        // brighten. Limit the correction in deep shadow and at wet glints.
        vec3 dye=incoming*(grey/max(.003,dot(incoming,luma)));
        vec3 hue=mix(grey+(graded-grey)*1.063,dye,.47*shoulder);
        gl_FragColor.rgb=clamp(hue,vec3(.0),vec3(1.));`):grade)
      if(skin||neck){
        shader.fragmentShader=shader.fragmentShader.replace('#include <shadowmap_pars_fragment>',softShadow)
          .replace('#include <normal_fragment_begin>','#include <normal_fragment_begin>\n tissueNormal=nonPerturbedNormal;')
      }
      if(mat.name==='Lashes'){
        shader.fragmentShader=shader.fragmentShader.replace('#include <transmission_fragment>',`
          totalSpecular=.173*totalSpecular/(1.+totalSpecular*3.);
          totalDiffuse=totalDiffuse*.63+diffuseColor.rgb*.24;`)
      }
      if(mat.name==='Lid margin'){
        shader.uniforms.lids=lids
        shader.uniforms.tearCentre=tearCentre
        shader.vertexShader='attribute float _wetline; varying float wetRing; varying mat3 rimBasis;\n'+shader.vertexShader.replace(
          '#include <skinnormal_vertex>','#include <skinnormal_vertex>\n wetRing=_wetline; rimBasis=normalMatrix*mat3(skinMatrix);')
        shader.fragmentShader=tearFilm+'uniform vec2 lids; varying float wetRing; varying mat3 rimBasis;\n'+shader.fragmentShader.replace('#include <transmission_fragment>',`
          vec3 V=(isOrthographic?vec3(0.,0.,1.):normalize(vViewPosition));
          vec3 L=normalize(directionalLights[0].direction+vec3(.05,.15,.46));
          vec3 R=reflect(-V,normal);
          float broad=pow(max(0.,dot(R,L)),13.);
          float rim=pow(max(0.,dot(R,L)),73.);
          float glaze=pow(max(0.,dot(R,directionalLights[1].direction)),23.);
          float edge=smoothstep(.22,.74,vColor.r);
          totalSpecular=.41*totalSpecular/(1.+totalSpecular*1.24);
          totalSpecular+=vec3(.92,.9,1.)*(broad*.086+rim*1.08+glaze*.211)*edge;
          totalDiffuse=totalDiffuse*.53+diffuseColor.rgb*vec3(.206,.153,.151);
          #ifdef USE_MAP
            vec2 socket=vec2(36.,-18.)*(vec2(fract(2.*vMapUv.x),vMapUv.y)-.5);
            float nasal=1.-smoothstep(-11.82,-8.35,socket.x+.139*socket.y);
            float blink=mix(lids.y,lids.x,step(.5,vMapUv.x));
            float light=smoothstep(-4.3,-1.05,socket.y);
            float lower=1.-smoothstep(-2.28,.71,socket.y);
            float outer=smoothstep(7.5,12.25,socket.x);
            float film=lower*(1.-nasal)*(.58+.42*edge)*(1.-outer);
            vec3 lining=texture2D(map,vMapUv).rgb;
            totalDiffuse=mix(totalDiffuse*.84,diffuseColor.rgb*(.721-.13*light),nasal);
            totalDiffuse=mix(totalDiffuse,lining*vec3(.894,.91,.915)+.016,film);
            totalDiffuse=mix(totalDiffuse,lining*vec3(.69,.49,.5),outer*.38);
            // Blend the inner return toward the colour of the conjunctiva.
            // At a shallow viewing angle more of this return is exposed.
            vec3 localView=normalize(transpose(rimBasis)*V);
            float across=localView.x*mix(-1.,1.,step(.5,vMapUv.x));
            float folded=smoothstep(2.,2.74,wetRing)*smoothstep(.11,.77,across);
            float orbital=1.-smoothstep(-11.25,-6.9,socket.x);
            float junction=(.29+.71*folded)*smoothstep(1.71,2.43,wetRing);
            float lineShadow=smoothstep(-.56,2.48,2.4-.026*socket.x*socket.x-socket.y);
            vec3 shell=vec3(.412,.314,.286)*(.52+.56*lineShadow);
            float tissue=smoothstep(-13.1,-8.7,socket.x+.31*socket.y);
            vec3 tear=mix(lining*(.76+.18*lineShadow),shell,.77*tissue+.20);
            totalDiffuse=mix(totalDiffuse,tear,orbital*junction);
            // At a turn the red tissue under the lid is exposed. Use
            // the measured lining as the local chromatic bounce.
            float exposed=smoothstep(.22,.80,abs(across));
            float depthFold=smoothstep(.09,1.98,wetRing);
            float corner=max(orbital,outer);
            vec3 junctionTint=lining*vec3(.72,.58,.52)+vec3(.025,.008,.006);
            totalDiffuse=mix(totalDiffuse,junctionTint,
                             exposed*depthFold*(.42+.43*corner)*(1.-.44*film));
            totalSpecular*=.26*(1.-outer);
            // A rounded tear meniscus moves with the two skin boundaries.
            // Integrate the narrow reflection across a display pixel.
            vec3 H=normalize(transpose(rimBasis)*(L+V));
            float ripple=.5*sin(socket.x*2.39+1.79*H.z)+.5*sin(socket.x*4.51-.72*H.x);
            float distanceToCrest=wetRing-1.42-.26*H.y-.083*ripple;
            float ww=.396+.57*fwidth(distanceToCrest);
            float ridge=exp(-pow(abs(distanceToCrest/ww),2.))*(.37/ww);
            float flux=clamp(directionalLights[0].color.r*.30,.065,1.);
            float lateral=H.x*mix(-1.,1.,step(.5,vMapUv.x));
            float window=socket.x+5.25-lateral*7.5;
            float arc=exp(-window*window*.052)+.085*exp(-socket.x*socket.x*.006);
            float facing=smoothstep(.15,.83,H.z);
            totalSpecular+=vec3(1.78,1.56,1.47)*ridge*flux*arc*film*facing*(.72+.54*ripple);
            float wound=smoothstep(1.45,2.77,wetRing)*film;
            totalDiffuse+=vec3(.068,.055,.055)*wound;
            totalSpecular+=film*(.031+.026*sin(5.3*socket.x))*(rim+glaze);
            totalSpecular+=tearReflection(socket,L,V,mix(-1.,1.,step(.5,vMapUv.x)))*nasal*flux;
            // Continuous meniscus from facing dermis to the scleral return.
            float lacrimal=1.-smoothstep(-9.,-5.8,socket.x);
            float medialGate=lacrimal*smoothstep(.06,.53,across);
            // The tear lake is cupped. At a turn, the narrow line at
            // the sclera widens toward the lower corner and tapers
            // beneath the upper margin. Move the crest with the lid.
            float exposedHeight=socket.y+.25*blink+.07*(socket.x+9.);
            float tearOpen=1.-smoothstep(-2.39,1.08,exposedHeight);
            float bridge=smoothstep(.05,.81,across)*tearOpen;
            float arcDepth=.32*smoothstep(.44,2.,wetRing)+.68*smoothstep(2.16-.17*bridge,2.69-.39*bridge,wetRing);
            float crestArea=smoothstep(-.18,3.98,2.9-.011*socket.x*socket.x-socket.y);
            vec3 liningRoot=lining*vec3(.225,.148,.142)+vec3(.014,.004,.004);
            vec3 scleraGlow=vec3(.168,.127,.104)*(.181+.72*crestArea)*(.79+.37*flux);
            scleraGlow+=vec3(.118,.101,.092)*bridge*bridge;
            liningRoot*=mix(.68,1.12,tearOpen);
            vec3 gradient=mix(liningRoot,scleraGlow,smoothstep(.10,.99,arcDepth));
            totalDiffuse=mix(totalDiffuse,gradient,medialGate);
            totalSpecular*=1.-.98*medialGate;
            float bead=exp(-pow(abs((wetRing-2.21+.047*ripple)/.126),2.));
            totalSpecular+=vec3(.122,.108,.094)*medialGate*bead*bridge*flux*(.54+.46*ripple);
            // The lower wet return loses the panel as it turns into
            // shadow under the globe. Keep the rounded specular crest.
            float returnAngle=smoothstep(.36,.925,across);
            float lidShadow=lower*returnAngle*(1.-medialGate);
            float endWall=smoothstep(1.05,2.38,wetRing);
            float diffuseArc=.68-.22*endWall+.13*ridge;
            vec3 liningBounce=lining*vec3(.69,.49,.468)*diffuseArc;
            totalDiffuse=mix(totalDiffuse,liningBounce,.72*lidShadow);
            totalSpecular*=1.-.73*lidShadow;
            totalSpecular*=(1.-.995*smoothstep(.13,.74,blink));
            totalDiffuse*=(1.-.68*smoothstep(.45,.945,blink));
          #else
            totalDiffuse*=vec3(1.,.86,.846);
          #endif`)
      }
      if(oral) {
        const enamel=mat.name==='Teeth', tongue=mat.name==='Tongue'
        const response=!mat.vertexColors?'0.0':mat.name==='Mouth'?'.16*vColor.r':enamel?'vColor.g':tongue?'vColor.r':'.92*vColor.r'
        const specular=enamel?'0.53':tongue?'0.39':mat.name==='Mouth'?'0.16':'0.47'
        const film=tongue?'.32':enamel?'1.':'.7'
        const moisture=tongue?`
              vec3 stain=texture2D(map,vMapUv).rgb;
              // Sample the raised papillae relative to nearby mucosa. Absolute
              // pigment is different for each subject and is a poor wetness cue.
              float meanR=texture2D(map,vMapUv,3.8).r;
              float deltaPigment=(stain.r-meanR)/(.18+meanR);
              float drop=smoothstep(.044,.183,deltaPigment);
              float films=smoothstep(.06,.232,vMapUv.x)*(1.-smoothstep(.78,.93,vMapUv.x));
              float forward=smoothstep(.225,.766,vMapUv.y);
              float groove=(vMapUv.x-.5-.006*sin(vMapUv.y*22.))/.021;
              float cleft=exp(-groove*groove)*(1.-smoothstep(.57,.846,vMapUv.y));
              vec3 high=normalize(directionalLights[0].direction+vec3(-.086,.81,-.44));
              float lobe=pow(max(0.,dot(R,high)),24.);
              float gloss=pow(max(0.,dot(R,high)),119.);
              float layer=smoothstep(.51,.88,normal.z)*smoothstep(.1,.49,normal.y);
              float surface=smoothstep(.19,.62,vMapUv.y)*(1.-smoothstep(.81,.928,vMapUv.y));
              float islands=smoothstep(.35,.68,vMapUv.y)*smoothstep(.043,.13,abs(vMapUv.x-.5));
              float wetness=surface*films*(.019+drop*drop*(.34+2.42*islands)+gloss*.198);
              vec3 reflected=directionalLights[0].color*wetness*(lobe+.042*layer)*aperture;
              totalSpecular=totalSpecular/(1.+totalSpecular*2.1)*(.73+drop*7.1)+reflected;
              totalDiffuse*=vec3(.956,1.157,1.223)*(.165+1.313*forward)*(1.-.67*cleft);`:''

        const spread=enamel?'1.0':tongue?'.38':'.85'
        const bounce=mat.name==='Mouth'?'vec3(.39,.22,.21)':tongue?'vec3(.225,.151,.166)':enamel?'vec3(.124,.087,.063)':'vec3(.24,.09,.089)'
        // A broad diffused panel with a slim bright edge. Rotate both with
        // the key. Dampen the unoccluded GGX highlight deep in the mouth.
        shader.uniforms.aperture=aperture
        shader.fragmentShader='uniform float aperture;\n'+shader.fragmentShader
          .replace('#include <transmission_fragment>',`
             vec3 R=reflect(-(isOrthographic?vec3(0.,0.,1.):normalize(vViewPosition)),normal);
             vec3 source=normalize(directionalLights[0].direction+vec3(0.,-.004,.71));
             vec3 delta=R-source;
             float beam=exp(-dot(delta*vec3(78.,169.,56.),delta));
             float soft=pow(max(0.,dot(R,source)),24.);
             float secondary=pow(max(0.,dot(R,directionalLights[1].direction)),75.);
             vec3 wet=directionalLights[0].color*(beam*.473+soft*.081)*${spread}
                       +directionalLights[1].color*secondary*.093;
             vec3 delta2=R-normalize(source+vec3(-.25,.148,.04));
             float edge=exp(-dot(delta2*vec3(270.,38.,53.),delta2));
             vec3 sheen=directionalLights[0].color*edge*.29*${film};
             vec3 spec=totalSpecular*${specular};
             totalSpecular=(spec/(1.+spec*2.75)+wet+sheen)*${response}*aperture;
             ${moisture}
             totalDiffuse=(totalDiffuse+diffuseColor.rgb*${bounce})*aperture;`)
      }
      if(skin||oral)applyOral(shader,trace,mat.name)
      const dt=skin?`
        if(displayMode==3) gl_FragColor.rgb=normalize(transpose(tbn)*normal)*.5+.5;
        if(displayMode==4){
          vec4 region=abs((a+b+c+d)*.25-vec4(.502))*4.3;
          #ifdef UPPER_RELIEF
            if(vNormalMapUv.y>=.58) region.r=0.;
            float eyeRegion=smoothstep(.046,.089,abs(vMapUv.x-.5))*smoothstep(.405,.466,vMapUv.y);
            float browRegion=1.-smoothstep(.371,.447,vMapUv.y);
            vec3 tint=vec3((1.-eyeRegion)*(1.-browRegion),eyeRegion,browRegion);
            region.rgb=max(region.rgb,tint*abs(upperPressure)*3.2);
          #endif
          region.a=max(region.a,abs(pressure-upperPressure)*3.2);
          gl_FragColor.rgb=vec3(.08,.1,.11)+vec3(1.,.34,.16)*region.r+
            vec3(.19,.9,.72)*region.g+vec3(.18,.51,1.)*region.b+vec3(.89,.46,1.)*region.a;
        }`:'if(displayMode==3)gl_FragColor.rgb=vec3(.5,.5,1.);if(displayMode==4)gl_FragColor.rgb=vec3(.065,.08,.09);'
      shader.fragmentShader='uniform int displayMode; uniform float depthCenter;\n'+shader.fragmentShader
        .replace('#include <colorspace_fragment>',`
          if(displayMode==1) gl_FragColor.rgb=diffuseColor.rgb;
          #include <colorspace_fragment>
          if(displayMode==2) gl_FragColor.rgb=normal*.5+.5;
          if(displayMode==5) gl_FragColor.rgb=vec3(.65,.87,.82);
          if(displayMode==6) gl_FragColor.rgb=vec3(.09+.9*(1.-smoothstep(-.055,.111,vViewPosition.z-depthCenter)));
          if(displayMode==7){
            vec3 clayN=normalize(nonPerturbedNormal);
            // Use the live rig directions while keeping the diagnostic
            // material independent of pigment and tangent-map detail.
            float key=max(0.,dot(clayN,directionalLights[0].direction));
            float fill=max(0.,dot(clayN,directionalLights[1].direction));
            float rim=pow(1.-clamp(clayN.z,0.,1.),3.);
            gl_FragColor.rgb=vec3(.97,.91,.84)*(.25+.68*key+.13*fill)+vec3(.18,.22,.26)*rim;
          }
          ${dt}
        `)
    }
  })
  function view(i){
    debug.value=i
    for(const [,mat] of cache)mat.wireframe=i===5
  }
  return {trace,orbit,cache,tissueMix,ocularFlex,namedSmile,closedSmile,speechLips,strainWeights,strainDetail,upperLeft,upperRight,holdLeft,holdRight,expression,scatter,reflection,foldResponse,lids,view,debug,aperture,eyePose,narrow,comparison,divider,depthCenter,labialEnabled,labialWeights}
}
