// Signed high-frequency luminance and tangent slopes around the eyelids.
// This chart has no pupil, eyelash or sclera data. All six patches share
// coordinates on the master UV so that the residual moves with the skin.
export const sampleOcular=`
  vec3 orbital=vec3(0.);
  #ifdef ORBITAL_DETAIL
    vec2 arcUV=(vMapUv-vec2(.305,.359))/vec2(.39,.642);
    vec2 arcDx=dFdx(arcUV),arcDy=dFdy(arcUV);
    vec2 extent=abs(arcUV*vec2(2.,6.)-1.);
    float inEye=1.-smoothstep(.936,.992,max(extent.x,extent.y));
    if(inEye>0. && enabled>.5){
      vec2 nextRow=vec2(0.,1./3.);
      vec3 rest=textureGrad(orbitalMap,arcUV,arcDx,arcDy).rgb;
      vec3 raise=textureGrad(orbitalMap,arcUV+nextRow,arcDx,arcDy).rgb;
      vec3 closed=textureGrad(orbitalMap,arcUV+nextRow*2.,arcDx,arcDy).rgb;
      float leftEye=step(.5,vMapUv.x);
      float contract=mix(ocularFlex.y,ocularFlex.x,leftEye);
      // The closed plate follows the moving tissue, including the
      // lower lid. A blink must never change pigment at the eyebrows.
      float shutBlend=smoothstep(.1,.94,blink)*smoothstep(.0,.37,closure);
      vec3 micro=mix(mix(rest,raise,smoothstep(.04,.79,contract)),closed,shutBlend);
      orbital=(micro-vec3(128./255.))*inEye;
      // The residual is measured in camera RGB codes. A small additive
      // adjustment to decoded intensity retains the underlying hue.
      vec3 apparent=sqrt(max(diffuseColor.rgb,vec3(.0005)));
      apparent=clamp(apparent+.316*orbital.r,vec3(.01),vec3(.998));
      diffuseColor.rgb=apparent*apparent;
    }
  #endif
`

