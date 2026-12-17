// Upper and lower shadows follow the projected, fitted skin contours.
// One sample every two model mm on each eye, ordered medial to lateral.
export function lidProfile(data){
  const curves={value:new Float32Array(13*4)},measured={value:!!(data?.Left?.neutral&&data?.Right?.neutral)}
  function update(w){
    if(!measured.value)return
    for(const [side,index] of [['Left',0],['Right',2]]){
      const samples=data[side]
      const influence=k=>w['__lid_'+k+side]??w['__lid_'+k]??0
      const entries=Object.entries(samples).filter(([k])=>influence(k)>0)
      const other=Math.max(0,1-entries.reduce((s,[k])=>s+influence(k),0))
      const sq=((w['eyeSquint'+side]||0)-.89*(w['eyeWide'+side]||0))*other
      for(let j=0;j<2;j++)for(let i=0;i<13;i++){
        const origin=samples.neutral[j][i]
        let current=origin+(j===0?-1.35:1.04)*sq
        for(const [k,v] of entries)current+=(v[j][i]-origin)*influence(k)
        curves.value[i*4+index+j]=current
      }
    }
  }
  update({})
  return {curves,measured,update}
}

// The local eye basis follows its deformation joint. Surface positions and
// optical path lengths below are millimetres in the template's native space.
const basis=`
  varying mat3 globeBasis;
  varying float eyeSide;
`
const iris=`
  vec2 units=vec2(33.57143,-31.42857);
  vec2 irisPos=(vMapUv-.5)*units;
  float limbus=length(irisPos);
  vec3 ray=transpose(globeBasis)*(isOrthographic?vec3(0.,0.,1.):normalize(vViewPosition));
  vec2 xy=irisPos/8.2;
  vec3 domeN=normalize(vec3(xy,sqrt(max(.002,1.-dot(xy,xy)))));
  vec3 inside=refract(-ray,domeN,.744);
  float mask=1.-smoothstep(irisRadius-.48,irisRadius+.82,limbus);
  // A shallow lens and recessed iris reveal the stroma as the camera orbits.
  float depth=2.74*(1.-smoothstep(1.7,7.85,limbus));
  vec2 pupil=irisPos+depth*inside.xy/max(.43,-inside.z);
  // A finite limbal transition avoids the knife-edge cut of a flat disc
  // at profile. Taper refraction smoothly into the curved sclera.
  float viewSlant=1.-smoothstep(.056,.87,ray.z);
  vec2 bent=irisPos+mix(.69,.46,viewSlant)*(pupil-irisPos);
  vec2 aim=normalize(ray.xy+vec2(.0001));
  float arcView=1.-smoothstep(.025,.69,abs(ray.z));
  float lateral=max(0.,dot(aim,irisPos));
  float rimBend=arcView*.76*smoothstep(1.59,6.41,lateral);
  bent-=(viewSlant*.53*smoothstep(3.,6.5,limbus)+rimBend)*aim;
  float spread=max(mask,viewSlant*(1.-smoothstep(irisRadius+.33+arcView*.72,irisRadius+2.15+arcView*.71,limbus)));
  vec2 sampleUv=mix(vMapUv,.5+bent/units,spread);
  mask=1.-smoothstep(irisRadius-.48,irisRadius+1.,length((sampleUv-.5)*units));
  if(displayMode==1)sampleUv=vMapUv;
  vec4 pigment=texture2D(map,sampleUv);
  diffuseColor*=pigment;
`
// Express the tear surface in the same local millimetres on both sides
// of the join. A small roll and its secondary crease break up the reflection.
export const tearFilm=`
  uniform vec4 tearCentre;
  vec3 tearReflection(vec2 st,vec3 key,vec3 view,float signX){
    // Registered tear lake in each moving socket. Reflect a broad panel
    // off a curved film with two small changes of slope at the duct.
    vec2 center=mix(tearCentre.xy,tearCentre.zw,step(0.,signX));
    vec3 H=normalize(key+view);
    vec2 loc=st-center;
    loc.x-=.62*H.x*signX;
    loc.y-=.53*(H.y-.2);
    loc.y+=.16*loc.x;
    float w=.142+.38*min(1.,fwidth(loc.y));
    float crest=loc.y+.097*sin(loc.x*5.61+signX*.64)-.139*loc.x*loc.x;
    float arc=exp(-pow(abs(crest/w),2.)-loc.x*loc.x*1.22)*(.22/w);
    vec2 a=loc+vec2(.31,.072),b=loc-vec2(.34,.134);
    a.y+=.64*a.x;
    b.y-=.81*b.x;
    float lobes=exp(-dot(a*a,vec2(34.,89.)))+.86*exp(-dot(b*b,vec2(38.,65.)));
    float facing=smoothstep(.22,.94,H.z);
    return vec3(1.,.945,1.065)*facing*(.84*arc+1.36*lobes);
  }
`
const glint=`
    vec3 surface=normal;
    vec3 N=normalize(mix(surface,globeBasis*domeN,mask*.73));
    vec3 V=(isOrthographic?vec3(0.,0.,1.):normalize(vViewPosition));
    vec3 reflection=reflect(-V,N);
    vec3 L=normalize(directionalLights[0].direction+vec3(.058,.093,.37));
    vec3 secondary=normalize(directionalLights[1].direction);
    vec3 upper=vec3(0.,1.,0.);
    vec3 along=normalize(cross(upper,L));
    vec3 across=cross(L,along);
    vec2 windowPos=vec2(dot(reflection,along),dot(reflection,across));
    // The full extent estimator includes eyelid scatter. Keep the bright
    // emitting area inside it, with a softer skirt at portrait distance.
    float sideLight=dot(globeBasis[0],L);
    float handed=smoothstep(-.19,.19,sideLight)*2.-1.;
    vec2 calibrated=windowPos-panelProfile.xy*vec2(handed,1.)*.212;
    vec2 disc=(calibrated+vec2(.012,.015))*vec2(4.98,5.75)/panelProfile.zw;
    // The soft box has rounded, foreshortened corners in the tear film.
    disc.x+=.24*handed*disc.y+.127*disc.x*disc.y;
    disc.y+=.084*disc.x*disc.x;
    vec2 square=disc*disc;
    float radius=sqrt(length(square))+.024*sin(2.1*disc.y-3.*disc.x)+.012*sin(6.*disc.x);
    float aa=.081+clamp(.66*fwidth(radius),.025,.61);
    float key=(1.-smoothstep(1.-aa,1.+aa,radius))*smoothstep(.62,.95,dot(reflection,L));
    float spark=pow(max(0.,dot(reflection,L)),54.);
    vec3 fill=normalize(secondary+vec3(.10,.14,.67));
    vec2 panel=vec2(dot(reflection,normalize(cross(upper,fill)))*4.38,(reflection.y-fill.y)*5.04);
    panel.y+=.24*panel.x;
    float secondaryRadius=mix(length(panel),max(abs(panel.x),abs(panel.y)),.57);
    float bounce=(1.-smoothstep(.64-aa*.63,1.21+aa*.82,secondaryRadius))*smoothstep(.84,.99,dot(reflection,fill));
    bounce*=.026+.81*smoothstep(.01,.35,irisFill);
    vec3 sky=vec3(.29,.41,.53)*smoothstep(.0,.8,reflection.y);
    // Lid contact shadows stay put when the cornea follows a moving target.
    vec2 offset=eyeSide>0.?eyePose.xy:eyePose.zw;
    vec2 socket=irisPos+offset*sqrt(max(0.,.1796e3-limbus*limbus));
    socket.x*=eyeSide;
    float shut=eyeSide>0.?lids.x:lids.y;
    float squeeze=eyeSide>0.?narrow.x:narrow.y;
    float top=mix(3.54-.038*pow(abs(socket.x+.9),2.),-3.1,shut)-squeeze*1.21;
    float bottom=mix(-4.22+.018*pow(abs(socket.x),2.),-3.1,shut)+squeeze*1.09;
    if(measured){
      float a=clamp(socket.x*.5+6.,.001,11.999);
      vec4 pair=mix(curves[int(a)],curves[int(a)+1],fract(a));
      vec2 m=eyeSide>0.?pair.xy:pair.zw;
      float seam=-3.2+.008*socket.x*socket.x;
      top=mix(m.x,seam,shut);
      bottom=mix(m.y,seam,shut);
    }
    float above=top-socket.y;
    float below=socket.y-bottom;
    float cover=smoothstep(-.14,4.82,above)*smoothstep(-1.35,.96,below);
    float sides=1.-smoothstep(7.5,14.4,abs(socket.x));
    float temporal=smoothstep(4.2,10.36,socket.x);
    float medial=1.-smoothstep(-8.87,-5.7,socket.x);
    float occlusion=(.185+.815*cover)*(.58+.42*sides)*(1.-.29*temporal);
    float inner=1.-smoothstep(-12.15,-7.12,socket.x);
    float lining=(1.-smoothstep(.23,1.99,below))*(1.-mask);
    // Upper lashes interrupt part of the reflected source. The shadow
    // remains tied to the lid and vanishes on the inferior hemisphere.
    float spacing=socket.x*14.+.9*sin(socket.x*6.7);
    float stripes=sin(spacing+above*.8)+.39*sin(13.*socket.x);
    float strokes=smoothstep(-.3,.44,stripes)*(1.-smoothstep(.73,1.68,fwidth(socket.x)*11.));
    float fiber=(1.-smoothstep(1.11,3.35+.51*sin(7.*socket.x),above))*(.13+.84*strokes);
    float sourceGate=1.-.86*fiber*smoothstep(-.32,.42,disc.y);
    float edge=pow(1.-clamp(dot(N,V),0.,1.),4.);
    float irisLight=dot(normalize(irisPos+.01),normalize((transpose(globeBasis)*L).xy+vec2(.001)));
    vec3 innerGlow=vec3(1.-.24*irisLight*mask);
    float wet=clamp(.52+.54*cover+.22*edge,0.,1.);
    totalDiffuse*=vec3(.77,.803,.851)*innerGlow*occlusion*mix(1.191,.659,mask);
    totalDiffuse*=1.-vec3(.012,.28,.24)*max(inner,.53*lining);
    totalDiffuse+=vec3(.029,.014,.013)*inner*(1.-mask);
    // Warm vessels beneath the thin conjunctiva meet a thicker wedge
    // of tissue in the inner corner. The falloff follows the socket in
    // millimetres rather than rotating with the pupil.
    float nasal=(1.-smoothstep(-11.97,-7.41,socket.x+.126*socket.y))*(1.-mask);
    float softened=(.88+.12*sides)*mix(.83,1.,smoothstep(.18,2.4,above));
    totalDiffuse*=mix(softened,.97,mask);
    vec3 caruncle=vec3(.124,.044,.036)*(.51+.63*cover);
    totalDiffuse+=vec3(.119,.112,.104)*medial*(1.-mask)*smoothstep(.0,2.4,above);
    #ifdef LACRIMAL
      vec2 uv=vec2(.25+.5*step(.0,eyeSide)+socket.x/72.,.5-socket.y/18.);
      vec3 margin=texture2D(liningMap,uv).rgb;
      caruncle=mix(caruncle,margin*(.57+.38*cover),.96);
    #endif
    totalDiffuse=mix(totalDiffuse,caruncle,nasal);
    // The thin conjunctiva transmits part of the panel through the
    // exposed sclera. Pool brightness and redness across both eyes,
    // keeping directionality a function of the moving light.
    float lit=smoothstep(-.54,.56,sideLight*eyeSide*clamp(socket.x*.126,-1.,1.));
    float exposure=smoothstep(.03,2.4,above)*smoothstep(-.84,.99,below);
    float direction=mix(.34,1.17,scleraProfile.z);
    float quadrant=mix(.74,1.09,scleraProfile.x)+direction*(lit-.46);
    quadrant+=(.51+.27*lit)*medial-(.14+.15*scleraProfile.y)*temporal;
    vec3 tint=mix(vec3(.86,1.07,1.14),vec3(1.13,.91,.89),scleraProfile.y);
    tint*=mix(vec3(1.114,.932,.908),vec3(.864,1.032,1.044),lit);
    float gate=(1.-mask)*(1.-nasal)*exposure;
    vec3 scatter=vec3(.028,.023,.021)*gate*(.67+.78*lit);
    totalDiffuse*=mix(vec3(1.),tint*quadrant*scleraProfile.x,gate);
    // Faint red branches cross the translucent conjunctiva. Restore
    // local colour variation that would otherwise be lost in the bounce.
    float vein=max(0.,pigment.r-pigment.g-.064);
    totalDiffuse*=1.-vec3(.15,1.04,.98)*gate*min(.32,vein);
    totalDiffuse+=scatter+vec3(.019,.016,.014)*pow(1.-cover,2.)*(1.-mask)*sides;
    // The conjunctiva reflects a muted red at the temporal junction.
    float fold=smoothstep(8.6,12.7,socket.x+.26*socket.y);
    totalDiffuse+=vec3(.073,.033,.031)*fold*(.5+.62*cover);
    float limbalBand=1.-smoothstep(.02,1.17,abs(limbus-irisRadius));
    totalDiffuse+=vec3(.027,.016,.013)*limbalBand*occlusion*(1.-.75*arcView);
    float skyPanel=pow(max(0.,dot(reflection,normalize(secondary+vec3(.11,.23,.15)))),39.);
    float keyFlux=clamp(sqrt(directionalLights[0].color.r*.22),.28,1.18);
    float fillFlux=clamp(sqrt(directionalLights[1].color.b*3.1),.26,1.);
    float frame=(1.-smoothstep(.25,1.4,fwidth(disc.x)))*smoothstep(.12,1.,key);
    // Reflected lashes interrupt just the upper edge of the source.
    // Fan their directions and fade them below a pixel of coverage.
    float angle=disc.x*(1.-.5*disc.y)+(.4*handed-.132*eyeSide)*disc.y;
    float stroke=8.1*angle+.54*sin(4.05*angle)+.91*sin(1.15*socket.x);
    float streak=sin(stroke)+.34*sin(2.2*stroke+.5);
    float lengthMask=smoothstep(-.07,.42,disc.y+.24*sin(9.7*disc.x+.66*eyeSide));
    float split=1.-frame*lengthMask*(1.-smoothstep(.107,.84,abs(streak)))*.97;
    // Resolve the edge of a reflected window only when it spans multiple
    // display pixels, so a moving eye never carries a fixed white disk.
    float frameAA=.045+.54*fwidth(disc.x);
    float upright=abs(disc.x+.26*handed-.096*disc.y);
    float divider=1.-.84*frame*(1.-smoothstep(.068-frameAA,.068+frameAA,upright));
    float power=.39+1.23*smoothstep(-.81,.27,disc.y+.17*handed*disc.x);
    vec3 coating=(key*power*split*divider+spark*.056)*vec3(.88,.961,1.14)*keyFlux;
    float bevel=smoothstep(-.32,.54,panel.y);
    coating+=(bounce*vec3(.211,.23,.26)*(1.-bevel*.65)+skyPanel*vec3(.052,.055,.073))*fillFlux;
    // At grazing angles the edge panel reflects across the iris.
    // Its half vector belongs to the lighting rig and both eyes share
    // the same source. The iris rotates independently behind the film.
    #if NUM_DIR_LIGHTS > 2
      vec3 spill=normalize(secondary+.70*directionalLights[2].direction-.125*upper);
    #else
      vec3 spill=secondary;
    #endif
    vec3 acrossFill=normalize(cross(upper,spill));
    vec2 sideDisc=vec2(dot(reflection,acrossFill),dot(reflection,cross(spill,acrossFill)))*vec2(3.57,5.24)/panelProfile.zw;
    sideDisc.x-=.19*sideDisc.y-.124*sideDisc.x*sideDisc.y;
    sideDisc.y+=.13*sideDisc.x*sideDisc.x;
    float sideRadius=mix(length(sideDisc),max(abs(sideDisc.x),abs(sideDisc.y)),.23);
    float border=.175+clamp(.65*fwidth(sideRadius),0.,.78);
    float rimPanel=(1.-smoothstep(.88-border,.88+border,sideRadius))*smoothstep(.80,.98,dot(reflection,spill));
    float offAxis=smoothstep(.15,.55,abs(ray.x))*(1.-smoothstep(.86,.99,abs(ray.x)));
    float lashGate=1.-.86*fiber*smoothstep(-.4,.33,sideDisc.y);
    float curve=sideDisc.x*(1.-.38*sideDisc.y)+(.37*handed-.115*eyeSide)*sideDisc.y;
    float comb=8.6*curve+.56*sin(3.77*curve)+.67*sin(.95*socket.x);
    float cutoff=smoothstep(-.23,.1,sideDisc.y+.21*cos(10.3*sideDisc.x+eyeSide));
    float bars=1.-smoothstep(.067,.81,abs(sin(comb)+.31*sin(1.7*comb+.4)));
    float gap=1.-cutoff*bars*(1.-smoothstep(.21,1.05,fwidth(sideDisc.x)))*.90;
    coating+=gap*rimPanel*vec3(.258,.311,.405)*offAxis*lashGate*fillFlux;
    vec3 floorLight=vec3(.011,.013,.015)*mix(.64,1.07,max(0.,reflection.y))*mask;
    totalSpecular=(totalSpecular*.041+coating*sourceGate+(.035+.23*edge)*sky+floorLight)*wet;
    totalSpecular+=vec3(.78,.89,1.)*pow(max(0.,dot(reflection,normalize(L+vec3(.18,.05,.22)))),33.)*nasal;
    // The thin film rises at the moving lower margin. Use a filtered
    // lobe near grazing incidence to avoid a hard white line.
    float width=.148+.57*fwidth(below);
    float wave=.033*sin(socket.x*1.83)+.013*sin(socket.x*4.33);
    float line=(below-.281-wave)/width;
    float meniscus=exp(-line*line)*.135/width*smoothstep(.7,2.1,above);
    float reflector=dot(normalize(globeBasis*vec3(irisPos.x*.048,.245,1.)),normalize(L+V));
    float patches=.58+.24*cos(socket.x*2.7)+.18*sin(socket.x*5.34);
    totalSpecular+=vec3(.91,.967,1.)*meniscus*(.009+.49*pow(max(0.,reflector),123.))*(1.-.8*mask)*keyFlux*patches;
    totalSpecular+=smoothstep(8.56,10.05,-socket.x)*tearReflection(socket,L,V,eyeSide)*keyFlux;
    float under=1.-smoothstep(-.16,2.13,above);
    float edgeLight=1.-smoothstep(.52,3.54,below);
    totalDiffuse*=1.-(1.-mask)*edgeLight*vec3(.102,.176,.153);
    totalDiffuse*=1.-under*(.49+.26*fiber);
    totalSpecular*=1.-under*.41;
    float arc=clamp(.65+.45*cos(socket.x*.28+.73*dot(V,along)),.0,1.);
    totalSpecular+=vec3(.134,.122,.125)*meniscus*(.067+.92*patches*patches)*keyFlux*arc;
    // Increase film reflectance toward grazing incidence along the
    // exposed corneal edge. Keep the angular tint of the nearby tissue.
    float grazes=1.-smoothstep(.0,.63,dot(surface,V));
    float haze=mix(.004,.031,grazes)*smoothstep(.04,.86,viewSlant);
    haze*=1.-.72*mask;
    // A broad fill through the iris comes from the stroma, not a grey film.
    totalDiffuse+=mask*arcView*pigment.rgb*(.052+.231*cover);
    float ambient=smoothstep(-.43,2.4,above)*smoothstep(-1.11,1.5,below);
    totalSpecular+=haze*vec3(.967,1.,1.012)*(.31+.69*ambient)*(.82+.18*keyFlux);
    totalDiffuse+=vec3(.036,.024,.021)*cover*temporal*(1.-mask);
    // At a shallow angle the caruncle shades the sclera close to
    // the iris. The exposed vertical sliver sees little direct light.
    float foldShadow=smoothstep(.23,.605,ray.x*eyeSide)*(1.-smoothstep(-7.3,-4.15,socket.x));
    float innerShade=foldShadow*(1.-mask);
    float tissueLight=smoothstep(-.32,4.14,above);
    vec3 foldBounce=vec3(.125,.082,.068)*(.38+.55*tissueLight)*(.78+.36*keyFlux);
    totalDiffuse=mix(totalDiffuse,foldBounce,innerShade);
    totalSpecular*=1.-.96*innerShade;
    // With foreshortening the exposed conjunctiva lies in the shadow
    // of the receding upper lid. The outer corner is warmer and darker
    // as the aperture narrows. Preserve a clear limbus.
    float turn=ray.x*eyeSide;
    float turned=smoothstep(.22,.69,turn)*(1.-smoothstep(.88,.996,turn));
    float closing=1.-smoothstep(3.5,8.5,top-bottom);
    float tucked=turned*smoothstep(4.33,8.01,socket.x)*(1.-mask)*(.49+.45*closing);
    vec3 reflectedSkin=vec3(.062,.031,.029)*(.48+.62*cover)*(.78+.36*keyFlux);
    totalDiffuse=mix(totalDiffuse,reflectedSkin,tucked);
    totalSpecular*=1.-.69*tucked;
    float deep=smoothstep(.21,.69,-turn)*(1.-mask)*smoothstep(3.5,9.,-socket.x);
    totalDiffuse*=1.-deep*vec3(.44,.54,.56);
    totalSpecular*=1.-deep*.47;
    totalDiffuse+=offAxis*mask*pigment.rgb*(.121+.54*cover);
    // The compressed visible sliver along the tangent is shaded by
    // both the front of the lid and the peripheral seal of the globe.
    float tangentSide=smoothstep(.35,.68,-turn)*smoothstep(3.71,7.58,socket.x);
    float tangentShade=tangentSide*smoothstep(.0,.68,grazes)*(1.-.52*mask);
    totalDiffuse*=1.-vec3(.709,.758,.772)*tangentShade;
    totalSpecular*=1.-.68*tangentShade;
    totalSpecular*=1.-.95*smoothstep(.55,.95,shut);
    totalDiffuse*=1.-.67*smoothstep(.66,.95,shut);
`

export function eyeShader(shader,state){
  Object.assign(shader.uniforms,state)
  shader.vertexShader=basis+shader.vertexShader
    .replace('#include <skinnormal_vertex>',`#include <skinnormal_vertex>
      globeBasis=normalMatrix*mat3(skinMatrix);
      eyeSide=sign(position.x);`)
  const film=state.liningMap?.value?'#define LACRIMAL\n uniform sampler2D liningMap;\n':''
  shader.fragmentShader=film+basis+tearFilm+'uniform float irisRadius; uniform float irisFill; uniform vec4 panelProfile; uniform vec3 scleraProfile; uniform vec4 eyePose; uniform vec2 lids; uniform vec2 narrow; uniform bool measured; uniform vec4 curves[13];\n'+shader.fragmentShader
    .replace('#include <map_fragment>',iris)
    .replace('#include <transmission_fragment>',glint)
}
