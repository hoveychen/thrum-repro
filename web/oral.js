// A head-space cross-section of the actual morphed lip ribbons. Sample the
// two contours after animation and before head/neck skinning. The light can
// move freely. An arbitrary camera still sees the same field on each surface.
import * as T from 'three'

export function oralProfile(data){
  if(!data)return null
  const rest=Float32Array.from(data.rest),pose=rest.slice(),line=new Float32Array(33*4)
  const frame=new T.Vector4(...data.originMeters,data.unit)
  const samples={value:line},origin={value:frame}
  const seal={value:new T.Vector3(...(data.contactContrast||[1,1,1]))}
  // The last part of the lip turns through almost ninety degrees.
  // Several points can share an x coordinate. Parameterize each turn
  // by arc length, separately on the upper and lower margins.
  const turns={value:new Float32Array(2*5*3)}
  const deltas=Object.entries(data.deltas)
  function follow(start,end,step,offset){
    let distance=0,j=start,previous=0
    for(let i=0;i<2;i++){
      const arc=i===0?4.5:12
      while(distance<arc&&j!==end){
        previous=distance
        distance+=Math.hypot(pose[j+step]-pose[j],pose[j+step+1]-pose[j+1],pose[j+step+2]-pose[j+2])
        j+=step
      }
      const t=T.MathUtils.clamp((arc-previous)/Math.max(.0001,distance-previous),0,1)
      const last=j===start?j:j-step
      for(let k=0;k<3;k++)turns.value[offset++]=T.MathUtils.lerp(pose[last+k],pose[j+k],t)
    }
  }
  function sample(x,i,n,axis){
    let j=i
    while(j+3<n&&pose[j+3]<x)j+=3
    if(j+3>=n)return pose[j+axis]
    const b=T.MathUtils.clamp((x-pose[j])/Math.max(.001,pose[j+3]-pose[j]),0,1)
    return pose[j+axis]+b*(pose[j+3+axis]-pose[j+axis])
  }
  const wide={value:0},articulated={value:0}
  function update(w){
    // Both vowels lift the same tissue under the arch. Follow its motion
    // through the hand-off, including the two early approaches. Lighting
    // must not jump to the exposed cheek colour on the spread vowel.
    const lifted=(w.__liningLead_A||0)+(w.__liningTurn_A||0)
    articulated.value=Math.min(1,(w.__lining_A||0)+(w.__lining_E||0)+lifted)
    wide.value=Math.min(1,(w.__lining_laugh||0)+(w.__lining_stretch||0))
    pose.set(rest)
    for(const [k,d] of deltas){
      const amount=w[k]||0
      if(amount)for(let i=0;i<pose.length;i++)pose[i]+=amount*d[i]
    }
    const split=data.split*3
    for(let side=0;side<2;side++){
      const start=side?split-3:0,bottom=side?pose.length-3:split
      const offset=15*side
      for(let k=0;k<3;k++)turns.value[offset+k]=pose[start+k]
      follow(start,side?0:split-3,side?-3:3,offset+3)
      follow(bottom,side?split:pose.length-3,side?-3:3,offset+9)
    }
    let area=0
    for(let i=0;i<33;i++){
      const x=(i-16)*2.5
      const u=sample(x,0,split,1),v=sample(x,split,pose.length,1)
      line[4*i]=u
      line[4*i+1]=v
      line[4*i+2]=.5*(sample(x,0,split,2)+sample(x,split,pose.length,2))
      line[4*i+3]=data.incisors[i]
      if(i>2&&i<30)area+=Math.max(0,u-v)*2.5
    }
    // A lip aperture transmits light even if the jaw control is at zero.
    // Use observed opening and apparent solid angle. A pursed mouth has
    // less area and a greater distance to the incisor than a smile.
    const gap=Math.max(0,line[64]-line[65])
    const narrow=1-T.MathUtils.smoothstep(area,115,498)
    const forward=T.MathUtils.smoothstep(line[66],1.6,6.)
    const radius=T.MathUtils.smoothstep(area,15,80)
    return (.69+.33*T.MathUtils.smoothstep(gap,.37,6.45))*(1-.34*narrow*forward)*(.21+.79*radius)
  }
  update({})
  const shade={value:new T.Vector4(...(data.lowerLight||[.605,.81]),data.coveredLight??.81,data.lowerOpen??.872)}
  const roll={value:new T.Vector4(...(data.tongueShade||[1.,1.,1.,1.]))}
  const blade={value:new T.Vector2(...(data.tongueLight||[.39,.45]))}
  const cleft={value:new T.Vector3(...(data.cleft||[0,1.24,.15]))}
  return {update,wide,articulated,samples,turns,origin,seal,shade,roll,blade,cleft,paired:{value:data.singleRowLight?1:0},key:{value:new T.Vector3(0,0,1)}}
}

const common=`
  varying vec3 vMouth;
  uniform vec4 rim[33];
  uniform vec3 lipTurn[10];
  uniform float wideLining,activeLining;
  uniform vec3 sealContrast;
  float arcDistance(vec3 a,vec3 b,vec3 p){
    vec3 e=b-a,v=p-a;
    return length(v-e*clamp(dot(e,v)/max(dot(e,e),.001),0.,1.));
  }
  vec3 rollDistance(vec3 p){
    int i=p.x<0.?0:5;
    vec3 c=lipTurn[i];
    float u=min(arcDistance(c,lipTurn[i+1],p),arcDistance(lipTurn[i+1],lipTurn[i+2],p));
    float l=min(arcDistance(c,lipTurn[i+3],p),arcDistance(lipTurn[i+3],lipTurn[i+4],p));
    return vec3(u,l,length(p-c));
  }
  uniform vec4 enamelLight;
  uniform float pairedLight;
  uniform vec2 tongueLight;
  uniform vec4 tongueShade;
  uniform vec3 dorsalLine;
  vec4 crossSection(float x){
    float f=clamp(x*.4+16.,0.,31.9999);
    int i=int(f);
    return mix(rim[i],rim[i+1],fract(f));
  }
  vec4 margins(){return crossSection(vMouth.x);}
`
export function applyOral(shader,data,name){
  if(!data)return
  shader.uniforms.enamelLight=data.shade
  shader.uniforms.pairedLight=data.paired
  shader.uniforms.tongueLight=data.blade
  shader.uniforms.tongueShade=data.roll
  shader.uniforms.dorsalLine=data.cleft
  shader.uniforms.rim=data.samples
  shader.uniforms.lipTurn=data.turns
  shader.uniforms.wideLining=data.wide
  shader.uniforms.activeLining=data.articulated
  shader.uniforms.sealContrast=data.seal
  shader.uniforms.mouthFrame=data.origin
  shader.vertexShader='varying vec3 vMouth; uniform vec4 mouthFrame;\n'+shader.vertexShader
    .replace('#include <morphtarget_vertex>','#include <morphtarget_vertex>\n vMouth=(transformed-mouthFrame.xyz)*mouthFrame.w;')
  const enamel=name==='Teeth',gum=name==='Gingiva'
  const headKey='varying vec3 mouthKey;\n'
  if(name!=='Skin'){
    shader.vertexShader=headKey+shader.vertexShader.replace('#include <skinnormal_vertex>',
      '#include <skinnormal_vertex>\n mouthKey=transpose(normalMatrix*mat3(skinMatrix))*mouthKeyView;')
    shader.vertexShader='uniform vec3 mouthKeyView;\n'+shader.vertexShader
    shader.uniforms.mouthKeyView=data.key
    shader.fragmentShader=headKey+shader.fragmentShader
  }
  const response=name==='Skin'?`
      if(abs(vMouth.x)<38.&&abs(vMouth.y)<36.&&vMouth.z>-34.){
        vec4 m=margins();
        float proximity=min(abs(m.x-vMouth.y),abs(m.y-vMouth.y));
        float lateral=smoothstep(15.,29.,abs(vMouth.x));
        float interior=1.-smoothstep(-2.2,2.4,vMouth.z-m.z);
        float limits=1.-smoothstep(25.,37.,abs(vMouth.x));
        limits*=smoothstep(-34.,-23.,vMouth.z)*(1.-smoothstep(29.,36.,abs(vMouth.y)));
        // Past the live commissure the sampled margins are held flat at the
        // end point. When the corners draw in (pucker) that extension would
        // shade bare cheek, so fade with distance beyond the current corner.
        float corner=abs(vMouth.x<0.?lipTurn[0].x:lipTurn[5].x);
        limits*=1.-smoothstep(4.,10.,abs(vMouth.x)-corner);
        float occlusion=(1.-smoothstep(.0,3.8,proximity))*interior*limits;
        vec3 lip=rollDistance(vMouth);
        float turn=1.-smoothstep(5.,12.,lip.z);
        float wet=1.-smoothstep(.24,2.77,min(lip.x,lip.y));
        occlusion=mix(occlusion,wet*.88,turn);
        outgoingLight*=mix(vec3(1.),vec3(.48,.27,.25),occlusion*(.51+.36*lateral));
        // A narrow aperture blocks a wide solid angle of the key on
        // both sides of the roll. Use continuous, moving wet margins.
        float extension=smoothstep(.35,4.,m.z);
        float crowded=1.-smoothstep(.0,9.,max(.0,m.x-m.y));
        float lowRoll=1.-smoothstep(-.28,.32,vMouth.y-.5*(m.x+m.y));
        float nearRoll=1.-smoothstep(.0,mix(2.48,4.52,lowRoll),proximity);
        float contact=limits*crowded*nearRoll*(.14+.86*extension)*
          (1.-smoothstep(1.78,4.8,vMouth.z-m.z));
        // The compressed flanks of a rounded vowel have near-contact
        // skin, which returns some light even with the key behind the lip.
        vec4 front=crossSection(0.);
        float rounded=smoothstep(.72,2.4,front.x-front.y)*smoothstep(3.,7.,front.z);
        float pressed=rounded*(1.-smoothstep(.2,1.3,m.x-m.y))*smoothstep(4.,12.,abs(vMouth.x));
        outgoingLight*=mix(vec3(1.),vec3(.35,.19,.174),contact*(1.-.49*pressed));
        // The narrow contact lies between two pigmented wet surfaces.
        // Return light across this gap before it opens to the dental arch.
        vec3 softContact=diffuseColor.rgb*vec3(.178,.113,.124);
        outgoingLight+=max(vec3(0.),softContact-.59*outgoingLight)*nearRoll*crowded*limits;
        // The inside of the upper roll receives light back from exposed
        // enamel. Screen the effect at the two sealed corners and in
        // vowels where the upper lip hides the incisal line.
        float exposedRim=smoothstep(1.7,7.1,m.x-m.w)*smoothstep(1.,8.,m.x-m.y);
        float cushion=(1.-smoothstep(.2,3.8,proximity))*limits*(1.-lowRoll);
        vec3 returnEnamel=vec3(.115,.052,.044)*(.74+.26*pairedLight);
        outgoingLight+=max(vec3(0.),returnEnamel-outgoingLight*.36)*cushion*exposedRim*.34;
        vec3 lipReturn=diffuseColor.rgb*vec3(.138,.07,.084);
        outgoingLight+=max(vec3(.0),lipReturn-outgoingLight*.34)*nearRoll*pressed*limits;
        // Light returned from the chin into the downward-facing lip roll.
        // Tied to the live lower margin so it follows mandibular travel.
        float below=m.y-vMouth.y;
        float roll=smoothstep(5.2,10.,below)*(1.-smoothstep(13.,20.,below));
        float skin=(1.-smoothstep(6.,21.,abs(vMouth.x)))*smoothstep(-14.,-4.,vMouth.z-m.z);
        vec3 returnLight=vec3(.256,.226,.216)*diffuseColor.rgb;
        outgoingLight+=max(vec3(0.),returnLight-outgoingLight*.63)*roll*skin*limits;
        // Wrap the moist seam into one recess. Let the shadow follow
        // the base of the lower lip even when it turns behind the cheek.
        float narrowRoll=(1.-smoothstep(.1,2.34,lip.y))*turn;
        float tissue=turn*wet*(.68+.32*lowRoll);
        outgoingLight*=vec3(1.)-vec3(.11,.29,.26)*tissue;
        outgoingLight+=vec3(.054,.012,.012)*narrowRoll*(1.-smoothstep(.08,.38,outgoingLight.r));
        // The narrow contact already contains shadow in the surface map.
        // Restore scattered light according to the observed contrast between
        // closed lips. Lose it as soon as the corresponding section opens.
        float u=abs(vMouth.x)/max(.1,sealContrast.z);
        float flank=smoothstep(.22,.62,u);
        float transmission=1.-mix(sealContrast.x,sealContrast.y,flank);
        // Convert the measured display ratio to a linear contribution,
        // accounting for the dark diffuse return already present.
        float gain=clamp((transmission*transmission-mix(.042,.073,flank))/.15,0.,1.56);
        float sealed=(1.-smoothstep(.21,1.81,m.x-m.y))*(1.-smoothstep(.38,2.24,proximity));
        float path=smoothstep(-6.,-2.,vMouth.z-m.z)*(1.-smoothstep(2.1,5.3,vMouth.z-m.z));
        float facing=clamp(dot(tissueNormal,directionalLights[0].direction),-.65,1.);
        float scatter=gain*sealed*path*limits*(.88+.34*facing)*(1.-smoothstep(.67,1.,u)*.63);
        outgoingLight+=max(vec3(0.),vec3(.07,.022,.024)-.35*outgoingLight)*scatter;
      }
  `:`
      vec4 m=margins();
      float width=max(.0,m.x-m.y);
      float depth=max(.0,m.z-vMouth.z);
      float d=min(m.x-vMouth.y,vMouth.y-m.y);
      float contact=smoothstep(-1.3,1.82+depth*.069,d);
      float opening=smoothstep(.35,6.8,width);
      float side=smoothstep(12.,31.,abs(vMouth.x));
      float throat=smoothstep(32.,74.,-vMouth.z);
      // Trace a soft key ray towards the moving lip section. The further
      // back a crown sits, the less of the panel can illuminate it. Use
      // before-skinning coordinates so the effect survives head turns.
      vec3 lamp=normalize(mouthKey);
      float travel=depth/max(.32,lamp.z);
      float xHit=vMouth.x+lamp.x*travel;
      vec4 gate=crossSection(xHit);
      float yHit=vMouth.y+lamp.y*travel;
      float clearance=min(gate.x-yHit,yHit-gate.y);
      float radius=1.3+.315*travel;
      float direct=smoothstep(-radius*1.6,radius*.81,clearance);
      direct*=smoothstep(-.13,.37,lamp.z)*(1.-smoothstep(27.,35.,abs(xHit)));
      float illum=(.44+.56*contact)*(.38+.62*opening);
      // A low-frequency interreflection path between the cheek, wet
      // occlusal tables and lip. Scale by key and opening, then lose the
      // return towards the pharynx and with large jaw separation.
      vec4 vent=crossSection(0.);
      float biteLight=1.-smoothstep(4.6,13.,vent.w-vent.y);
      float support=biteLight*smoothstep(3.,10.,vent.x-vent.y);
      float flux0=dot(directionalLights[0].color,vec3(.11,.12,.028));
      float sideLight=(.57+.43*smoothstep(-.4,.91,lamp.z))*min(1.2,flux0);
      float adjacent=smoothstep(9.,19.,abs(vMouth.x))*(1.-smoothstep(46.,89.,-vMouth.z));
      vec3 indirect=vec3(.047,.014,.011)*adjacent*support*sideLight;
      `+(enamel||gum?`
      // The exporter flips V. Both enamel and gingiva use the first
      // half of the exported texture for the immobile upper arch. Jaw
      // motion and overbite make the world-space height ambiguous.
      float upper=1.-step(.5,vMapUv.y);
      float toothShade=.65+.35*smoothstep(-.4,2.9,m.x-vMouth.y);
      float lowerOcclusion=smoothstep(.02,1.82,m.w-vMouth.y);
      float prox=mix(.59+.41*lowerOcclusion,toothShade,upper);
      float falloff=mix(1.,.51,side*side);
      outgoingLight*=vec3(1.05,1.,1.)*(.115+.885*illum*prox)*falloff;
      outgoingLight*=mix(.58+.42*direct,.46+.54*direct,side);
      outgoingLight+=diffuseColor.rgb*vec3(.102,.039,.023)*(.95-contact*.8);
      float openBite=smoothstep(2.9,10.5,m.w-m.y);
      float attenuation=mix(enamelLight.x,mix(enamelLight.y,enamelLight.w,.7),openBite);
      float shadow=clamp(pow(attenuation/.87,2.18),.232,1.22);
      float molarFalloff=1.-.62*smoothstep(9.,21.,abs(vMouth.x))*(1.-.53*openBite);
      vec3 lowerTint=mix(vec3(1.09,.93,.96),vec3(1.015,.989,.98),openBite);
      // When the upper lip hangs low it screens even the central enamel.
      // Compare exposed cutting edge height with the open-jaw photograph.
      vec4 front=crossSection(0.);
      float exposed=smoothstep(4.,8.,front.x-front.w);
      float revealed=max(0.,front.x-front.w);
      float hold=1.-smoothstep(2.45,7.,revealed);
      float tight=1.-smoothstep(1.05,4.,revealed);
      float film=mix(pow(enamelLight.z,2.38),1.,exposed);
      vec3 tint=mix(lowerTint*shadow*molarFalloff*mix(.58,1.08,openBite),vec3(1.,.992,.985)*film,upper);
      outgoingLight*=tint;
      // Preserve the softness of the lip shadow over the incisors.
      float squeezed=1.-smoothstep(3.,7.,front.w-front.y);
      float bounceLower=mix(.19,.56,1.-smoothstep(.59,.78,enamelLight.x));
      outgoingLight*=mix(1.+bounceLower*(1.-smoothstep(5.,9.,front.w-front.y)),1.-.34*tight,upper);
      outgoingLight*=1.+upper*hold*squeezed*.63;
      outgoingLight*=1.-upper*hold*(1.-squeezed)*.22;
      float behind=smoothstep(2.4,4.7,revealed)*(1.-smoothstep(5.4,7.8,revealed));
      float openShadow=smoothstep(6.5,12.,front.w-front.y);
      outgoingLight*=1.-.142*upper*behind*openShadow;
      outgoingLight*=mix(1.-hold*.78*smoothstep(7.,18.,abs(vMouth.x)),1.,upper);
      ${enamel?`
      // A thin layer of enamel transmits diffuse light around the incisal
      // bevel and returns warm light at proximal contacts. Keep this term
      // independent of the specular lobe and fade it under the lips.
      float angle=1.-clamp(normal.z,0.,1.);
      float join=1.-smoothstep(.15,.83,vColor.g);
      float transmission=(.018+.12*join+.115*angle)*(.7+.30*direct);
      float anterior=1.-smoothstep(12.,27.,abs(vMouth.x));
      vec3 warmth=mix(vec3(1.,.64,.52),vec3(1.,.89,.81),upper);
      outgoingLight+=warmth*transmission*illum*anterior*aperture*tint;
      // In an open jaw the biting table sees less of the key than
      // the exposed enamel. Keep a warm return from adjacent tissue and
      // lose intensity towards the back of the dental arcade.
      float posterior=smoothstep(12.,21.,abs(vMouth.x))*smoothstep(-2.,27.,depth);
      float seated=(1.-upper)*openBite*posterior;
      vec3 tissueBounce=vec3(.029,.008,.004)*diffuseColor.rgb;
      outgoingLight=mix(outgoingLight,outgoingLight*vec3(.66,.47,.42)+tissueBounce,seated);
      // Enamel is cooler at a thin incisal edge than on the body.
      // Increased light path through dentin warms the lateral crowns.
      float dentin=smoothstep(8.,20.,abs(vMouth.x));
      float shadeEdge=smoothstep(.7,3.8,vMouth.y-m.w);
      float shoulder=dentin*upper*(.55+.45*shadeEdge);
      outgoingLight*=mix(vec3(1.),vec3(.95,.854,.79),shoulder);
      float deepShade=1.-smoothstep(.012,.096,outgoingLight.r);
      outgoingLight+=indirect*deepShade*(.54+.46*smoothstep(-.34,.74,normal.z));
      // Optical path is shortest near the cutting edge. Retain the
      // artist's captured ridges, but let the film pick up a fine, cool
      // reflection before the exposed dentin rolls into the gingiva.
      float level=fract(vMapUv.y*4.);
      float cervical=1.-smoothstep(.046,.65,level);
      float worn=smoothstep(.74,.984,level);
      float rolloff=smoothstep(.78,.952,level)*(1.-smoothstep(.952,.993,level));
      float atlas=fract(vMapUv.x*8.);
      float proximal=smoothstep(.24,.49,abs(atlas-.5));
      float mouthShade=1.-smoothstep(.0,4.2,m.x-vMouth.y);
      float spread=smoothstep(8.,18.,abs(vMouth.x))*(1.-smoothstep(21.,26.,abs(vMouth.x)));
      float volume=.67+.33*upper;
      outgoingLight*=vec3(1.)-volume*(vec3(.081,.154,.211)*cervical+vec3(.209,.169,.103)*worn);
      outgoingLight*=1.-volume*(.071*proximal+.136*spread*(.26+.74*biteLight));
      outgoingLight*=1.-.185*upper*mouthShade;
      float paired=smoothstep(4.5,8.,vent.x-vent.w)*biteLight;
      outgoingLight*=1.-paired*mix(.204,.074,upper);
      // Diffused light reaches the near cusp in an open smile. Limit
      // the return to actual enamel and keep its last contact in shadow.
      float rearRim=smoothstep(18.,24.,abs(vMouth.x))*(1.-smoothstep(24.,32.,-vMouth.z));
      float cusp=smoothstep(.04,.19,vColor.g)*(1.-smoothstep(.26,.64,vColor.g));
      float litCusp=cusp*rearRim*upper*(.24+.76*aperture)*sideLight;
      outgoingLight+=vec3(.049,.031,.023)*litCusp;
      outgoingLight+=vec3(.069,.08,.094)*rolloff*prox*aperture*direct*upper*(1.-.86*side);
      // In an open jaw the lower occlusal planes reflect the upper lip
      // and the sky above the teeth. A transverse fissure separates the
      // two rounded cusps. Use each tooth's own UV island for the contact
      // and the live surface normal for the light on the biting plane.
      float rearTooth=smoothstep(2.16,4.35,vMapUv.x*8.);
      float exposedRow=(1.-upper)*rearTooth*smoothstep(4.,12.,vent.w-vent.y);
      vec3 localN=cross(dFdx(vMouth),dFdy(vMouth));
      localN*=inversesqrt(max(1.e-16,dot(localN,localN)));
      float facet=smoothstep(.04,.95,localN.y);
      float furrow=exp(-pow(abs(atlas-.5)*17.,2.))*smoothstep(4.,5.3,vMapUv.x*8.);
      float tooth=smoothstep(.48,.86,level)*(1.-.84*proximal)*(1.-.47*furrow);
      float relief=(.36+.64*facet)*tooth;
      float cover=smoothstep(-48.,-15.,vMouth.z);
      float returnKey=sideLight*(.73+.27*direct)*(.61+.39*cover);
      float ridge=exposedRow*returnKey*(.23+.77*illum)*aperture;
      // The gingival reflection warms the turning cusp. Keep the rear
      // occlusal planes in progressively deeper shadow instead of lighting
      // successive molars equally.
      float pathLight=.24+.76*smoothstep(-46.,-22.,vMouth.z);
      float rimLight=smoothstep(.43,.88,localN.y)*smoothstep(-.15,.88,localN.z);
      vec3 enamelHaze=vec3(.246,.161,.122)*pathLight*(.096+relief*relief+.438*rimLight);
      outgoingLight*=1.-exposedRow*(.087+.28*proximal+.23*furrow+.19*(1.-pathLight));
      outgoingLight+=ridge*enamelHaze;
      // The bright edge of the softbox stays narrow on wet enamel. A
      // secondary reflection follows the sky on the posterior ridges.
      vec3 highWindow=normalize(directionalLights[0].direction+vec3(-.06,.87,-.59));
      float flash=pow(max(0.,dot(R,highWindow)),67.);
      vec3 windowDelta=R-normalize(directionalLights[0].direction+vec3(.0,-.28,.236));
      float wetRim=exp(-dot(windowDelta*vec3(597.,29.,84.),windowDelta));
      float glaze=wetRim*illum*sideLight*aperture*(.33+.67*direct);
      outgoingLight+=vec3(.86,.91,1.)*(glaze*.69+1.86*flash*ridge*pathLight)*(.97-.52*proximal);
      // The medial face of a molar looks into the tongue and receives
      // almost no skylight. Retain the rounded enamel on the cheek side.
      float distal=smoothstep(4.35,6.58,vMapUv.x*8.);
      float buccal=smoothstep(-.57,.58,localN.x*sign(vMouth.x));
      float towardRoof=smoothstep(.04,.79,localN.y);
      float tipFace=smoothstep(.755,.968,level);
      float nearCusp=tipFace*(.43+.57*buccal)*(.33+.67*towardRoof);
      float pocketShade=distal*(1.-.49*nearCusp)*smoothstep(21.,41.,depth);
      outgoingLight*=vec3(1.)-vec3(.864,.918,.923)*exposedRow*pocketShade;
      float enamelArc=exposedRow*nearCusp*(1.-.9*distal);
      outgoingLight+=vec3(.164,.118,.089)*enamelArc*sideLight*illum*aperture;
      float faint=1.-smoothstep(2.,6.,m.x-m.w);
      outgoingLight*=1.-upper*faint*.49*smoothstep(6.5,17.,abs(vMouth.x));
      // The outside face of the lower incisors sits close to the moving
      // inner lip. Its return is redder than the upper frontal reflection.
      // Fitted captures already sample the cheek return at several gaps.
      // A single open-mouth observation needs the extra attenuation.
      float lowShade=pairedLight*(1.-upper)*openBite*(1.-smoothstep(8.,20.,abs(vMouth.x)));
      outgoingLight*=vec3(1.)-vec3(.087,.174,.091)*lowShade;
      // Return some transmitted light at the proximal shoulder, where
      // adjacent crowns screen the panel. Keep cutting edges translucent.
      float wall=upper*proximal*(1.-.67*worn)*illum*sideLight;
      outgoingLight+=vec3(.115,.073,.052)*wall*(1.-smoothstep(.15,.55,outgoingLight.r));
      // The cervical shoulder sits under soft tissue. Match the return
      // of the lip with a gradual transition into the cooler enamel.
      float margin=upper*(1.-smoothstep(.085,.43,level-.136*proximal))*aperture;
      float folded=1.-smoothstep(.25,3.8,m.x-vMouth.y);
      float returnStrength=margin*(.53+.47*folded);
      outgoingLight*=vec3(1.)-vec3(.19,.42,.49)*returnStrength;
      outgoingLight+=vec3(.076,.031,.023)*margin*prox*(1.-.78*side);
      // A soft cheek shadow follows the turning arch. Retain the local
      // normal response so adjoining posterior crowns remain distinct.
      float cheekWall=upper*smoothstep(15.,26.,abs(vMouth.x))*(1.-smoothstep(28.,49.,depth));
      float reflected=.46+.54*max(0.,dot(normal,normalize(vViewPosition)));
      outgoingLight*=mix(1.,reflected*(.86+.14*contact),cheekWall);
      outgoingLight+=vec3(.054,.039,.028)*cheekWall*illum*glaze;
      // Scattered light within the cap softens the transition into the
      // root. It is strongest behind the rim of a visibly open smile.
      float softBody=pairedLight*upper*exposed*aperture*(1.-smoothstep(18.,27.,abs(vMouth.x)));
      float softer=(1.-.56*worn)*(.54+.46*cervical)*(.52+.48*illum);
      outgoingLight+=diffuseColor.rgb*vec3(.24,.238,.214)*softBody*softer;
      float lateral=1.-upper;
      float lid=lateral*smoothstep(5.,14.,abs(vMouth.x))*openBite;
      outgoingLight*=vec3(1.)-vec3(.152,.224,.162)*lid;
      // Use the rounded buccal shoulder to catch a broad reflection.
      // Lose the narrow, hot crest farther down the arcade.
      float cheekTip=exposedRow*smoothstep(13.,20.,abs(vMouth.x));
      float smoothCusp=(.51+.49*reflected)*(1.-.54*distal);
      float hot=smoothstep(.04,.32,outgoingLight.r);
      outgoingLight*=1.-.29*cheekTip*hot;
      outgoingLight+=vec3(.067,.041,.039)*smoothCusp*cheekTip*sideLight*(1.-hot);
      `:''}
      ${gum?`
      float curve=1.-smoothstep(12.,23.,abs(vMouth.x));
      // A tooth root screens the attached gum, but the buccal surface
      // facing the cheek receives diffuse return through the commissure.
      float back=mix(.76,1.,curve)*smoothstep(-3.3,1.22,m.x-vMouth.y);
      float gumLight=mix(.25,1.19,back)*mix(.62,.67,openBite);
      // Attenuate exposed gingiva at the central cervical line. At the
      // cheek the softer bounce still comes from the adjacent enamel.
      outgoingLight*=vec3(2.28,3.36,3.39)*gumLight*(1.-.312*curve);
      float cheek=(1.-curve)*smoothstep(-49.,-24.,vMouth.z);
      float warm=cheek*(.48+.52*opening)*(.42+.58*contact)*(.88+.12*direct);
      outgoingLight+=diffuseColor.rgb*vec3(.58,.42,.4)*warm*(1.-smoothstep(.02,.16,outgoingLight.r));
      float ridge=1.-smoothstep(.082,.21,1.-fract(vMapUv.y*2.));
      float capLight=upper*ridge*illum*prox*aperture;
      outgoingLight+=diffuseColor.rgb*vec3(.223,.144,.139)*capLight;`:''}
      `:name==='Tongue'?`
      float cover=smoothstep(-1.2,1.8+depth*.126,m.w-vMouth.y);
      float center=1.-smoothstep(5.,17.,abs(vMouth.x));
      float roll=smoothstep(-54.,-24.,vMouth.z);
      float wrap=1.-smoothstep(11.5,19.,abs(vMouth.x));
      float shoulder=mix(wrap,.94,smoothstep(.52,.79,vMapUv.y));
      float shadow=(.24+.76*cover)*(.94+.06*center)*(.35+.65*roll)*(.51+.49*shoulder);
      float floorShade=smoothstep(-1.3,9.,vMouth.y-m.y);
      float tip=1.-smoothstep(20.,36.,-vMouth.z);
      float glint=1.-smoothstep(.15,2.1,d);
      float lift=1.-.39*floorShade-.112*tip*floorShade;
      outgoingLight*=mix(vec3(.082,.036,.034),vec3(1.08,1.11,1.19),shadow*illum*lift);
      float reveal=smoothstep(2.8,8.2,crossSection(0.).x-crossSection(0.).w);
      float local=mix(tongueLight.y,tongueLight.x,reveal);
      float shade=clamp(pow(local/.438,2.15),.30,1.24);
      outgoingLight*=mix(.67,1.,1.-center)*shade*(.58+.59*direct);
      // The dorsum rolls away before reaching the soft palate. Relate
      // the loss of light to the forward edge, including the lateral roll.
      float rear=1.-smoothstep(.43,.664,vMapUv.y);
      float sidewall=smoothstep(8.,18.5,abs(vMouth.x));
      float plane=smoothstep(.08,.47,normal.z);
      float body=(1.-.79*rear)*(1.-.47*sidewall)*(.51+.49*plane);
      outgoingLight*=vec3(.99,1.,1.)*body;
      // Soft interreflection from the floor and inner lip over the wet
      // blade. Recover a red bounce in the key shadow while retaining
      // occlusion at the tongue root and motion in the specular return.
      vec4 front=crossSection(0.);
      float openness=smoothstep(1.0,9.,front.w-front.y);
      float diffused=(.35+.65*illum)*(.55+.45*openness);
      float tissue=(.58+.42*body)*(.64+.36*shoulder)*(.51+.49*roll);
      float flux=dot(directionalLights[0].color,vec3(.11,.12,.028));
      float backLight=mix(.59,1.,smoothstep(-.4,.91,lamp.z));
      float energy=max(.28,flux)*backLight*(.52+.48*aperture);
      float softGain=clamp(mix(tongueLight.y,tongueLight.x,reveal)/.39,.68,1.24);
      softGain*=mix(.94,1.49,smoothstep(.35,.425,tongueLight.x));
      float litTip=smoothstep(.04,.65,vMapUv.y);
      float screened=smoothstep(.9,4.35,front.x-front.w);
      softGain*=mix(.53,1.22,screened);
      // Measure from the dorsal midline in local millimetres. Occlusion
      // follows the blade as it rolls forward, with the tip unshaded.
      float lx=vMouth.x-dorsalLine.x+.35*sin(vMapUv.y*11.);
      float radial=lx/max(.65,dorsalLine.y);
      float sulcus=exp(-radial*radial);
      float slope=1.-smoothstep(.59,.87,vMapUv.y);
      float raphe=1.-.18*sulcus;
      float height=clamp((vMouth.y-front.y)/max(1.,front.w-front.y),0.,1.);
      float gradient=(1.-.89*smoothstep(.44,1.,height))*(.59+.41*wrap);
      float layerLight=(.31+.84*litTip)*gradient*(.48+.52*cover);
      outgoingLight*=mix(.53,1.,gradient)*mix(.33,1.,screened);
      vec3 subsurface=vec3(.175,.051,.046)*diffused*tissue*energy*softGain*layerLight*raphe;
      float shadeMix=1.-.98*smoothstep(.018,.19,outgoingLight.r);
      outgoingLight+=subsurface*shadeMix*clamp(1.+.95*deltaPigment,.69,1.28);
      vec3 lens=normalize(lamp+vec3(0.,.21,.36));
      float sideCentre=vMouth.x-lens.x*11.;
      float flash=exp(-sideCentre*sideCentre*.038)*smoothstep(.38,.82,vMapUv.y);
      float halo=exp(-sideCentre*sideCentre*.009);
      float shine=(.13+1.74*flash+.12*halo)*smoothstep(.44,.8,vMapUv.y);
      outgoingLight+=vec3(1.,.893,.86)*drop*shine*energy*layerLight*raphe*illum*mix(.51,1.43,flash)*mix(.29,1.,screened);
      outgoingLight+=vec3(.009,.0026,.0023)*illum*(1.-glint);
      float line=sulcus*mix(.08,1.,smoothstep(.4,.83,height))*mix(.27,1.,slope);
      float arch=(abs(lx)-4.5)/3.35;
      float crest=exp(-arch*arch);
      float channel=clamp(.17+1.73*dorsalLine.z,.23,.71);
      outgoingLight*=vec3(.95+.036*crest)*(1.-.58*channel*line);
      outgoingLight+=vec3(.013,.0057,.0062)*crest*energy*diffused*smoothstep(.22,.58,height);
      // A low wet shelf of tissue follows the side of the tongue. The
      // brighter band is limited to the lateral roll in a wide-open mouth.
      float breadth=smoothstep(9.,17.,abs(vMouth.x))*(1.-smoothstep(20.,27.,abs(vMouth.x)));
      float lateralLight=breadth*smoothstep(3.,11.,front.w-front.y)*sideLight*aperture;
      float nearBlade=smoothstep(-50.,-22.,vMouth.z);
      vec3 sideTissue=mix(vec3(.073,.017,.016),vec3(.214,.073,.064),nearBlade);
      float curl=(.52+.48*gradient)*(.67+.33*plane);
      float textureGain=clamp(1.+1.73*deltaPigment,.42,1.65);
      outgoingLight+=sideTissue*lateralLight*(.48+.52*illum)*curl*textureGain;
      outgoingLight+=vec3(.162,.091,.094)*drop*lateralLight*curl;
      // Wet film on the lateral roll responds to the current source
      // and the small features of the tongue's own normal map.
      float rimFilm=pow(max(0.,dot(R,lens)),30.);
      float beads=clamp(.19+drop*2.35,.17,1.85);
      outgoingLight+=vec3(.4,.26,.23)*rimFilm*beads*curl*lateralLight;
      // The turned side of the blade returns into the recess under the
      // occlusal plane. The front rim remains illuminated.
      float rolloff=smoothstep(10.2,16.3,abs(vMouth.x))*(.47+.53*smoothstep(.03,.38,height));
      rolloff*=smoothstep(2.,11.,front.w-front.y)*(1.-smoothstep(-15.,-4.,vMouth.z));
      // Only a pair of luminance ratios comes from the photo. The
      // raised upper lip selects the open smile response. Follow the
      // key as it moves from one side of the blade to the other.
      vec2 falloff=mix(tongueShade.zw,tongueShade.xy,smoothstep(5.1,8.27,front.x-front.w));
      float hand=smoothstep(-.63,.63,sign(vMouth.x)*lamp.x);
      float slopeGain=mix(falloff.x,falloff.y,hand);
      float bodyLight=exp(-pow(abs(abs(vMouth.x)-8.8)*.21,2.));
      float relief=smoothstep(.15,.43,local)*bodyLight*hand;
      outgoingLight*=1.+.35*relief;
      float medium=smoothstep(.31,.41,local);
      float coreGain=mix(.872,1.,medium);
      outgoingLight*=mix(1.,coreGain,center*openness*screened);
      outgoingLight+=vec3(.033,.014,.013)*energy*gradient*(1.-sidewall)*screened*openness*layerLight*medium;
      float curve=mix(1.,slopeGain,rolloff);
      outgoingLight*=mix(1.,curve*curve,.878)+.027*rolloff;
      // The upper arch limits how much of the panel a raised tongue can
      // see. Use the same light radius as the soft lip shadow. A deep
      // point just behind the incisors gets less sky than the free tip.
      float reach=max(1.,-vMouth.z);
      float skyWindow=smoothstep(-1.3,1.3+.315*reach,min(m.w,m.x)-vMouth.y);
      float liftedFold=activeLining*openness;
      float within=1.-.42*sidewall;
      vec3 exposedBlade=mix(vec3(.115,.073,.067),vec3(1.),skyWindow*within);
      outgoingLight*=mix(vec3(1.),exposedBlade,liftedFold);
      outgoingLight+=vec3(.008,.002,.0016)*energy*(1.-skyWindow)*liftedFold;
      `:`
      float scattering=(.26+.74*contact)*(.22+.78*opening)*(.98-.41*throat);
      // The buccal lining and floor return a small amount of red light
      // between the teeth. Fall off close to the posterior wall.
      float floorShade=smoothstep(-38.,-17.,vMouth.z);
      float pocket=1.-smoothstep(16.,29.,abs(vMouth.x));
      vec3 bounce=vec3(.066,.015,.013)*(.35+.65*floorShade)*(.35+.65*pocket);
      outgoingLight=(outgoingLight*vec3(1.04,.91,.94)+bounce)*scattering;
      float reflected=opening*smoothstep(-1.6,6.,d)*pocket;
      outgoingLight+=vec3(.025,.0031,.0032)*reflected;
      // Light reflected by the lip is rapidly lost behind the tongue.
      // Depth is measured from the moving lip section in model mm.
      float rear=smoothstep(36.,84.,depth);
      outgoingLight*=mix(1.,.179,rear);
      outgoingLight+=indirect*(.65+.35*pocket);
      float canal=smoothstep(11.,18.,abs(vMouth.x))*(1.-smoothstep(20.,29.,abs(vMouth.x)));
      float flank=canal*smoothstep(4.,12.,vent.w-vent.y)*opening*sideLight;
      float vertical=smoothstep(-1.,8.,vent.w-vMouth.y);
      float angle=smoothstep(11.,23.,abs(vMouth.x));
      outgoingLight+=vec3(.034,.009,.008)*flank*aperture*(.39+.61*contact)*(.19+.81*vertical);
      outgoingLight+=vec3(.055,.014,.013)*sideLight*angle*contact*opening*aperture*(1.-.78*rear);
      // Reflect the key in the damp inner lining in front of the molars.
      float film=pow(max(0.,dot(normal,normalize(lamp+normalize(vViewPosition)))),8.);
      outgoingLight+=vec3(.041,.032,.029)*film*angle*opening*sideLight*(1.-rear)*aperture;
      `)
  if(name==='Skin'){
    shader.fragmentShader=shader.fragmentShader.replace('vec3 outgoingLight = totalDiffuse',`
      if(abs(vMouth.x)<38.&&abs(vMouth.y)<36.&&vMouth.z>-34.){
        vec4 wet=margins();
        float edge=min(abs(wet.x-vMouth.y),abs(wet.y-vMouth.y));
        float corner=smoothstep(8.,18.,abs(vMouth.x))*(1.-smoothstep(27.,38.,abs(vMouth.x)));
        float inner=1.-smoothstep(.15,4.8,edge);
        float contact=1.-smoothstep(.3,4.,wet.x-wet.y);
        float wetShadow=(.11+.89*corner)*inner*(.69+.31*contact);
        vec3 arc=rollDistance(vMouth);
        float proximity=1.-smoothstep(.2,3.5,min(arc.x,arc.y));
        wetShadow=mix(wetShadow,.60*proximity,1.-smoothstep(4.,13.,arc.z));
        foldAO*=1.-.79*wetShadow;
      }
      vec3 outgoingLight = totalDiffuse`)
  }
  const shadeCorners=name==='Skin'?'':`
      // The commissure screens the posterior teeth and attached gum.
      // Measure the angular width of the moving lip section from each
      // surface. A residual warm bounce remains at the corner of the mouth.
      float path=max(.0,-vMouth.z-vent.z*.22);
      float sideDepth=smoothstep(14.,25.,abs(vMouth.x));
      float rearArc=smoothstep(12.,32.,path);
      float narrow=1.-smoothstep(.068,.58,width/max(1.,path));
      float cheekCover=sideDepth*rearArc*(.29+.71*narrow);
      // Occluded enamel still receives shallow internal scatter from
      // the adjacent crown. The wet lining is much more absorptive.
      float absorb=${enamel?'mix(.19,.727,max(smoothstep(.16,.56,vColor.g),smoothstep(23.9,31.8,path)))*(.66+.34*biteLight)':gum?'.721':'.528'};
      float transmitted=1.-absorb*cheekCover;
      outgoingLight*=mix(vec3(1.),vec3(1.,.92,.887),cheekCover)*transmitted;
      // Warm diffuse interreflection between cheek and teeth at the sides.
      // Scale with the projected aperture, dropping to zero in a seal.
      float windowArea=smoothstep(.22,8.,vent.x-vent.y)*smoothstep(.12,3.8,width);
      float bouncePath=windowArea*sideLight*sideDepth*(1.-.89*smoothstep(34.,68.,depth));
      float liftRim=1.-smoothstep(.033,.23,outgoingLight.r);
      outgoingLight+=vec3(.058,.017,.013)*bouncePath*liftRim;
      vec3 arc=rollDistance(vMouth);
      float proximity=1.-smoothstep(.75,7.,min(arc.x,arc.y));
      vec3 anchor=lipTurn[vMouth.x<0.?0:5];
      float behindLip=smoothstep(-5.,7.,anchor.z-vMouth.z);
      float returnWall=1.-smoothstep(5.,16.,arc.z);
      float recess=returnWall*(.32+.51*proximity+.17*behindLip);
      ${enamel||gum?`
        // The narrow rear opening admits less sky than the front
        // despite a nearby point at the same transverse coordinate.
        float inset=behindLip*smoothstep(14.,21.,abs(vMouth.x))*(1.-smoothstep(8.,22.,arc.z));
        float block=max(recess,.54*inset);
        float wallDistance=1.-smoothstep(.9,4.7,min(arc.x,arc.y));
        float keyReturn=block*(.13+.41*wallDistance);
        outgoingLight*=vec3(1.)-vec3(.48,.69,.74)*keyReturn;
        outgoingLight+=vec3(.043,.021,.014)*block*windowArea*(1.-smoothstep(.035,.18,outgoingLight.r));
        float frontShadow=1.-smoothstep(.24,2.38,m.x-vMouth.y);
        float lit=smoothstep(.64,.8,enamelLight.z);
        ${enamel?`
          // A warm shoulder and a soft, rounded highlight on the
          // biting edge keep the last lit crown legible in the return.
          float distalLight=1.-smoothstep(24.,38.,-vMouth.z);
          float glintStrength=upper*sideLight*illum*aperture*distalLight;
          float catchLight=smoothstep(.23,.82,dot(normal,normalize(vViewPosition)));
          float crest=pow(catchLight,4.)*smoothstep(.10,.51,level);
          outgoingLight+=vec3(.06,.046,.039)*glintStrength*crest*side;
          // A wet gum line shadows the narrow upper shoulder and
          // scatters the key onto the exposed body of the crown.
          float neck=upper*cervical*frontShadow;
          outgoingLight*=vec3(1.)-vec3(.08,.15,.16)*neck;
          outgoingLight+=diffuseColor.rgb*vec3(.089,.078,.073)*glintStrength*lit;
          outgoingLight*=vec3(1.)-vec3(.12,.19,.16)*lowShade*smoothstep(4.,8.,abs(vMouth.x));
        `:`
          float edgeWarmth=side*upper*illum*aperture*(1.-smoothstep(19.,34.,-vMouth.z));
          outgoingLight+=diffuseColor.rgb*vec3(.154,.116,.111)*edgeWarmth;
          outgoingLight*=vec3(1.)-vec3(.08,.18,.16)*frontShadow;
          float canine=smoothstep(5.,12.,abs(vMouth.x))*(1.-smoothstep(15.,26.,abs(vMouth.x)));
          float key=clamp(1.64*sideLight,.2,1.3);
          float cervicalLight=pow(max(.0,dot(normal,normalize(normalize(vViewPosition)+directionalLights[0].direction))),26.)*key;
          outgoingLight*=vec3(1.)-vec3(.258,.372,.345)*canine*upper;
          // Keep the soft contact and interreflection sensitive to the
          // measured gum pigmentation, including in the shade of the lip.
          float dyed=1.-smoothstep(.049,.178,diffuseColor.g/max(.006,vColor.g));
          float upperBand=(1.-smoothstep(12.,23.,abs(vMouth.x)))*upper;
          outgoingLight*=vec3(1.)-vec3(.414,.449,.467)*dyed*upperBand;
          outgoingLight+=vec3(.175,.137,.13)*cervicalLight*capLight*sideLight;
        `}
      `:`
        outgoingLight+=vec3(.053,.014,.015)*recess*opening*sideLight;
      `}
      // Crowns at the same transverse position can be on opposite
      // sides of the lip return. Trace the wet corner in head space.
      float beyond=vMouth.z-anchor.z;
      float distalEdge=smoothstep(12.,20.,abs(vMouth.x))*(1.-smoothstep(8.,18.,arc.z));
      float deepTurn=distalEdge*(1.-smoothstep(-1.1,3.5,beyond))*(1.-.24*support);
      float incident=dot(outgoingLight,vec3(.23,.66,.11));
      outgoingLight*=vec3(1.)-vec3(.58,.68,.69)*deepTurn*smoothstep(.014,.054,incident);
      vec3 farBounce=vec3(.031,.012,.009)*min(aperture,1.)*sideLight;
      outgoingLight+=max(vec3(0.),farBounce-.43*outgoingLight)*deepTurn;
      ${enamel?`
        float streak=smoothstep(.12,.72,level)*pow(max(0.,dot(normal,normalize(lamp+normalize(vViewPosition)))),18.);
        float window=exposedRow*smoothstep(17.,30.,depth)*(1.-smoothstep(28.,49.,depth));
        float cap=smoothstep(.49,.85,level)*(.39+.61*reflected);
        outgoingLight*=1.-window*(.42+.4*proximal-.44*cap);
        outgoingLight+=vec3(.25,.22,.21)*window*streak*sideLight*illum*aperture;
        float rimLit=distalEdge*smoothstep(.25,4.5,beyond)*(1.-smoothstep(6.,10.,beyond));
        outgoingLight+=vec3(.102,.079,.063)*rimLit*sideLight*(.3+.7*illum)*upper*(.3+.7*biteLight);
      `:''}
      ${name==='Mouth'?`
      // The soft tissue under the lip faces into the oral cavity. Most
      // direct light is intercepted by the wet margin or the teeth.
      float wallGap=min(arc.x,arc.y);
      float sideWall=smoothstep(6.,14.,abs(vMouth.x))*(1.-smoothstep(19.,33.,arc.z));
      float grazing=smoothstep(.15,.83,abs(lamp.x));
      float along=smoothstep(.0,7.,wallGap);
      // The short wall behind a stretched corner sits in the light
      // scattered from the cheek. Wide soft illumination here, little
      // specular return, and deeper shade below the upper roll.
      float rise=anchor.y-vMouth.y;
      float through=smoothstep(-5.,5.,rise);
      float angular=smoothstep(.15,.83,sign(vMouth.x)*lamp.x);
      float scatter=(.044+.65*angular+.58*grazing)*(.74+.26*through);
      scatter*=.33+.36*along+.46*smoothstep(-2.,8.,beyond);
      float energy=min(1.6,.72+.45*flux0);
      vec3 bounced=diffuseColor.rgb*vec3(1.,1.02,1.05)*scatter*energy;
      bounced+=min(vec3(.16,.064,.053),outgoingLight)*(.043+.094*angular);
      float fade=1.-smoothstep(8.,15.,-beyond);
      outgoingLight=mix(outgoingLight,bounced,sideWall*smoothstep(6.,16.,vent.x-vent.y)*fade);
      float root=sideDepth*smoothstep(20.,51.,depth)*smoothstep(6.,12.,vent.w-vent.y);
      vec3 ambient=vec3(.023,.007,.006)*root*sideLight*(.32+.68*through)*(.43+.57*abs(normal.x));
      outgoingLight+=ambient;
      // In an open smile the molars shelter the fold under the corner.
      // Let the lower lip return light into the exposed part of the fold.
      float crest=clamp(m.w,vent.w,vent.w+3.9);
      float plane=smoothstep(-1.9,5.3,crest-vMouth.y);
      float escape=smoothstep(1.7,13.,beyond+.55*rise);
      float innerTone=.106+.44*plane*escape+.17*plane+.16*escape;
      float diffuseFace=clamp(dot(normal,directionalLights[0].direction),-.36,1.);
      float exposed=.71+.40*diffuseFace;
      float farEnd=1.-smoothstep(8.,20.,arc.z);
      float fold=wideLining*sideWall*farEnd;
      float softness=1.-smoothstep(.15,3.8,arc.y);
      vec3 wallLight=outgoingLight*vec3(1.,.96,.97)*innerTone*exposed;
      wallLight+=vec3(.056,.013,.012)*softness*(.17+.83*plane)*sideLight;
      outgoingLight=mix(outgoingLight,wallLight,fold);
      // In an open vowel the buccal wall is shaded by both dental
      // arches. Light reaches the roll by scattering from the lower lip.
      float mouthSide=activeLining*sideWall*(1.-smoothstep(10.,21.,arc.z));
      float liningScale=.105+.125*smoothstep(-3.,9.,beyond)+.11*angular;
      float liningLevel=.18+.82*smoothstep(-4.,5.,rise);
      vec3 liningGlow=vec3(.012,.0027,.0019)*(.28+.72*liningLevel)*(.31+.69*softness)*(.54+sideLight)*(.6+.8*angular);
      outgoingLight=mix(outgoingLight,outgoingLight*liningScale+liningGlow,mouthSide);
      // The lower roll reflects a little of the same panel onto the
      // lining. Keep the narrow wet crease in contact shadow.
      float belowEdge=smoothstep(-1.6,6.,crest-vMouth.y);
      float scatterInside=(.003+.023*belowEdge)*sideLight*smoothstep(.35,2.1,wallGap);
      outgoingLight+=vec3(1.,.254,.216)*scatterInside*mouthSide*(.64+.36*angular);
      // The opposite cheek can be seen behind the teeth in a turn.
      // It receives very little light, even when its normal faces the key.
      float backWall=smoothstep(29.,55.,-vMouth.z);
      float nearBite=smoothstep(-3.5,5.,vent.w-vMouth.y);
      float spill=.215+.36*nearBite+.062*direct;
      outgoingLight*=mix(1.,spill,backWall);
      outgoingLight+=vec3(.009,.0015,.0011)*backWall*sideLight*opening;
      `:''}
      `
  shader.fragmentShader=common+shader.fragmentShader
    .replace('#include <opaque_fragment>',response+shadeCorners+'\n#include <opaque_fragment>')
}
