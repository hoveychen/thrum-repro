// Public weights are ARKit channels. Derived shapes are never additional sliders.
// The offline solve and the runtime use the same poses and interpolation.
const clamp=x=>Math.min(1,Math.max(0,x))
function pair(name,x,y=x){return {[name+'Left']:x,[name+'Right']:y}}
const smile=(s,u,c,j,e,l=0)=>({...pair('mouthSmile',s,s*.973),...pair('mouthUpperUp',u,u*.978),
  ...pair('cheekSquint',c,c*.954),...pair('eyeSquint',e),...pair('mouthLowerDown',l,l*.964),
  ...pair('mouthDimple',s*.105,s*.084),jawOpen:j})
const talk=(jaw,spread,up,down,round,press=0,roll=0)=>({
  jawOpen:jaw,...pair('mouthStretch',spread),...pair('mouthUpperUp',up),
  ...pair('mouthLowerDown',down),mouthFunnel:round*.784,mouthPucker:round*1.05,
  mouthShrugLower:Math.min(.59,1.15*jaw+.36*round),...pair('mouthPress',press),
  mouthRollLower:roll,mouthClose:press*.019+round*.14})
export const studyPoses={
  neutral:{},closedSmile:{...smile(.279,.02,.146,.008,.042),mouthClose:.24,...pair('mouthPress',.093)},
  gentle:smile(.567,.274,.25,.109,.081,.075),
  full:smile(.923,.482,.49,.204,.18,.145),
  laugh:{...smile(.98,.674,.76,.53,.42,.725),...pair('noseSneer',.139)},
  stretch:{...smile(.979,.651,.296,.566,.034,.807),...pair('mouthStretch',.111),
    browInnerUp:.95,...pair('browOuterUp',.905,.876),...pair('eyeWide',.313)},
  parted:{jawOpen:.105,...pair('mouthUpperUp',.117)},
  jaw:{jawOpen:.934,...pair('mouthUpperUp',.268),...pair('mouthLowerDown',.311)},
  pucker:{mouthPucker:.92,mouthFunnel:.211,mouthClose:.342,...pair('mouthPress',.202)},
  surprise:{jawOpen:.497,browInnerUp:.91,...pair('browOuterUp',.921),...pair('eyeWide',.674),mouthFunnel:.316},
  anger:{...pair('browDown',.94,.91),browInnerUp:.18,...pair('mouthFrown',.73,.69),
    ...pair('mouthPress',.33),...pair('noseSneer',.255),...pair('eyeSquint',.446,.415),mouthShrugLower:.33},
  compress:{...pair('browDown',1),...pair('cheekSquint',.66),...pair('mouthPress',.49),
    ...pair('noseSneer',.77,.74),...pair('eyeBlink',1),mouthShrugLower:.36,mouthRollLower:.11},
  A:talk(.487,0,.34,.18*.72,.051),E:talk(.201,.69*.88,.265,.225*.72,0),
  O:talk(.353,0,.035,.01*.72,.65),U:talk(.207,0,.015,0,.792),
  F:talk(.12,.08*.88,.32,0,0,.03,.26),M:talk(.03,0,0,0,0,.7),blink:pair('eyeBlink',1)
}
export function mixPose(a,b,t){
  const out={}
  for(const key of new Set([...Object.keys(a),...Object.keys(b)]))
    out[key]=(a[key]||0)*(1-t)+(b[key]||0)*t
  return out
}
export function smilePose(q,expressive=true){
  // The lips close first. Cheeks stay engaged while the jaw settles.
  const stops=expressive?[0,.271,.592,1]:[0,.336,.681,1]
  const targets=['neutral','closedSmile','gentle','full']
  const i=q>stops[2]?2:q>stops[1]?1:0
  return mixPose(studyPoses[targets[i]],studyPoses[targets[i+1]],clamp((q-stops[i])/(stops[i+1]-stops[i])))
}
const spreadIndex=4,spreadScale=.93
const features=w=>{
  const mean=k=>((w[k+'Left']||0)+(w[k+'Right']||0))*.5
  // A measured smile uses a slight bias to the left. Only its bilateral
  // component belongs to the symmetric trajectory. The excess is a local
  // pull on one corner and cannot subtract lip height on the other side.
  const smile=Math.min(w.mouthSmileLeft||0,(w.mouthSmileRight||0)/.973)*.9865
  return [smile*1.33,(w.jawOpen||0)*1.47,mean('mouthUpperUp')*.74,
    mean('mouthLowerDown')*.61,mean('mouthStretch')*spreadScale,(w.mouthPucker||0)*.91,
    (w.mouthFunnel||0)*.6,mean('mouthPress')*.77,(w.mouthRollLower||0)*1.15,
    mean('mouthFrown')*.7,mean('noseSneer')*.58,
    (w.mouthClose||0)*.54,mean('cheekSquint')*.41,mean('eyeWide')*.53]
}
const bank=Object.entries(studyPoses).filter(([k])=>k!=='blink').map(([key,w])=>[key,features(w)])
const lidPoses=['closedSmile','gentle','full','laugh','stretch','anger','surprise']
const lidControls=['eyeSquintLeft','eyeWideLeft','eyeSquintRight','eyeWideRight']
export const correctiveNames=bank.slice(1).map(([k])=>'__'+k)
  .concat(lidPoses.flatMap(k=>['','Left','Right'].map(side=>'__lid_'+k+side)),lidControls.map(k=>'__seal_'+k),['__squeezeLeft','__squeezeRight'])
  .concat(['jaw','hinge','laugh','stretch','A','E'].flatMap(key=>['__lining_'+key,'__liningArc_'+key]),
    '__liningEnd_A','__liningLead_A','__liningTurn_A','__liningEase_A','__blade_E','__bladeArc_E',
    '__buccal_gentle','__buccal_full')
// A radial fit reproduces endpoints but can slide past the target on a
// slow stroke. Interpolate the measured paths in public control space.
// The inverse-distance partition blends ambiguous projections continuously.
const paths=(()=>{
  const pairs=keys=>keys.flatMap((a,i)=>keys.slice(i+1).map(b=>[a,b]))
  const speech=['A','E','O','U','F','M']
  const links=[...bank.slice(1).map(([k])=>['neutral',k]),...pairs(speech)]
  // A very small opening is sensitive to competing corrections at the
  // same point on the lips. Follow the measured roll through the release
  // of a pucker or a broad expression into a rounded vowel.
  for(const [k] of bank.slice(1))if(!speech.includes(k))links.push([k,'U'])
  links.push(['closedSmile','gentle'],['gentle','full'],['full','laugh'],['full','A'],['full','stretch'],['laugh','stretch'])
  // Keep the lip seal while changing expression. The two measured ends
  // already meet, but blending through unrelated residuals can break contact.
  const contactPaths=pairs(['closedSmile','pucker','anger','compress','M'])
  const sealedEnd=links.length+contactPaths.length
  // Follow the measured roll when releasing into a wider aperture.
  contactPaths.push(['pucker','O'],['laugh','jaw'],['stretch','jaw'],['stretch','A'],['stretch','pucker'])
  return links.concat(contactPaths).map(([prior,key],index)=>{
    const p=features(studyPoses[prior])
    const d=features(studyPoses[key]).map((x,j)=>x-p[j])
    const n=d.reduce((s,x)=>s+x*x,0)
    const path={prior,key,p,d,n,contact:index>=links.length}
    if(!path.contact||index>=sealedEnd)return path
    // A soft closure lies in the triangle between neutral and the two
    // studies. Project perpendicular to their edge to recover total effort
    // independently of the mix (the edge itself has effort one).
    const along=p.reduce((s,x,i)=>s+x*d[i],0)/n
    const h=p.map((x,i)=>x-along*d[i])
    const den=h.reduce((s,x)=>s+x*x,0)
    return den>1e-12?{...path,axis:h.map(x=>x/den),along}:path
  })
})()
// On release from a broad smile the corners have to stay outboard of the
// upper molars until the jaw has passed them. Estimate progress without
// stretch, since stretch is also the output of this constraint.
const jawReleases=paths.filter(path=>path.contact&&path.key==='jaw')
function holdCorners(w,a){
  if(!(w.mouthSmileLeft&&w.mouthSmileRight))return w
  for(const {prior,p,d} of jawReleases){
    const start=studyPoses[prior].jawOpen
    const u=((w.jawOpen||0)-start)/(studyPoses.jaw.jawOpen-start)
    if(u<=0||u>=1)continue
    let dist=0
    for(let i=0;i<d.length;i++)if(i!==spreadIndex)dist+=(a[i]-p[i]-u*d[i])**2
    // The two releases converge at the open jaw. Taper their support
    // towards it so neither can pick up the other's starting lip width.
    const radius=.12*Math.min(4*u,1-u)
    if(dist>=radius*radius)continue
    const strength=(1-dist/(radius*radius))**2
    const spread=.35*4*u*(1-u)
    const floor=spread*strength
    const base=(p[spreadIndex]+u*d[spreadIndex])/spreadScale
    const left=Math.max(floor,w.mouthStretchLeft||0)
    const right=Math.max(floor,w.mouthStretchRight||0)
    // Match the original study path. Only spread beyond the clearance
    // stroke is additional acting. Resolving the result again is a no-op.
    a[spreadIndex]=spreadScale*((left+right)*.5-strength*Math.max(0,spread-base))
    return {...w,mouthStretchLeft:left,mouthStretchRight:right}
  }
  return w
}
function pathWeights(a){
  const arc={release:0,weight:0}
  let best=Infinity,sum=0,norm=0
  for(const x of a)norm+=x*x
  if(norm<1e-14)return arc
  const support=Math.min(.26,.65*Math.sqrt(norm))
  for(const {prior,key,p,d,n,contact,axis,along} of paths){
    let u=0,dist=0,amount=1
    for(let i=0;i<d.length;i++)u+=(a[i]-p[i])*d[i]
    u/=n
    if(axis){
      amount=0
      for(let i=0;i<d.length;i++)amount+=a[i]*axis[i]
      amount=clamp(amount)
      u+=(1-amount)*along
    }
    u=Math.min(amount,clamp(u))
    for(let i=0;i<d.length;i++)dist+=(a[i]-amount*p[i]-u*d[i])**2
    // Narrow the extra paths near their endpoints so neighbouring motions
    // (especially smile release and speech) retain their own interpolation.
    const radius2=contact?Math.min(support*support,n*(.35*Math.min(u,amount-u))**2):support*support
    if(!radius2||dist>radius2)continue
    const err=dist/radius2
    best=Math.min(err,best)
    const w=((1-err)/(err+1.e-9))**2
    sum+=w
    // Off the closed triangle (e.g. an uneven press), the symmetric
    // correction can drive one lip through the other. Fade just the fitted
    // residual with distance, leaving both independent controls intact.
    const fit=axis&&dist>1e-14?w*(1-Math.sqrt(dist)/support):w
    arc[prior]=(arc[prior]||0)+(amount-u)*fit
    arc[key]=(arc[key]||0)+u*fit
    if(prior==='closedSmile'&&key==='gentle')arc.release+=4*u*(1-u)*w
  }
  if(!sum)return arc
  for(const k in arc)arc[k]/=sum
  const r=clamp((Math.sqrt(best)-.17)/.83)
  arc.weight=1-r*r*(3-2*r)
  return arc
}
// A forceful closure recruits the elevator of the lower lid. A wink
// or a cheek lift alone has no authority over the measured contact arc.
export function squeeze(w,side){
  const closed=clamp(w['eyeBlink'+side]||0)
  const brow=clamp(w['browDown'+side]||0)
  const cheek=clamp(w['cheekSquint'+side]||0)
  const nose=clamp(w['noseSneer'+side]||0)
  const effort=clamp(w.__compress||0)
  return closed*(effort+(1-effort)*Math.max(brow,clamp(.65*nose+.54*cheek)))
}
export function resolvePoses(w){
  const a=features(w)
  w=holdCorners(w,a)
  const out={...w}
  for(const k of Object.keys(out))if(k.startsWith('__')&&k!=='__tongueLift')delete out[k]
  const jaw=clamp(w.jawOpen||0)
  if(jaw)out.__jawArc=4*jaw*(1-jaw)
  const asymmetry=Math.max(...['mouthSmile','mouthPress','mouthStretch','mouthUpperUp','mouthLowerDown','mouthFrown'].map(
    k=>Math.abs((w[k+'Left']||0)-(w[k+'Right']||0))))
  const s0=clamp((asymmetry-.057)/.84)
  const symmetry=1-s0*s0*(3-2*s0)
  const arc=pathWeights(a)
  // Opening the hinge alone is a valid isolated channel. A study of
  // a wide open vowel also includes elevators and lip depressors.
  const lips=Math.hypot(...a.slice(2,12),a[0])
  // A single action unit has its own calibrated shape. A multi-action
  // residual must fade out when the supporting controls fall to zero.
  let first=0,second=0
  for(const x of a)if(x>first){second=first;first=x}else if(x>second)second=x
  const support=clamp(second/(.054*first+1.e-9))
  const activity=support*support*(3-2*support)*(1-clamp((jaw-.21)/.25)*(1-clamp(lips/(jaw*.22+.001))))
  let sum=0
  const tongue=clamp((w.tongueOut||0)/.29)
  // Compact inverse-distance interpolation with the rest pose as a zero
  // residual. Each measured sample interpolates exactly. Other controls
  // revert smoothly to deformation transfer outside the observed range.
  const wts=bank.map(([key,b])=>{
    let q=0
    for(let i=0;i<a.length;i++)q+=(a[i]-b[i])**2
    const radius=key==='parted'?.214:key==='F'?.346:key==='closedSmile'?.434:.695
    const opening=studyPoses[key].jawOpen||0
    const limiter=opening>.14?clamp(jaw/opening):1
    const weight=Math.max(0,1-q/(radius*radius))**3/(q+1e-10)*limiter**2
    sum+=weight
    return weight
  })
  for(let i=1;i<bank.length;i++){
    const opening=studyPoses[bank[i][0]].jawOpen||0
    const base=wts[i]/(sum+.69)*(opening>.14?clamp(jaw/opening):1)
    const u=(base+((arc[bank[i][0]]||0)-base)*arc.weight)*(1-tongue)*symmetry*activity
    if(u>1e-6)out['__'+bank[i][0]]=clamp(u)
  }
  // A pose residual may close the entire opening used by its study.
  // Reserve that much jaw travel before adding up independent residuals.
  // Otherwise two small smile weights can drive the lower arc through
  // its rest contact, even in a very still frame. Closed-mouth poses
  // carry no rigid dental correction and retain their seal.
  let reserved=0
  for(const [key] of bank){
    const opening=studyPoses[key].jawOpen||0
    if(opening>=.10)reserved+=opening*(out['__'+key]||0)
  }
  if(reserved>jaw+1e-6){
    const scale=jaw/reserved
    for(const [key] of bank){
      const shape='__'+key
      if(studyPoses[key].jawOpen>=.10&&out[shape]){
        const limited=scale*out[shape]
        if(limited>1e-6)out[shape]=limited
        else delete out[shape]
      }
    }
  }
  // The fitted aperture yields to a blink or wink. The primary closure
  // is a single continuous motion over each subject's own ocular surface.
  for(const key of lidControls){
    const blink=key.endsWith('Left')?w.eyeBlinkLeft:w.eyeBlinkRight
    if(blink>0&&w[key]>0)out['__seal_'+key]=clamp(blink)*clamp(w[key])
  }
  for(const k of lidPoses){
    const pose=out['__'+k]||0
    if(!pose)continue
    for(const side of ['Left','Right']){
      const value=pose*(1-clamp(w['eyeBlink'+side]||0))
      if(value>1e-6)out['__lid_'+k+side]=value
    }
    // Older assets have a single corrective. Their active weight is the
    // smaller aperture contribution, so neither eye can reopen at contact.
    const shared=pose*(1-clamp(Math.max(w.eyeBlinkLeft||0,w.eyeBlinkRight||0)))
    if(shared>1e-6)out['__lid_'+k]=shared
  }
  for(const side of ['Left','Right']){
    const pressure=squeeze(out,side)
    if(pressure>1e-6)out['__squeeze'+side]=pressure
  }
  const release=arc.release*arc.weight*symmetry*(1-tongue)
  if(release>1e-6)out.__lipClear=clamp(release)
  const both=k=>Math.min(w[k+'Left']||0,w[k+'Right']||0)
  const s=both('mouthSmile')
  const combination=s*clamp((both('eyeSquint')+.55*both('cheekSquint'))/.83)
  if(combination)out.__smileSquint=combination
  const voice=s*clamp(1.38*both('mouthStretch')+.88*(w.mouthFunnel||0)+.76*(w.mouthPucker||0))
  if(voice)out.__smileSpeech=voice
  // A raw hinge and the open study share the same inside cheek. Blending
  // one into the other must never withdraw it from an open mouth.
  let opening=jaw+(1-studyPoses.jaw.jawOpen)*(out.__jaw||0)
  for(const [key] of bank)if(key!=='jaw')opening-=(out['__'+key]||0)*(studyPoses[key].jawOpen||0)
  const lateral=clamp((w.jawLeft||0)+(w.jawRight||0)+(w.jawForward||0))
  const obstacle=clamp(Math.max(w.mouthClose||0,w.mouthPucker||0,w.mouthFunnel||0,both('mouthSmile'),both('mouthPress'),both('mouthStretch')))
  const t=clamp((opening*(1-lateral)*(1-tongue)*(1-obstacle)-.54)/.46)
  function fold(t,key,fraction){
    if(fraction<1e-7)return
    // Swing inwards first. A straight line to the final position can
    // turn the thin fold through itself halfway through the movement.
    const u=t*t*(3-2*t)
    out['__lining_'+key]=u*fraction
    out['__liningArc_'+key]=4*u*(1-u)*fraction
  }
  if(t){
    const lifted=clamp((out.__jaw||0)/opening)
    fold(t,'jaw',lifted)
    fold(t,'hinge',1-lifted)
  }
  // With the corners drawn back, follow the measured smile residuals
  // instead of the hinge. Keep support through a laugh-to-stretch blend.
  const broad=(out.__laugh||0)+(out.__stretch||0)
  const spread=clamp((broad*(1-lateral)*(1-tongue)-.60)/.40)
  if(spread){
    fold(spread,'laugh',(out.__laugh||0)/broad)
    fold(spread,'stretch',(out.__stretch||0)/broad)
  }
  // Swing the lining inwards before advancing it. The entire turn can
  // otherwise happen within a single frame of fast speech. Give up the
  // same fraction as the wide hinge and smile controls take over.
  const ease=(a,b,x)=>{const u=clamp((x-a)/(b-a));return u*u*(3-2*u)}
  // The cheek follows the sides of the arch in a smile. Keep it seated
  // between the two smiles and release it as the jaw glides sideways,
  // using the same support interval as the wide lip return above.
  const gentle=out.__gentle||0, full=out.__full||0
  const corridor=ease(.60,1,(gentle+full)*(1-lateral)*(1-tongue))
  if(corridor>0){
    if(gentle)out.__buccal_gentle=corridor*gentle/(gentle+full)
    if(full)out.__buccal_full=corridor*full/(gentle+full)
  }
  const press=Math.max(w.mouthClose||0,both('mouthPress'),w.mouthPucker||0)
  const free=1-(out.__lining_jaw||0)-(out.__lining_hinge||0)-(out.__lining_laugh||0)-(out.__lining_stretch||0)
  // When E spreads the mouth, the fold belongs below the molar.
  // Return to the wider swing before the open jaw moves it forwards.
  const handoff=Math.max(ease(.72,.36,out.__E||0),ease(.234,.313,jaw))
  const ready=ease(.071,.164,jaw)*ease(.54,.31,s)*ease(.703,.51,press)*handoff*
    ease(.325,.081,w.mouthPucker||0)*ease(.62,.32,lateral)*ease(.48,.295,w.tongueOut||0)
  const vowel=ease(.285,.475,jaw)*ease(.495,.02,s)*ease(.32,.08,press)*
    ease(.266,.074,w.mouthPucker||0)*ease(.33,.096,lateral)*ease(.26,.12,w.tongueOut||0)
  if(ready*free>1e-6){
    out.__lining_A=ready*vowel*free
    out.__liningArc_A=ready*(1-vowel)*free
    // The upper return can rise into the final vowel much farther than
    // it can in an isolated jaw opening of the same height.
    out.__liningEnd_A=out.__lining_A*ease(.425,.92,(out.__A||0)+(out.__surprise||0))
    // Let the cheek move out of the sightline only once the jaw is
    // open. Lose this extra travel first as a smile or an E takes over.
    out.__liningEase_A=out.__liningEnd_A*out.__lining_A**3
    // At small openings the free corner has room to rise before the
    // jaw drops. A pulled smile follows a different path past the cusp.
    // Crossfade inside the existing swing, including during speech.
    const pulling=ease(.006,.092,s)
    const rising=out.__liningArc_A*ease(.24,.325,jaw)*
      ease(.035,.005,w.mouthRollLower||0)*ease(.012,.002,both('mouthPress'))*
      ease(.12,.046,press)*ease(.24,.041,lateral)*ease(.21,.068,w.tongueOut||0)*
      ease(.235,.07,out.__E||0)
    // Let the lower lip clear the teeth at the start and end of the rise.
    out.__liningLead_A=rising*(1-pulling)*ease(.279,.318,jaw)*ease(.445,.388,jaw)
    out.__liningTurn_A=rising*pulling*ease(.473,.255,s)
  }
  const lateralE=ease(.228,.064,lateral)*ease(.32,.08,w.tongueOut||0)*
    ease(.45,.19,press)*ease(.29,.103,w.mouthPucker||0)*ease(.52,.285,jaw)
  const e=ease(.448,.897,out.__E||0)*lateralE*
    Math.max(0,free-(out.__lining_A||0)-(out.__liningArc_A||0))
  if(e>1.e-6){
    out.__lining_E=e
    out.__liningArc_E=4.*e*(1-e)
  }
  // The tongue starts rising as the lips spread. The cheek has a much
  // narrower window to move past the teeth. Applying that same late
  // window to the tongue would make it snap back during lip rounding.
  // Limit travel by the common fraction of the E study already present
  // in the public controls. Let the lowering jaw carry it back to A.
  const {E:target,F,stretch}=studyPoses
  // Both the labiodental pose and a stretched smile widen the lips.
  // Their connecting line bounds all non-E studies and their blends.
  const smiling=s/Math.min(stretch.mouthSmileLeft,stretch.mouthSmileRight)
  const other=F.mouthStretchLeft+smiling*(stretch.mouthStretchLeft-F.mouthStretchLeft)
  const blade=clamp(Math.min(jaw/target.jawOpen,
    (studyPoses.A.jawOpen-jaw)/(studyPoses.A.jawOpen-target.jawOpen),
    (both('mouthStretch')-other)/(target.mouthStretchLeft-F.mouthStretchLeft),
    both('mouthLowerDown')/target.mouthLowerDownLeft,
    both('mouthUpperUp')/target.mouthUpperUpLeft,1-press))*
    ease(.38,.095,lateral)*ease(.33,.145,w.tongueOut||0)
  if(blade>1.e-6){
    out.__blade_E=blade
    out.__bladeArc_E=4.*blade*(1.-blade)
  }
  return out
}

// Public controls for the deterministic fitting sweep. Both characters run
// precisely this track. A peak expression is a measured pose at t = 1.
export function studyFrame(key,t){
  const u=clamp(t)
  if(key==='full')return smilePose(u)
  if(key==='gentle')return smilePose(u*.592)
  if(key==='closedSmile')return smilePose(u*.271)
  if(key==='laugh'){
    return u<=.62?smilePose(u/.62):mixPose(studyPoses.full,studyPoses.laugh,(u-.62)/.38)
  }
  return mixPose({},studyPoses[key]||{},u)
}
