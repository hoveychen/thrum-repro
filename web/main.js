import {AssetMismatch} from './assets.js'
import {attachHair} from './hair.js'
import {Studio,views} from './studio.js'
import {duration,frame,reel,peak,creaseWeights} from './performance.js'

const params=new URLSearchParams(location.search)
const test=params.has('test')
const $=q=>document.querySelector(q), $$=q=>[...document.querySelectorAll(q)]
const el=id=>document.getElementById(id)
const catalog=await fetch('/characters/catalog.json',{cache:'no-cache'}).then(r=>r.json()).catch(()=>[])
const cast=catalog.filter(item=>/^[a-z][a-z0-9_-]{0,62}$/.test(item.id))
const who=cast.find(item=>item.id===params.get('c'))?.id||cast[0]?.id
const defaults=()=>({mode:'Reel',running:true,t:0,rate:1,amount:1,move:true,detail:true,style:'Capture',angle:0,spin:false,view:'Beauty',manual:false,weights:{},shot:'Face'})
const state=defaults()
const shots=['Portrait','Face','Eyes','Brow','Mouth','Profile','Rear','Hairline','Full']
const groomShots=['LeftEar','RightEar','Crown','Temple','Nape','Gather']
// Artist-facing links should open with the published hair. Captures in
// test mode keep their explicit opt-in so face studies remain comparable.
let hairPreference=params.get('hair')==='0'?false:params.get('hair')==='1'?true:null
const startGroomed=!!cast.find(entry=>entry.id===who)?.hair&&hairPreference!==false
state.shot=[...shots,...groomShots].find(k=>k.toLowerCase()===params.get('shot')?.toLowerCase())||
  (startGroomed?'Portrait':state.shot)
let previousSurface='original',salt=0
let level=['1','2'].includes(params.get('lod'))?Number(params.get('lod')):0
let split=params.get('split')==='1'
let orbiting=params.get('turn')==='1'
let fraction=.5
const studio=new Studio($('canvas'),test,params.get('lens'))
let walkthrough,fitting,opening=false
let last=0,start=0,len=0
function resetTiming(){
  last=start=len=0
  el('fps').value='—'
}
document.addEventListener('visibilitychange',resetTiming)

async function inspectFit(page){
  if(opening||!window.ready||!studio.active.info.fitting)return
  opening=true
  try{
    const {makeFitting}=await import('./fitting.js')
    fitting??=makeFitting({studio,cast,
      async select(id,next){
        if(level!==next||id!==studio.active.id){level=next;await changeSubject(id)}
      },
      restore(){
        resize()
        studio.debug(state.view)
        lightControls()
        setSurface()
        resetTiming()
      }
    })
    await fitting.show(page,level)
  }finally{opening=false}
}

async function present(chapter){
  if(opening||!window.ready)return
  opening=true
  try{
    const {makeWalkthrough}=await import('./process.js')
    walkthrough??=makeWalkthrough({studio,cast,changeSubject,restore(){
      resize()
      studio.debug(state.view)
      lightControls()
      setSurface()
      resetTiming()
    }})
    await walkthrough.show(chapter)
  }finally{opening=false}
}

window.ready=false
if(!who){
  $('#loading span').textContent='No portraits yet. Build a character to begin.'
  $('#loading progress').hidden=true
}else if(test){
  await studio.load(who,level)
  if(params.get('hair')==='1'){
    attachHair(studio.active,cast.find(item=>item.id===who)?.hair)
    if(!studio.active.hair)throw Error('Missing groom for '+who)
    studio.active.hair.style=params.get('style')
    studio.active.hair.fibres=params.get('fibres')!=='0'
    await studio.active.appearance('combined',true)
    studio.active.hair.rootKind=params.get('rootKind')||'strands'
    studio.active.hair.roots=params.get('roots')==='1'
  }
  window.studio=studio
  window.obj=studio.active.obj
  for(const name of ['drive','turn','pose','light','debug'])window[name]=(...args)=>{
    const result=studio[name](...args)
    studio.render()
    return result
  }
  window.setShape=w=>{studio.apply(w,null);studio.render()}
  studio.turn()
  studio.render()
  window.ready=true
}else{
  setup()
  await changeSubject(who)
  requestAnimationFrame(tick)
  if(params.has('fit'))inspectFit(params.get('fit'))
  else if(params.has('process'))present(params.get('process'))
}

function selected(group,value,field='key'){
  $$('#'+group+' button[data-'+field+']').forEach(button=>{
    const current=button.dataset[field]===value
    button.classList.toggle('selected',current)
    button.setAttribute('aria-pressed',String(current))
  })
}
function choices(id,items,choose){
  for(const k of items){
    const button=document.createElement('button')
    button.textContent=k==='Reel'?'Full reel':k
    button.dataset.key=k
    button.onclick=()=>choose(k)
    el(id).appendChild(button)
  }
}
function range(input,v){
  if(v!=null)input.value=v
  input.style.setProperty('--fill',(input.value-input.min)*100/(input.max-input.min)+'%')
}
function resize(){
  if(fitting?.open())return fitting.resize()
  if(walkthrough?.open())return walkthrough.resize()
  const desktop=innerWidth>850 && !document.body.classList.contains('solo')
  const h=innerHeight
  const pad=el('shots').getBoundingClientRect()
  const room=!test&&pad.height?{
    top:Math.min(.24,($('header').getBoundingClientRect().bottom+13)/h),
    bottom:Math.min(.26,(h-pad.top+25)/h)
  }:null
  studio.resize(desktop?(innerWidth-el('panel').getBoundingClientRect().left)/2:0,0,innerWidth,h,0,room)
  if(studio.onPreset&&studio.active)studio.preset(orbiting?'Turn':state.shot,false)
  positionWipe()
}

function inspectWidth(){
  return innerWidth>850&&!document.body.classList.contains('solo')?el('panel').getBoundingClientRect().left:innerWidth
}
function positionWipe(){
  if(!studio.active)return
  const width=inspectWidth(),x=fraction*width
  const visible=split&&['Beauty','Albedo'].includes(state.view)
  el('wipe').hidden=!visible
  el('wipe').style.width=width+'px'
  el('wipeTrack').style.left=x+'px'
  el('wipeTrack').setAttribute('aria-valuenow',Math.round(100*fraction))
  studio.active.surface.divider.value=visible?x*studio.canvas.width/innerWidth:-1
}
function moveWipe(x){
  fraction=Math.max(.012,Math.min(.988,x))
  positionWipe()
}
function updateStudy(){
  const input=el('surface')
  if(!input.selectedOptions.length||input.value==='combined')split=false
  el('splitToggle').setAttribute('aria-pressed',String(split))
  el('studyName').textContent=input.selectedOptions[0]?.textContent||'Original'
  const right=el('rightSide')
  if(right.value===input.value||!right.selectedOptions.length)right.value='combined'
  for(const opt of right.options)opt.disabled=opt.value===input.value||!studio.active.info.surfaces?.includes(opt.value)
  const hair=el('groom')
  hair.disabled=(!studio.active.hair&&studio.active.info.subject.faceOnly)||split||!['combined','original'].includes(input.value)
  el('hairTools').hidden=!studio.active.hair||!hair.checked||hair.disabled
  positionWipe()
}
function toggleWipe(){
  split=!split
  if(split){
    if(el('surface').value==='combined')el('surface').value=previousSurface
    if(!['Beauty','Albedo'].includes(state.view))$('#views button').click()
    fraction=.5
  }
  setSurface()
}
function reference(){
  $('#reference img').src='/characters/'+studio.active.id+'/'+el('sheet').value+'.jpg'
  el('compare').setAttribute('aria-pressed',String(!el('reference').hidden))
}
function run(play){
  state.running=play
  $('#run use').setAttribute('href',play?'#pause':'#play')
  el('run').setAttribute('aria-label',play?'Pause':'Play')
}
function orbit(run,animate=true){
  orbiting=run
  el('turntable').setAttribute('aria-pressed',String(run))
  const url=new URL(location.href)
  if(run){
    url.searchParams.set('turn','1')
    selected('shots','Turn')
    selected('ears','Turn')
    selected('hairClose','Turn')
    studio.preset('Turn',animate)
  }else{
    url.searchParams.delete('turn')
  }
  history.replaceState(null,'',url)
}
function selectShot(k,animate=true){
  if(animate&&orbiting)orbit(false)
  state.shot=k
  selected('shots',k)
  selected('ears',k)
  selected('hairClose',k)
  studio.preset(k,animate)
  const url=new URL(location.href)
  if(k==='Face'&&!studio.active.hair)url.searchParams.delete('shot')
  else url.searchParams.set('shot',k)
  history.replaceState(null,'',url)
  if(['Profile','Rear',...groomShots].includes(k)){
    el('sheet').value=['Rear','Crown','Nape','Gather'].includes(k)?'back':k==='RightEar'?'east':k==='Temple'?'front':'west'
    reference()
  }else if(['west','east','back'].includes(el('sheet').value)){
    el('sheet').value='front'
    reference()
  }
}
function urlHair(enabled){
  const url=new URL(location.href)
  if(enabled){
    url.searchParams.set('hair','1')
    const current=studio.active.hair
    if(current&&current.profile.style!==current.primary)url.searchParams.set('style',current.profile.style)
    else url.searchParams.delete('style')
    url.searchParams.set('wind',el('hairWind').value)
    url.searchParams.set('cut',el('hairCut').value)
    if(!level){
      if(el('hairFibres').checked)url.searchParams.delete('fibres')
      else url.searchParams.set('fibres','0')
    }
    if(el('hairFollow').checked)url.searchParams.delete('inertia')
    else url.searchParams.set('inertia','0')
    if(el('hairRoots').checked)url.searchParams.set('roots','1')
    else url.searchParams.delete('roots')
    if(current?.traces)url.searchParams.set('traces','1')
    else url.searchParams.delete('traces')
    if(current?.roots&&current.profile.anchors&&!level&&current.rootKind!=='strands')
      url.searchParams.set('rootKind',current.rootKind)
    else url.searchParams.delete('rootKind')
  }else{
    for(const k of ['hair','wind','cut','fibres','inertia','style','roots','rootKind','traces'])url.searchParams.delete(k)
    if(studio.active.hair||hairPreference===false)url.searchParams.set('hair','0')
  }
  history.replaceState(null,'',url)
}
function hairControls(wind,cut){
  range(el('hairWind'),wind)
  range(el('hairCut'),cut)
  for(const name of ['hairWind','hairCut']){
    $('[for="'+name+'"]').value=Math.round(el(name).value*100)+'%'
  }
  const hair=studio.active.hair
  if(!hair)return
  hair.fibres=el('hairFibres').checked
  hair.rootKind=el('hairRootKind').value
  hair.roots=el('hairRoots').checked
  const canTrace=!level&&hair.traceCount>0&&!hair.roots&&el('hairFibres').checked
  $('#hairClose [data-key=Gather]').hidden=!hair.profile.gather
  el('hairTraces').closest('label').hidden=!canTrace
  hair.traces=canTrace&&el('hairTraces').checked
  el('rootOptions').hidden=!hair.roots||!!level||!hair.profile.anchors
  const n=hair.triangles
  const label={strands:'roots',guides:'guides',cards:'pins'}[hair.rootKind]
  el('hairCost').textContent=hair.traces?hair.traceCount.toLocaleString('en')+' traced':
    hair.roots?hair.rootCount.toLocaleString('en')+' '+label:
    (n>=1e6?(n/1e6).toFixed(2)+'M':Math.round(n/1e3)+'k')+' tris'
}
async function setSurface(){
  const n=++salt,active=studio.active
  const input=el('surface'),message=el('sampleStatus')
  const source=input.value
  if(source!=='combined')previousSurface=source
  const hair=el('groom')
  updateStudy()
  message.textContent='Loading albedo…'
  message.hidden=false
  try{
    const wasVisible=active.hair?.visible
    const right=split?el('rightSide').value:'combined'
    await active.appearance(source,hair.checked&&!hair.disabled,right)
    if(n!==salt||active!==studio.active)return
    if(active.hair){
      hairControls()
      if(studio.onPreset&&active.hair.visible!==wasVisible)studio.preset(orbiting?'Turn':state.shot)
    }
    urlHair(hair.checked)
    message.textContent=split?'Drag the divider to compare head color':'Head color study · T to compare'
    message.hidden=source==='combined'
    const url=new URL(location.href)
    if(source!=='combined')url.searchParams.set('surface',source)
    else url.searchParams.delete('surface')
    if(split)url.searchParams.set('split','1')
    else url.searchParams.delete('split')
    if(split&&right!=='combined')url.searchParams.set('right',right)
    else url.searchParams.delete('right')
    history.replaceState(null,'',url)
  }catch(e){
    if(n!==salt)return
    message.textContent='Surface or hair unavailable. Using combined skin.'
    hair.checked=false
    urlHair(false)
    input.value='combined'
    updateStudy()
    await active.appearance('combined',hair.checked)
    console.error(e)
  }
}
function chooseMode(k){
  state.t=state.running?0:(peak[k]??0)*duration[k]
  state.mode=k
  selected('clips',k)
  if(['front','closed','compress','stretch'].includes(el('sheet').value)){
    el('sheet').value=({Compress:'compress',Stretch:'stretch',Blink:'closed'})[k]||'front'
    reference()
  }
}
function lightControls(){
  el('lights').value=state.style
  el('rotate').setAttribute('aria-pressed',String(state.spin))
  range(el('azimuth'),state.angle)
  el('degrees').value=Math.round(state.angle)+'°'
  studio.light(state.style,state.angle)
}
function selectMode(manual){
  state.manual=manual
  el('shapes').hidden=!manual
  el('motion').hidden=manual
  selected('tools',manual?'shapes':'motion','tool')
}
function clear(){
  state.weights={}
  $$('#mix input').forEach(i=>{range(i,0);i.parentNode.querySelector("output").value='0%'})
}
function makeSliders(){
  const list=studio.active.face.names
  el('mix').replaceChildren()
  $('#tools small').textContent=list.length
  for(const name of list){
    const label=document.createElement('label')
    label.textContent=name
    const input=document.createElement('input')
    Object.assign(input,{type:'range',min:0,max:1,value:0,step:.01})
    input.setAttribute('aria-label',name)
    const num=document.createElement('output')
    input.oninput=()=>{
      state.weights[name]=+input.value
      num.value=Math.round(input.value*100)+'%'
      range(input)
    }
    label.prepend(num)
    label.append(input)
    label.dataset.name=name.toLowerCase()
    el('mix').append(label)
    range(input,state.weights[name]||0)
    num.value=Math.round(input.value*100)+'%'
  }
  el('search').oninput()
}
async function changeSubject(id){
  window.ready=false
  el('loading').hidden=false
  try{
    const active=await studio.load(id,level)
    if(!active)return
    level=active.level
    const meta=active.info.subject
    el('fitButton').hidden=!active.info.fitting
    const profile=cast.find(item=>item.id===id)?.hair
    attachHair(active,profile)
    el('groom').checked=hairPreference??!!profile
    el('groom').closest('label').hidden=!!meta.faceOnly&&!profile
    if(profile){
      const url=new URL(location.href)
      const labels={reference:'From reference',knot:'Low knot',swept:'Swept back',curls:'Curly bob',crop:'Crop'}
      const menu=el('hairStyle')
      menu.replaceChildren()
      for(const key of [profile.style,...Object.keys(profile.variants||{})]){
        if(!Object.hasOwn(labels,key))continue
        menu.add(new Option(labels[key]+(key===profile.style?' · Original':''),key))
      }
      menu.disabled=menu.length<2
      active.hair.style=url.searchParams.get('c')===id?url.searchParams.get('style'):null
      menu.value=active.hair.profile.style
      el('hairFibres').disabled=!!level
      el('hairFibres').closest('label').hidden=!!level
      el('hairDetail').hidden=!level
      el('hairFibres').checked=!level&&url.searchParams.get('fibres')!=='0'
      el('hairFollow').checked=url.searchParams.get('inertia')!=='0'
      el('hairRoots').checked=url.searchParams.get('roots')==='1'
      el('hairTraces').checked=url.searchParams.get('traces')==='1'
      el('hairRootKind').value=['guides','cards'].includes(url.searchParams.get('rootKind'))?
        url.searchParams.get('rootKind'):'strands'
      hairControls(url.searchParams.get('wind')??profile.wind,url.searchParams.get('cut')??1)
    }
    for(const k of ['Full','Hairline'])document.querySelector('#shots button[data-key='+k+']').hidden=!!meta.faceOnly&&(k==='Full'||!profile)
    if(meta.faceOnly&&(state.shot==='Full'||(state.shot==='Hairline'&&!profile)))state.shot='Face'
    const url=new URL(location.href)
    url.searchParams.set('c',id)
    if(level)url.searchParams.set('lod',level)
    else url.searchParams.delete('lod')
    history.replaceState(null,'',url)
    el('subjectNo').textContent='SUBJECT  /  '+String(cast.findIndex(c=>c.id===id)+1).padStart(2,'0')
    el('subject').textContent=meta.name
    const role=cast.find(c=>c.id===id)?.role||meta.role
    el('subtitle').textContent=role+'  ·  '+meta.ageYears
    const samples=active.info.surfaces||[]
    const localAtlas=cast.find(c=>c.id===id)?.pipeline?.registeredUV
    for(const field of ['surface','rightSide']){
      const option=el(field).querySelector('option[value="direct"]')
      if(option)option.textContent=localAtlas?'Local · UV':'Nano · UV'
    }
    const menu=el('level')
    menu.replaceChildren()
    for(const [key,data] of Object.entries(active.info.levels)){
      const option=document.createElement('option')
      option.value=key
      option.textContent='LOD '+key+' · '+Math.round(data.triangles/1000)+'k tris'
      menu.add(option)
    }
    menu.value=String(level)
    el('resolution').hidden=menu.length<2&&samples.length<2
    el('splitToggle').hidden=samples.length<2
    $('.study').hidden=!samples.length
    for(const option of el('surface').options)option.disabled=!samples.includes(option.value)
    for(const option of el('sheet').options)option.disabled=!!active.info.references&&!active.info.references.includes(option.value)
    if(el('sheet').selectedOptions[0]?.disabled)el('sheet').value='front'
    if(!samples.includes(el('rightSide').value))el('rightSide').value='combined'
    if(!samples.includes(el('surface').value))el('surface').value='combined'
    if(!samples.includes(previousSurface))previousSurface=samples.find(k=>k!=='combined')||'combined'
    if(split&&el('surface').value==='combined')el('surface').value=previousSurface
    await setSurface()
    if(active!==studio.active)return
    makeSliders()
    selected('cast',id,'id')
    if($('#cast select'))$('#cast select').value=id
    selected('views',state.view)
    studio.debug(state.view)
    reference()
    resize()
    selectShot(state.shot,false)
    if(orbiting)orbit(true,false)
    animate(0)
    studio.render()
    resetTiming()
    el('loading').hidden=true
    window.ready=true
  }catch(e){
    $('#loading span').textContent=e instanceof AssetMismatch?
      'Character files are from different builds. Refresh after publishing. '+e.message:
      'Unable to load character. Check the local asset files.'
    $('#loading progress').hidden=true
    console.error(e)
  }
}
function setup(){
  const menu=cast.length>4?document.createElement('select'):null
  for(const item of cast){
    if(menu){menu.add(new Option(item.name,item.id));continue}
    const b=document.createElement('button'),pic=new Image()
    b.dataset.id=item.id
    b.title=item.name
    b.setAttribute('aria-label',item.name)
    pic.src='/characters/'+item.id+'/thumb.jpg'
    pic.alt=''
    const label=document.createElement('span')
    label.textContent=item.name
    b.append(pic,label)
    b.onclick=()=>changeSubject(item.id)
    el('cast').append(b)
  }
  if(menu){
    menu.setAttribute('aria-label','Subject')
    menu.onchange=()=>changeSubject(menu.value)
    el('cast').append(menu)
  }
  choices('clips',['Reel','Idle','Blink','Soft','Smile','Laugh','Frown','Surprise','Speech','Pucker','Compress','Stretch'],chooseMode)
  choices('shots',shots,selectShot)
  for(const button of $$('#ears button,#hairClose button'))button.onclick=()=>selectShot(button.dataset.key)
  el('turntable').onclick=()=>orbit(!orbiting)
  studio.controls.addEventListener('start',()=>{if(orbiting&&!walkthrough?.open()&&!fitting?.open())orbit(false)})
  for(const option of el('surface').options)el('rightSide').add(option.cloneNode(true))
  if(params.has('surface'))el('surface').value=params.get('surface')
  if(params.has('right'))el('rightSide').value=params.get('right')
  el('rightSide').onchange=setSurface
  el('surface').onchange=setSurface
  el('groom').onchange=async()=>{
    hairPreference=el('groom').checked
    await setSurface()
    if(!el('hairTools').hidden)el('hairTools').scrollIntoView({block:'nearest'})
  }
  el('hairStyle').onchange=()=>{
    studio.active.hair.style=el('hairStyle').value
    hairControls(null,1)
    setSurface()
  }
  el('hairWind').oninput=el('hairCut').oninput=()=>{hairControls();urlHair(true)}
  el('hairTraces').onchange=el('hairRootKind').onchange=el('hairFibres').onchange=el('hairFollow').onchange=el('hairRoots').onchange=()=>{hairControls();urlHair(true)}
  el('hairDetail').onclick=()=>{
    const url=new URL(location.href)
    url.searchParams.delete('fibres')
    history.replaceState(null,'',url)
    el('level').value='0'
    el('level').onchange()
  }
  el('level').onchange=()=>{
    level=Number(el('level').value)
    changeSubject(studio.active.id)
  }
  el('splitToggle').onclick=toggleWipe
  const drag=el('wipeTrack')
  drag.onpointerdown=e=>{
    drag.setPointerCapture(e.pointerId)
    moveWipe(e.clientX/inspectWidth())
  }
  drag.onpointermove=e=>{if(drag.hasPointerCapture(e.pointerId))moveWipe(e.clientX/inspectWidth())}
  drag.onkeydown=e=>{
    const to={ArrowLeft:fraction-.025,ArrowRight:fraction+.025,Home:0,End:1}
    if(e.key in to){e.preventDefault();moveWipe(to[e.key])}
  }
  drag.ondblclick=()=>moveWipe(.5)
  choices('views',['Beauty','Albedo','Normals','Tangent','Creases','Wire','Clay','Depth'],key=>{
    state.view=key
    selected('views',key)
    resetTiming()
    studio.debug(key)
    if(split&&!['Beauty','Albedo'].includes(key)){
      split=false
      setSurface()
    }
  })
  el('search').oninput=()=>{
    const s=el('search').value.toLowerCase().replace(/\s/g,'')
    $$('#mix label').forEach(l=>{l.hidden=!l.dataset.name.includes(s)})
  }
  $$('#tools button').forEach(b=>b.onclick=()=>selectMode(b.dataset.tool==='shapes'))
  el('neutral').onclick=clear
  el('time').oninput=e=>{run(false);state.t=+e.target.value*duration[state.mode];range(e.target)}
  el('run').onclick=()=>run(!state.running)
  el('rate').onchange=e=>state.rate=+e.target.value
  el('amount').oninput=e=>{
    state.amount=+e.target.value
    $('[for="amount"]').value=Math.round(state.amount*100)+'%'
    range(e.target)
  }
  el('move').onchange=e=>state.move=e.target.checked
  el('creases').onchange=e=>state.detail=e.target.checked
  el('azimuth').oninput=e=>{state.spin=false;state.angle=+e.target.value;lightControls()}
  el('rotate').onclick=()=>{state.spin=!state.spin;lightControls()}
  el('lights').onchange=e=>{state.style=e.target.value;lightControls()}
  el('compare').onclick=()=>{
    el('reference').hidden=!el('reference').hidden
    document.body.classList.remove('drawer')
    reference()
  }
  el('dismiss').onclick=el('compare').onclick
  el('sheet').onchange=reference
  el('fullscreen').onclick=()=>{
    if(document.fullscreenElement)document.exitFullscreen()
    else document.documentElement.requestFullscreen?.()
  }
  el('mobile').onclick=()=>{document.body.classList.toggle('drawer');el('reference').hidden=true;reference()}
  el('show').onclick=()=>{document.body.classList.toggle('solo');resize()}
  el('reset').onclick=()=>{
    Object.assign(state,defaults())
    clear()
    selectMode(false)
    el('search').value=''
    el('search').oninput()
    el('rate').value=1
    el('amount').value=1
    el('amount').oninput({target:el('amount')})
    el('creases').checked=el('move').checked=true
    el('surface').value=el('rightSide').value='combined'
    split=false
    hairPreference=null
    el('groom').checked=!!studio.active.hair
    if(studio.active.hair){
      studio.active.hair.style=null
      el('hairStyle').value=studio.active.hair.primary
    }
    el('hairFollow').checked=true
    el('hairRoots').checked=false
    el('hairTraces').checked=false
    el('hairRootKind').value='strands'
    el('hairFibres').checked=!level
    hairControls(studio.active.hair?.profile.wind??0,1)
    setSurface()
    run(true)
    chooseMode(state.mode)
    lightControls()
    selectShot(studio.active.hair?'Portrait':'Face')
    $('#views button').click()
  }
  selected('clips','Reel')
  selected('tools','motion','tool')
  range(el('amount'))
  lightControls()
  el('makingOf').onclick=()=>present()
  el('fitButton').onclick=()=>inspectFit()
  const mark=$('.brand img')
  mark.draggable=false
  mark.ondblclick=()=>present()
  let hold
  mark.onpointerdown=e=>{
    if(e.button===0)hold=setTimeout(()=>present(),680)
  }
  mark.onpointerup=mark.onpointercancel=mark.onpointerleave=()=>clearTimeout(hold)
  addEventListener('keydown',e=>{
    if(e.altKey||e.ctrlKey||e.metaKey)return
    if(fitting?.open())return fitting.keydown(e)
    if(walkthrough?.open())return walkthrough.keydown(e)
    if(e.target.matches('input[type=search]'))return
    const k=e.key.toLowerCase()
    if(k==='f'&&!e.repeat&&studio.active?.info.fitting){e.preventDefault();inspectFit();return}
    if(k==='p'&&!e.repeat){e.preventDefault();present();return}
    if(e.target.matches('select'))return
    if(k===' '&&!state.manual&&!e.target.matches('button:focus-visible')){e.preventDefault();run(!state.running)}
    if(k==='h')el('show').click()
    if(k==='o'&&window.ready)el('turntable').click()
    if(k==='r')el('compare').click()
    if(k==='l')el('rotate').click()
    if(k==='w')el('creases').click()
    if(k==='s'&&!el('splitToggle').hidden&&window.ready)toggleWipe()
    if(k==='t'&&!$('.study').hidden&&window.ready){
      el('surface').value=el('surface').value==='combined'?previousSurface:'combined'
      setSurface()
    }
    if(k==='escape'){
      el('reference').hidden=true
      document.body.classList.remove('drawer','solo')
      resize()
      reference()
    }
  })
  addEventListener('resize',resize)
}
function animate(dt){
  const s=state,len=duration[s.mode]
  if(orbiting&&!studio.flight){
    const angle=studio.controls.getAzimuthalAngle()+dt*2*Math.PI/19.2
    studio.orbitAt(angle)
    if(!el('reference').hidden){
      const step=Math.round(angle*4/Math.PI)
      const name=['front','obliqueLeft','west','back','back','back','east','obliqueRight'][(step+8)%8]
      const menu=el('sheet')
      if(name!==menu.value&&menu.querySelector('option[value="'+name+'"]:enabled')){
        menu.value=name
        reference()
      }
    }
  }
  if(s.running&&!s.manual)s.t=(s.t+dt*s.rate)%len
  if(s.spin){
    s.angle=(s.angle+180+dt*22)%360-180
    lightControls()
  }
  let weights
  if(s.manual)weights=studio.apply(s.weights,null,+s.detail,0)
  else{
    weights=studio.drive(s.mode,Math.min(.99999,s.t/len),+s.detail,+s.move,s.amount)
    range(el('time'),s.t/len)
    const action=s.mode==='Reel'?reel.findLast(([t])=>t<=s.t)[1]:s.mode
    if(el('action').textContent!==action)el('action').textContent=action
    const seconds=s.t.toFixed(1)+' / '+len.toFixed(1)+'s'
    if(el('seconds').value!==seconds)el('seconds').value=seconds
  }
  studio.active.hair?.update(s.running?dt*s.rate:0,+el('hairWind').value,+el('hairCut').value,el('hairFollow').checked)
  const values=creaseWeights(weights)
  $$('.regions meter').forEach((m,i)=>{m.value=s.detail?values[i]:0})
}
function tick(now){
  const dt=last?Math.min(.09,(now-last)/1000):0
  last=now
  if(window.ready){
    if(fitting?.open()){
      fitting.draw(dt)
      requestAnimationFrame(tick)
      return
    }
    if(walkthrough?.open()){
      walkthrough.draw(dt)
      requestAnimationFrame(tick)
      return
    }
    animate(dt)
    studio.render()
    // Count complete frame intervals after a load or returning to this tab.
    // The first presented frame only starts the clock.
    if(!start)start=now
    else len++
    if(now-start>=800){
      el('fps').value=Math.round(1000*len/(now-start))
      start=now;len=0
    }
  }
  requestAnimationFrame(tick)
}


// Watch the installed catalog in local development. A face, a texture,
// animation, or a beard can change without a new scalp groom. Discard
// cached levels for affected subjects, including the inactive partner.
if(import.meta.env.DEV&&!test){
  let pending=false
  async function checkPublishedCast(){
    if(pending||document.hidden||!window.ready||opening||fitting?.open()||walkthrough?.open())return
    pending=true
    try{
      const data=await fetch('/characters/catalog.json',{cache:'no-cache'}).then(r=>r.ok?r.json():null)
      if(!window.ready||studio.flight||opening||fitting?.open()||walkthrough?.open())return
      if(!Array.isArray(data)||!data.length||!data.every(row=>/^[a-z][a-z0-9_-]{0,62}$/.test(row?.id||'')))return
      if(data.length!==cast.length||data.some((row,i)=>row.id!==cast[i].id)){
        location.reload()
        return
      }
      const current=studio.active
      let refresh=false
      for(const [i,row] of data.entries()){
        if(row.revision===cast[i].revision&&JSON.stringify(row.hair)===JSON.stringify(cast[i].hair))continue
        Object.assign(cast[i],{hair:undefined},row)
        if(row.id===current.id)refresh=true
        for(const [key,entry] of studio.resources){
          if(!key.startsWith(row.id+':'))continue
          studio.resources.delete(key)
          entry.then(rig=>{if(rig!==current)rig.dispose()},()=>{})
        }
      }
      if(refresh){
        const saved=studio.saveCamera()
        await changeSubject(current.id)
        if(studio.active!==current)current.dispose()
        if(window.ready&&studio.active.id===current.id&&!saved.onPreset&&!orbiting)
          studio.restoreCamera(saved)
      }
    }catch{
      // Keep playing the last complete build during a server restart.
    }finally{pending=false}
  }
  document.addEventListener('visibilitychange',checkPublishedCast)
  window.setInterval(checkPublishedCast,5000)
}
