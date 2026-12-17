import {duration,peak} from './performance.js'
import {studyFrame} from './poses.js'
import {buildSteps,makeGuide,guideMarkup,stageFor} from './build-guide.js'
import './process.css'
import './build-guide.css'

// A plate can also set the camera and expression used to compare it to the live mesh.
const plate=(key,name,options={})=>({key,name,...options})
const relief=(key,name)=>plate('relief-'+key,name,{input:'study-'+key,study:key,pose:true})
const concept=plate('concept','Concept',{caption:'Starting portrait'}), front=plate('front','Neutral',{caption:'Neutral portrait'})
const beauty=['Beauty','Shaded'], normal=['Normals','Normals'], wire=['Wire','Wireframe']
const earPlate=side=>plate('hair-'+side.toLowerCase(),side+' ear',{
  shot:side+'Ear',mode:'Roots',caption:'Scalp fit',
  note:'Each cyan point marks an individual hair. Red marks the part of the proposed mask rejected at the ear. Compare the sparser guide roots and the card pins, then turn on the groom.',
  legend:[['#f5db56','Mask'],['#8cf6e9','Roots'],['#fb315a','Excluded ear']]
})
const chapters=[
  {id:'concept',name:'Concept',title:'One portrait, one identity',
   copy:'The concept sets the likeness. A neutral portrait removes hair and dramatic light so the jaw, eyelids and brow are easier to trace.',
   label:'Nano Banana 3',plates:[concept,front],modes:[beauty,['Albedo','Unlit']]},
  {id:'angles',name:'Views',title:'Turn the portrait around',
   copy:'Four views guide the Tripo sculpt. Two more angles help project skin around the cheeks and ears. Select a view to match the camera on the right.',
   label:'Generated views',plates:[plate('views','Sheet'),front,plate('obliqueLeft','47°',{angle:47}),plate('west','Left',{angle:90}),plate('back','Back',{angle:180}),plate('east','Right',{angle:-90}),plate('obliqueRight','−47°',{angle:-47})],
   modes:[beauty,wire]},
  {id:'depth',name:'Depth',title:'Read the facial profile',
   copy:'Nano Banana estimates depth from a single portrait. On the right, brighter pixels are closer to the camera. Rotate the 3D head to see the actual contours of the fitted mesh.',
   label:'Depth estimate',plates:[plate('depth','Depth'),front],modes:[['Depth','Mesh depth'],beauty]},
  {id:'normals',name:'Normals',title:'Capture the small contours',
   copy:'Color encodes which way each surface faces. The camera maps guide a tangent-space texture that lets fine skin detail catch the light as the face moves.',
   label:'Surface direction',plates:[plate('normal','Camera'),plate('tangent','Baked UV',{mode:'Tangent'})],
   modes:[normal,['Tangent','Tangent'],beauty]},
  {id:'masks',name:'Masks',title:'Separate the features',
   copy:'The colored regions identify skin, lips, eye openings and brows. These boundaries guide the eye fit and help keep skin detail away from moving edges.',
   label:'Segmentation',plates:[plate('mask','Face mask'),front],modes:[['Albedo','Unlit'],beauty],
   legend:[['#ff544d','Skin'],['#39e36c','Lips'],['#6782ff','Eyes'],['#ffdf45','Brows']]},
  {id:'fit',name:'Mesh',title:'Fit the animation mesh',
   copy:'The Tripo sculpt gives us volume. Landmarks and surface fitting move a reusable mesh onto that shape, preserving the loops around the eyes and mouth for animation.',
   label:'Sculpt and registration',plates:[plate('sculpt','Tripo'),plate('fit','Fit',{mode:'Wire'}),plate('angular','Side fit',{angle:47})],modes:[['Clay','Clay'],wire,beauty]},
  {id:'projection',name:'Projection',title:'Where the colour comes from',
   copy:'Blue marks skin no camera has covered yet. Orbit the head as each pair of views adds colour.',
   label:'UV map',
   plates:[
     plate('coverage-front','Front',{camera:'face',angle:95,
       note:'The frontal camera can see the nose and part of each cheek. Blue marks the skin it cannot reliably see. Drag to turn the head.'}),
     plate('coverage-angle','+ 47°',{camera:'obliqueLeft',angle:95,
       note:'Two angled views fill the cheeks and temples. Nano Banana used the portrait and a rotated Tripo render to generate each view.'}),
     plate('coverage-side','+ Sides',{camera:'west',angle:95,
       note:'Profile cameras can see into the folds of both ears. The bake favours rays that meet the surface head on and rejects hidden points.'}),
     plate('coverage-rear','+ Back',{camera:'back',angle:95,
       note:'The rear view covers the back of the skull. Where available, elevated and overhead views fill the crown. These views infer details outside the portrait.'}),
     plate('uv','Final',{camera:'atlas',angle:95,
       note:'The final bake adds the identity portrait, Tripo colour and the full UV study. Border padding prevents seams as the texture shrinks.'})
   ],modes:[['Albedo','Unlit'],beauty,wire]},
  {id:'skin',name:'Skin',title:'Bake the skin onto the head',
   copy:'The front portrait anchors skin tone. Registered side views, the Tripo retexture and selected fine detail from a full UV image fill the rest of the head. Compare unlit color with the shaded result.',
   label:'Texture atlas',plates:[plate('uv','Color'),
     plate('surface-first','First pass',{surface:'first',caption:'First Tripo texture',note:'This colour came with the first reconstruction. Inspect the cheek and ear before switching to the second pass.'}),
     plate('surface-tripo','Retexture',{surface:'tripo',caption:'Tripo retexture',note:'Four calibrated images guide a second texture pass on the same Tripo model. Compare the projected result against the final skin colour.'}),
     plate('tangent','Normal',{mode:'Tangent'}),plate('orm','ORM',{note:'One texture packs ambient occlusion, roughness and metallic values into its red, green and blue channels. Skin uses zero metallic.'})],
   modes:[['Albedo','Unlit'],['Tangent','Tangent'],beauty]},
  {id:'lighting',name:'Lighting',title:'Trace light through skin',
   copy:'The warm areas mark thin regions where more light can pass through. Turn the light behind the ear and compare On and Off. The mesh and skin color stay fixed.',
   label:'Light transmission',plates:[plate('transmission','Ear'),plate('curvature','Face',{
     note:'Orange marks rounded ridges. Blue marks hollows. The shader uses these curves to soften the light around small features. Try rotating the light across the nose and cheeks.'}),
     plate('occlusion','Shade',{note:'Orange marks skin sheltered from the surrounding light. We cast 49 rays from each point on the neutral mesh to estimate the shade under the nose and around the lips.'})],
   modes:[['Beauty','On'],['Off','Off']]},
  {id:'motion',name:'Poses',title:'Give the face movement',
   copy:'The rig combines 52 facial controls. A closed-eye reference guides the lid texture, while a close-up study of the smile guides the shape and color of the visible upper teeth.',
   label:'Expression studies',plates:[plate('closed','Blink',{pose:'Blink',shot:'Eyes'}),plate('mouth-study','Teeth',{pose:'Stretch',shot:'Mouth'}),plate('mouth-mask','Crowns',{pose:'Stretch',shot:'Mouth'}),plate('compress','Compress',{pose:'Compress'}),plate('stretch','Stretch',{pose:'Stretch'})],
   modes:[beauty,wire]},
  {id:'wrinkles',name:'Wrinkles',title:'Bring out the creases',
   copy:'Move the pose slider to see creases form. Switch the detail off to isolate the movement of the mesh.',
   label:'Wrinkle detail',plates:[plate('zones','Four zones',{pose:'Compress'}),
     relief('neutral','Rest'),relief('closedSmile','Closed'),relief('gentle','Gentle'),relief('full','Smile'),relief('laugh','Laugh'),relief('compress','Squint'),
     relief('anger','Frown'),relief('surprise','Surprise'),relief('stretch','Stretch'),
     plate('compress-normal','Compress',{pose:'Compress',legacy:true}),plate('stretch-normal','Stretch',{pose:'Stretch',legacy:true})],
   modes:[['Beauty','On'],['Off','Off'],['Creases','Zones']],
   legend:[['#fa906e','Furrow'],['#73debe','Eyes'],['#70b4ff','Brow'],['#d699f5','Smile']]},
  {id:'hair',name:'Hair',title:'Follow the hair from the scalp',
   copy:'Four views isolate the hairstyle. Scripts trace the visible flow over the Tripo volume and grow individual hairs from the fitted head. Turn the head or change the wind to check the result.',
   label:'Nano Banana',plates:[
     plate('hair-views','Views',{shot:'Portrait'}),
     plate('hair-volume','Tripo',{shot:'Profile',caption:'Registered hair mesh',
       note:'The side projection shows the reconstructed volume. Guide curves follow its shape and attach to the actual head. The live groom can bend and turn with the wind.'}),
     plate('hair-normal','Normals',{shot:'Portrait',caption:'Estimated normals',
       note:'Colour changes reveal the direction of individual locks. The groom combines those cues across views wherever the visible strands line up.'}),
     plate('hair-depth','Depth',{shot:'Portrait',caption:'Relative depth',
       note:'The estimated depth helps locate edges between locks. The fitted head and the reconstructed volume provide the scale in millimetres.'}),
     plate('hair-flow','Flow',{shot:'Crown',caption:'Measured direction',
       note:'The lines show the direction of local hair texture. Strong readings are teal, weaker ones gold. The script combines them in 3D and decides which way each strand runs from the scalp.',
       legend:[['#64f2d4','Strong'],['#fdc776','Weak']]}),
     plate('hair-buzz','Buzz cut',{shot:'Hairline',mode:'Roots',caption:'Close-cut study',
       note:'A short cut on four views of the fitted head exposes the temples and nape. Compare the hairline with the root shading on the live mesh.'}),
     plate('hair-mask','Mask',{shot:'Profile',mode:'Roots',caption:'Proposed growth area',
       note:'Magenta marks the proposed scalp area. The fit combines the views, checks the original hairline and excludes the ear triangles before placing roots.'}),
     earPlate('Left'),earPlate('Right'),
     plate('hair-ends','Loose ends',{shot:'Profile',mode:'Traces',caption:'Projected guides',
       note:'Teal curves have support in two views. Gold curves use a nearby lock to estimate depth. Traces highlights the live hairs following these guides and any fine strands measured in the portrait.',
       legend:[['#07baa2','Two views'],['#eb8d2a','One view']]}),
     plate('hair-section','Tie',{shot:'Nape',caption:'Gathered hair',
       note:'The script finds the narrowest passage into a separate mass of hair. Compare its width in the two profiles. The circles show where the hair widens again.'}),
     plate('hair-wrap','Wrap',{shot:'Gather',caption:'Crosswise hair',
       note:'The script looks for a band of crosswise hair across the narrow opening. Cyan follows its centre. Gold marks the estimated width. Existing rooted guides follow this band.'}),
     plate('hair-turns','Turns',{shot:'Gather',caption:'Projected turns',
       note:'The teal paths follow the turn of the hair around the reconstructed volume. The script connects selected paths to the gathered hair and estimates the hidden return underneath.'}),
     plate('hair-cards','Atlas',{shot:'Crown',caption:'Hair card texture',
       note:'Each strip packs many fibres for the lower detail levels. Compare Cards with Groom at full detail to see how they approximate the individual hairs.'})
   ],modes:[['Groom','Groom'],['Traces','Traces'],['Roots','Roots'],['Guides','Guides'],['Pins','Pins'],['Cards','Cards']]},
  {id:'result',name:'Result',title:'See it all in motion',
   copy:'The same head now plays a sequence of blinks, smiles, speech and extreme expressions in real time. Orbit the model to compare the moving silhouette with the original concept.',
   label:'Starting image',plates:[concept,front],modes:[beauty,wire,['Creases','Zones']]}
]

const markup=`
<div class="pc-top">
  <div class="pc-wordmark"><img src="/mark.svg" alt=""> <b>THRUM</b><span>Making of</span></div>
  <div class="pc-cast" aria-label="Character"></div>
  <div class="pc-actions"><div class="pg-tabs" aria-label="Walkthrough mode"><button class="pg-choose">Pipeline</button><button class="pg-studies">Studies</button></div>
  <button class="pc-full" aria-label="Toggle full screen" title="Full screen"><svg><use href="#expand"/></svg></button>
  <button class="pc-close" aria-label="Close walkthrough" title="Close (Esc)"><span>Exit</span><svg><use href="#close"/></svg></button></div>
</div>
${guideMarkup}
<div class="pc-stage">
  <div class="pc-column">
    <div class="pc-meta"><span class="pc-label"></span><button class="pc-input" hidden>Input</button><button class="pc-expand" title="Enlarge image" aria-label="Enlarge image"><svg><use href="#expand"/></svg></button></div>
    <button class="pc-source" aria-label="Enlarge reference"><img alt=""></button>
    <div class="pc-options pc-plates"></div>
    <div class="pc-compact"><select aria-label="Source image"></select></div>
  </div>
  <div class="pc-column">
    <div class="pc-meta"><span class="pc-live">Live 3D</span>
      <label class="pc-finish switch" hidden>Hair<input type="checkbox" checked><i></i></label>
      <label class="pc-strength" hidden><span>Pose</span><input aria-label="Pose strength" type="range" min="0" max="100" value="100"><output>100%</output></label>
      <button class="pc-reset" title="Reset camera" aria-label="Reset demonstration camera"><svg><use href="#redo"/></svg></button>
    </div>
    <div class="pc-scene"></div>
    <div class="pc-options pc-modes"></div>
    <div class="pc-compact"><select aria-label="3D display"></select><button class="pc-short-play" aria-label="Pause animation"></button></div>
  </div>
</div>
<div class="pc-copy" aria-live="polite">
  <div><small class="pc-count"></small><h2></h2></div>
  <div><p></p><div class="pc-legend"></div></div>
</div>
<div class="pc-nav">
  <button class="pc-back" aria-label="Previous step"><svg viewBox="0 0 24 24"><path d="M15 5l-7 7 7 7"/></svg></button>
  <div class="pc-strip" aria-label="Process steps"></div>
  <button class="pc-next" aria-label="Next step"><svg viewBox="0 0 24 24"><path d="M9 5l7 7-7 7"/></svg></button>
</div>
<div class="pc-pending" hidden role="status">Loading study…</div>
<dialog class="pc-zoom" aria-label="Expanded process image"><button aria-label="Close image"><img alt=""><svg><use href="#close"/></svg></button></dialog>`

export function makeWalkthrough({studio,cast,changeSubject,restore}){
  const root=document.createElement('dialog')
  root.id='process'
  root.setAttribute('aria-label','Making of')
  root.innerHTML=markup
  document.body.appendChild(root)
  const $=selector=>root.querySelector(selector)
  const scene=$('.pc-scene'),source=$('.pc-source img'),zoom=$('.pc-zoom'),strip=$('.pc-strip')
  const pending=$('.pc-pending')
  const strength=$('.pc-strength input')
  strength.oninput=()=>{
    const relight=step?.id==='lighting'
    const progress=100*(strength.valueAsNumber-Number(strength.min))/(Number(strength.max)-Number(strength.min))
    $('.pc-strength output').value=strength.value+(relight?'°':'%')
    strength.style.setProperty('--fill',progress+'%')
    if(relight)studio.light('Raking',strength.valueAsNumber)
  }
  const [images,display]=root.querySelectorAll('.pc-compact select')
  images.onchange=()=>setPlate(step.plates[images.selectedIndex])
  display.onchange=()=>applyMode(display.value)
  $('.pc-full').hidden=!document.fullscreenEnabled
  $('.pc-full').onclick=()=>document.getElementById('fullscreen').click()
  const num=n=>String(n).padStart(2,'0')
  let saved,steps=[],studies=[],guide=[],guided=false,step,choice,mode,seconds=0,running=false,busy=false
  const finish=$('.pc-finish input')
  const path=makeGuide(root,i=>select(i))
  const open=()=>root.open
  const hairPlates=()=>cast.find(c=>c.id===studio.active.id)?.hair?.studies||{}
  const url=key=>{
    const base='/characters/'+studio.active.id+'/'
    if(key.startsWith('hair-'))return base+'hair/study/'+key+'.jpg?rev='+hairPlates()[key]
    if(key.startsWith('surface-'))return base+'surfaces/'+key.slice(8)+'.jpg'
    return base+(studio.active.info.references?.includes(key)?'':'process/')+key+'.jpg'
  }

  function button(label,fn,thumb){
    const b=document.createElement('button')
    b.type='button'
    if(thumb){
      const img=new Image()
      img.alt=''
      img.src=thumb
      b.append(img)
    }
    b.append(document.createTextNode(label))
    b.onclick=fn
    return b
  }
  function mark(parent,index){
    Array.from(parent.children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)))
  }
  function focusStep(){
    const b=!guided&&strip.children[steps.indexOf(step)]
    if(b)strip.scrollLeft=b.offsetLeft+b.offsetWidth/2-strip.clientWidth/2
    const cast=$('.pc-cast'),actor=cast.querySelector('[aria-pressed=true]')
    if(actor)cast.scrollLeft=actor.offsetLeft+actor.offsetWidth/2-cast.clientWidth/2
  }
  function resize(){
    if(!root.open||!step)return
    const w=scene.clientWidth,h=scene.clientHeight
    if(!w||!h)return
    studio.resize(0,0,w,h)
    reset()
    focusStep()
  }
  function reset(){
    if(step.id==='lighting')return studio.skinView(studio.active.info.skinStudies[choice.key])
    const portrait=step.task?.id==='init'||step.id==='result'
    const gathering=choice.key==='hair-ends'&&studio.active.hair?.profile.gather
    studio.preset(portrait?'Portrait':gathering?'Nape':choice.shot||'Face',false)
    if(choice.angle){
      studio.preset('Turn',false)
      studio.orbitAt(choice.angle*Math.PI/180)
    }
  }
  // Capture the active study in a local URL. Only keys available on the
  // next head are restored. Selecting a different step resets its controls.
  const linkKeys=['process','plate','pcMode','pcValue','pcInput','stage','pcHair']
  function remember(){
    if(!root.open||!choice)return
    const link=new URL(location.href),p=link.searchParams
    for(const k of linkKeys)p.delete(k)
    p.set('process',guided?'pipeline':step.id)
    if(guided)p.set('stage',step.task.id)
    if(!$('.pc-finish').hidden&&!finish.checked)p.set('pcHair','0')
    p.set('plate',choice.key)
    if(mode!==(choice.mode||step.modes[0][0]))p.set('pcMode',mode)
    if(!$('.pc-strength').hidden)p.set('pcValue',strength.value)
    if(cameraInput&&(choice.camera||choice.input))p.set('pcInput','1')
    if(link.href!==location.href)history.replaceState(null,'',link)
  }
  strength.onchange=remember
  const marker={Roots:'strands',Guides:'guides',Pins:'cards'}
  function liveLabel(){
    const hair=step.id==='hair'&&studio.active.hair
    const live=$('.pc-live')
    const kind=hair&&hair.roots&&hair.rootKind
    live.style.setProperty('--swatch',({strands:'#84fbe7',guides:'#ffc475',cards:'#9ecfff'})[kind]||'#8ee4bf')
    live.textContent=hair?.traces?hair.traceCount.toLocaleString('en')+' traced hairs':
      kind&&hair.rootCount?hair.rootCount.toLocaleString('en')+' '+
      ({strands:'strand roots',guides:'guide roots',cards:'card pins'})[kind]:'Live 3D'
  }
  function applyMode(id){
    mode=id
    const hair=step.id==='hair'&&studio.active.hair
    if(hair){
      if(marker[id])hair.rootKind=marker[id]
      hair.roots=!!marker[id]
      hair.fibres=(id==='Groom'||id==='Traces')&&!studio.active.level
      hair.traces=id==='Traces'
    }else if(restoreHair){
      studio.active.hair.roots=false
      studio.active.hair.fibres=!studio.active.level
      studio.active.hair.traces=false
    }
    liveLabel()
    strength.disabled=!!hair&&!!marker[id]
    if(hair)$('.pc-strength').hidden=strength.disabled
    description()
    display.value=id
    studio.active.surface.tissueMix.value=step.id==='lighting'&&id==='Off'?0:1
    studio.debug(hair||id==='Off'?'Beauty':id)
    mark($('.pc-modes'),step.modes.findIndex(([k])=>k===id))
    remember()
  }
  let cameraInput=false,projection=false,swap=0,restoreHair=null
  function endHair(){
    restoreHair?.()
    restoreHair=null
  }
  function description(){
    const detail=choice.study&&cameraInput
    const legend=mode==='Creases'||!choice.study?choice.legend||step.legend:detail?
      [['#f7995f','Valley'],['#73debe','Ridge']]:[]
    $('.pc-legend').replaceChildren(...(legend||[]).map(([color,label])=>{
      const tag=document.createElement('span')
      tag.style.setProperty('--swatch',color)
      tag.textContent=label
      return tag
    }))
    $('.pc-copy p').textContent=choice.study==='neutral'?
      'Some creases persist when the face relaxes. The rest map restores narrow lines that softened during projection. Compare On and Off.':choice.study?
      (detail?'The map shows changes from relaxed skin in the mesh UV layout. Move the pose slider to see the relief build.':
      'Each expression has its own creases. Select Relief to see what the bake extracted, then switch the detail off to compare the same 3D pose.'):
      choice.note||step.copy
  }
  function selectImage(){
    const input=choice.camera&&cameraInput
    const label=choice.study?(cameraInput?'Signed relief':'Pose study'):input?(choice.camera==='atlas'?'UV study':'Camera'):step.label
    $('.pc-input').hidden=!(choice.camera||choice.input)
    $('.pc-input').textContent=choice.study?(cameraInput?'Reference':'Relief'):input?'UV map':'Input'
    const caption=choice.caption||({curvature:'Surface curvature',occlusion:'Sheltered skin'})[choice.key]||label
    $('.pc-label').textContent=caption
    source.alt=studio.active.info.subject.name+' · '+caption+' · '+choice.name
    source.src=url(choice.input&&!cameraInput?choice.input:input?'camera-'+choice.camera:choice.key)
    description()
  }
  $('.pc-input').onclick=()=>{cameraInput=!cameraInput;selectImage();remember()}
  function setPlate(item,params=null){
    const keepOrbit=choice?.camera&&item.camera&&studio.active.id===root.dataset.subject
    choice=item
    const showHair=step.id==='hair'||(!$('.pc-finish').hidden&&finish.checked)
    $('.pc-strength').hidden=step.id!=='hair'&&step.id!=='lighting'&&(!item.pose||item.study==='neutral')
    if(step.id==='lighting'){
      strength.value=item.key==='transmission'?159:26
      strength.oninput()
    }
    if(params){
      cameraInput=params.get('pcInput')==='1'&&!!(item.camera||item.input)
      if(!$('.pc-strength').hidden&&params.has('pcValue')){
        const value=Number(params.get('pcValue'))
        if(Number.isFinite(value)&&value>=+strength.min&&value<=+strength.max){
          strength.value=String(value)
          strength.oninput()
        }
      }
    }
    root.dataset.subject=studio.active.id
    images.value=item.key
    selectImage()
    if(projection||item.camera||item.surface||showHair!==!!restoreHair){
      if(showHair&&!restoreHair){
        const hair=studio.active.hair
        restoreHair=hair.savePreview()
        hair.style=null
      }else if(!showHair)endHair()
      projection=!!(item.camera||item.surface)
      const request=++swap
      const key=item.surface||(item.key.startsWith('coverage-')?item.key:'combined')
      scene.setAttribute('aria-busy','true')
      studio.active.appearance(key,showHair).then(()=>{
        if(request!==swap)return
        scene.dataset.surface=showHair?'hair':key
        liveLabel()
        if(showHair)reset()
      }).catch(e=>{
        if(request===swap){
          console.error('Could not load study',e)
          scene.dataset.surface='unavailable'
          $('.pc-copy p').textContent='The matching 3D study could not load. Reload the viewer to fetch the latest build.'
        }
      }).finally(()=>{
        if(request===swap)scene.setAttribute('aria-busy','false')
      })
    }
    mark($('.pc-plates'),step.plates.indexOf(item))
    const requested=params?.get('pcMode')
    const supported=step.modes.some(([k])=>k===requested)
    const preferred=keepOrbit?mode:item.mode
    applyMode(supported?requested:step.modes.some(([k])=>k===preferred)?preferred:step.modes[0][0])
    if(!keepOrbit)reset()
  }
  finish.onchange=()=>{
    const current=mode
    setPlate(choice)
    applyMode(current)
  }
  function select(index,params=null){
    step=steps[index]
    cameraInput=false
    $('.pc-finish').hidden=!studio.active.hair||!(step.task?.id==='init'||step.id==='result')
    finish.checked=params?.get('pcHair')!=='0'
    const relight=step.id==='lighting',wind=step.id==='hair'
    strength.min=relight?-180:wind?-100:0
    strength.max=relight?180:100
    strength.setAttribute('aria-label',relight?'Light angle':wind?'Wind strength':'Pose strength')
    $('.pc-strength span').textContent=relight?'Light':wind?'Wind':'Pose'
    if(!relight){
      studio.light('Studio',0)
      strength.value=wind?Math.round(100*studio.active.hair.profile.wind):100
      strength.oninput()
    }
    seconds=0
    running=step.id==='result'
    $('.pc-count').textContent='STEP '+num(index+1)+'  /  '+num(steps.length)
    if(guided)path.show(step,index,steps.length)
    $('.pc-copy h2').textContent=step.title
    $('.pc-label').textContent=step.label
    $('.pc-plates').replaceChildren(...step.plates.map(p=>button(p.name,()=>setPlate(p))))
    $('.pc-modes').replaceChildren(...step.modes.map(([k,name])=>button(name,()=>applyMode(k))))
    images.replaceChildren(...step.plates.map(p=>new Option(p.name,p.key)))
    display.replaceChildren(...step.modes.map(([k,name])=>new Option(name,k)))
    const shortPlay=$('.pc-short-play')
    shortPlay.hidden=!running
    if(running){
      const play=button('Pause',toggle)
      function toggle(){
        running=!running
        play.textContent=running?'Pause':'Play'
        sync()
      }
      function sync(){
        shortPlay.innerHTML=running?'<svg><use href="#pause"/></svg>':'<svg><use href="#play"/></svg>'
        shortPlay.setAttribute('aria-label',running?'Pause animation':'Play animation')
      }
      shortPlay.onclick=toggle
      sync()
      play.className='pc-play'
      $('.pc-modes').appendChild(play)
    }
    $('.pc-back').disabled=index===0
    $('.pc-next').disabled=index===steps.length-1
    mark(strip,index)
    focusStep()
    const requested=step.plates.find(p=>p.key===params?.get('plate'))
    setPlate(requested||(!guided&&step.plates.find(p=>p.study==='full'))||step.plates[0],params)
    $('.pc-plates').scrollLeft=$('.pc-modes').scrollLeft=0
    if(requested){
      const plates=$('.pc-plates'),current=plates.querySelector('[aria-pressed=true]')
      plates.scrollLeft=current.offsetLeft+current.offsetWidth/2-plates.clientWidth/2
    }
  }
  function deck(useGuide,key,params){
    guided=useGuide&&guide.length>0
    root.classList.toggle('guided',guided)
    $('.pg-tabs').hidden=!guide.length
    mark($('.pg-tabs'),guided?0:1)
    steps=guided?guide:studies
    const i=steps.findIndex(s=>(guided?s.task.id:s.id)===key)
    select(Math.max(0,i),i<0?null:params)
    root.scrollTop=0
    resize()
  }
  $('.pg-choose').onclick=()=>{
    if(guided||busy)return
    const dest=stageFor(step.id,choice.key,guide)
    deck(true,dest.task.id,new URL(location.href).searchParams)
  }
  $('.pg-studies').onclick=()=>{
    if(!guided||busy)return
    deck(false,step.id,new URL(location.href).searchParams)
  }
  function move(delta){
    const i=steps.indexOf(step)+delta
    if(i>=0&&i<steps.length)select(i)
  }
  $('.pc-back').onclick=()=>move(-1)
  $('.pc-next').onclick=()=>move(1)
  $('.pc-reset').onclick=reset
  $('.pc-expand').onclick=$('.pc-source').onclick=()=>{
    $('.pc-zoom img').src=source.src
    $('.pc-zoom img').alt=source.alt
    zoom.showModal()
  }
  $('.pc-zoom button').onclick=()=>zoom.close()
  root.oncancel=e=>{e.preventDefault();close()}
  $('.pc-close').onclick=close
  for(const item of cast){
    const b=button(item.name,async()=>{
      if(busy||item.id===studio.active.id)return
      await load(item.id,guided?'pipeline':step.id)
    },'/characters/'+item.id+'/thumb.jpg')
    $('.pc-cast').appendChild(b)
  }

  async function load(id,requestedChapter){
    busy=true
    pending.hidden=false
    try{
      endHair()
      ++swap
      scene.setAttribute('aria-busy','false')
      scene.dataset.surface='combined'
      studio.active.surface.tissueMix.value=1
      if(studio.active.id!==id)await changeSubject(id)
      const active=studio.active
      if(!window.ready||active.id!==id)throw Error('Character could not be loaded')
      const names=await fetch('/characters/'+id+'/process/index.json')
        .then(r=>r.ok?r.json():[]).catch(()=>[])
      const available=new Set([...(active.info.references||['concept','front']),...names])
      for(const key of active.info.surfaces||[])available.add('surface-'+key)
      if(active.hair)for(const key of Object.keys(hairPlates()))available.add(key)
      studies=chapters.filter(s=>(s.id==='hair'?active.hair&&hairPlates()['hair-cards']:available.has(s.plates[0].key))&&
        (s.id!=='lighting'||active.info.skinStudies?.[s.plates[0].key]))
        .map(s=>({...s,modes:s.id==='hair'?s.modes.filter(([k])=>{
          if(k==='Traces')return !active.level&&cast.find(c=>c.id===id)?.hair?.strands?.observed>0
          if(k==='Guides'||k==='Pins')return !active.level&&!!cast.find(c=>c.id===id)?.hair?.anchors
          return k!=='Cards'||!active.level
        }).map(pair=>active.level&&pair[0]==='Roots'?['Roots','Card pins']:pair):s.modes,
          plates:s.plates.filter(p=>available.has(p.key)&&(!p.input||available.has(p.input))
          &&(s.id!=='lighting'||active.info.skinStudies?.[p.key])
          &&(!p.legacy||!available.has('relief-full')))}))
      if(!studies.length)throw Error('No process plates')
      const actor=cast.find(c=>c.id===id)
      const route=actor?.pipeline
      const chapter=key=>studies.find(s=>s.id===key)
      if(route?.concept==='import'&&chapter('concept')){
        chapter('concept').label='Imported portrait'
        chapter('concept').copy='The imported portrait supplies the likeness. Nano Banana makes a neutral study with the scalp uncovered so we can fit the eyes, cheek outline and jaw.'
      }
      if(route?.registeredUV){
        const projection=chapter('projection')
        if(projection)projection.plates=projection.plates.map(p=>p.key==='uv'?{...p,
          note:'Six registered views supply colour for a local UV bake. The neutral portrait anchors the centre of the face. The template fills areas the cameras cannot see.'}:p)
        const skin=chapter('skin')
        if(skin){
          skin.copy=route.pigment?
            'The original portrait supplies local skin colour where the two masks agree. The neutral study anchors the lighting. Switch to Unlit to inspect freckles separately from relief.':
            'Registered views supply the UV colour locally. Switch to Unlit to inspect colour separately from relief.'
          if(available.has('surface-direct'))skin.plates.splice(1,0,
            plate('surface-direct','Local UV',{surface:'direct',caption:'Registered cameras',
              note:'This local bake weights colour by visibility and surface direction. Compare the cheeks, temple and ears against the finished texture.'}))
        }
      }
      if(route?.compact&&chapter('wrinkles')){
        chapter('wrinkles').copy='The neutral face, blink, squint and wide smile provide the skin detail. The other poses borrow that detail according to the movement of the cheek, brow or chin.'
      }
      guide=buildSteps(actor,active.info,studies)
      if(guide.length)path.populate(guide,actor,active.info)
      await active.appearance('combined',false)
      active.surface.divider.value=-1
      studio.light('Studio',0)
      mark($('.pc-cast'),cast.findIndex(c=>c.id===id))
      if(document.activeElement?.closest('.pc-cast'))$('.pc-cast [aria-pressed=true]').focus({preventScroll:true})
      strip.replaceChildren(...studies.map((s,i)=>button(s.name,()=>select(i),url(s.plates[0].key))))
      const params=new URL(location.href).searchParams
      const showGuide=(!requestedChapter||requestedChapter==='pipeline')&&!!guide.length
      deck(showGuide,showGuide?params.get('stage')||'init':requestedChapter,params)
    }catch(error){
      console.error(error)
      busy=false
      close()
    }finally{
      busy=false
      pending.hidden=true
    }
  }
  async function show(chapter){
    if(root.open||!window.ready)return
    saved=studio.saveCamera()
    root.showModal()
    scene.appendChild(studio.canvas)
    await load(studio.active.id,chapter)
  }
  function close(){
    if(!root.open||busy)return
    endHair()
    studio.active.surface.tissueMix.value=1
    choice=null
    cameraInput=false
    projection=false
    ++swap
    scene.setAttribute('aria-busy','false')
    if(zoom.open)zoom.close()
    if(path.dialog.open)path.dialog.close()
    root.close()
    document.body.insertBefore(studio.canvas,document.getElementById('ui'))
    studio.restoreCamera(saved)
    const link=new URL(location.href)
    for(const k of linkKeys)link.searchParams.delete(k)
    history.replaceState(null,'',link)
    restore()
  }
  function draw(dt){
    if(busy||!step)return
    if(running)seconds=(seconds+dt)%duration.Reel
    if(step.id==='result'){
      studio.drive('Reel',seconds/duration.Reel,1,1)
      const hair=studio.active.hair
      if(hair?.visible)hair.update(running?dt:0,hair.profile.wind,1,true)
    }
    else if(step.id==='hair'){
      studio.apply({},null,1,0)
      studio.active.hair.update(dt,strength.valueAsNumber/100,1,false)
    }
    else if(choice.study)studio.apply(studyFrame(choice.study,strength.valueAsNumber/100),null,mode==='Off'?0:1,0)
    else if(choice.pose)studio.drive(choice.pose,peak[choice.pose],mode==='Off'?0:1,0,strength.valueAsNumber/100)
    else {
      studio.apply({},null,0,0)
      if(restoreHair)studio.active.hair.update(0,0,1,false)
    }
    studio.render()
  }
  function keydown(e){
    if(path.dialog.open){
      if(e.key.toLowerCase()==='p'){e.preventDefault();path.dialog.close()}
      return
    }
    if(zoom.open){
      if(e.key.toLowerCase()==='p'){e.preventDefault();zoom.close()}
      return
    }
    if(busy)return
    const k=e.key.toLowerCase()
    if(k==='p'&&e.repeat)return
    if(e.target.matches('select,input')&&!['p','escape','w'].includes(k))return
    if(k==='p'||k==='escape')close()
    else if(k==='arrowleft')move(-1)
    else if(k==='arrowright')move(1)
    else if(k==='home')select(0)
    else if(k==='end')select(steps.length-1)
    else if(k==='w'&&['wrinkles','lighting'].includes(step.id))applyMode(mode==='Off'?'Beauty':'Off')
    else if(k===' '&&step.id==='result'&&!e.target.matches('button:focus-visible'))$('.pc-play').click()
    else return
    e.preventDefault()
  }
  new ResizeObserver(()=>{if(root.open&&!busy)resize()}).observe(scene)
  return {open,show,draw,keydown,resize}
}
