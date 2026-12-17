// Follow thrum.py create's public plan. The viewer is a reader. No commands,
// prompts, capture endpoints or private job records are read from the subject.
const face='thrum-face-review',hair='thrum-hair-review'
const styles={reference:'reference hairstyle',curls:'curly bob',swept:'swept hair',crop:'crop',knot:'low knot'}
const local='Local only'
const nano='Nano Banana 3 · Gemini API'
const studio='Tripo Studio · MCP'
const roles=(name,title,chapter,plates,files,script,provider,service,skill,review,output)=>
  ({name,title,chapter,plates,files,script,provider,service,skill,review,output})

export function routeDetails(actor,info){
  const route=actor.pipeline
  const fitted=!!info.fitting
  const has=id=>route.steps.some(s=>s.id===id)
  const groom=has('hair')
  const cut=styles[actor.hair?.style]||'groom'
  const measured=has('hair-volume')
  const roots=actor.hair?.anchors
  const hasStudy=k=>!!actor.hair?.studies?.[k]
  const tie=hasStudy('hair-section')
  const maps=hasStudy('hair-depth')&&hasStudy('hair-normal')
  const counts=roots?`${roots.guides.toLocaleString('en')} editable guides drive ${roots.strands.toLocaleString('en')} individually rooted hairs.`:'One set of guides drives the individual hairs.'
  const clips=Object.keys(info.clips||{}).length
  const levels=Object.keys(info.levels||{}).length
  const concept=route.concept==='nano'?'Nano Banana generated this starting image. A supplied portrait can also start a build.':
    route.concept==='import'?'This build starts with an imported portrait. The planning command reads its header and keeps the image local.':
    'The planning command reads the portrait locally. The source of this concept was not recorded.'
  return {
    init:roles('Portrait & plan','Start with one portrait','concept',['concept','front'],
      ['thrum.py','pipeline/workflow.py'],
      'Choose a new ID and a recipe. The plan lists missing inputs. Import prepares a square sRGB portrait and records the image hash.',
      local,concept,face,
      'Compare the concept with the live head. Note stable marks, eye spacing, jaw shape and the silhouette to check from other angles.',
      'concept.png · recipe.json'),
    capture:roles('Reference views','Make a neutral reference set','angles',['views','front','west','back','east'],
      ['pipeline/extract.py','pipeline/landmarks.py','pipeline/banana.py'],
      'Split the turnaround into four ordered views. MediaPipe runs locally to locate up to 478 facial landmarks and saves them with each image hash.',
      nano,info.subject.faceOnly?
        'The portrait guides a neutral face, a turnaround, expression studies, masks, depth, normals and eye and mouth details.':
        'The portrait guides face studies, a turnaround, masks, depth, normals and details of the eyes, mouth, hairline and clothing.',
      face,'Compare both profiles with the neutral face. Check turn direction, brow height and nose shape. Flag a drifting identity before it reaches the sculpt.',
      'front.png · views.png · *.points.json'),
    'hair-mask':roles('Portrait mask','Find the visible hairline','concept',['concept','front'],
      ['pipeline/extract.py','pipeline/hair_fit.py',...(route.pigment?['pipeline/portrait_pigment.py']:[])],
      route.pigment?'The mask protects the hairline, eyes and lips during colour transfer. Align the two faces by landmarks and keep only local skin detail where both masks agree.':
        'Read the colour boundary against the measured eye span. This optional frontal reference helps place the temple corners.',
      nano,'The concept goes to the image model for a colour mask of visible hair. A separate scalp study can cover the hidden sides and nape.',
      hair,'Check whether a fringe covers the actual growth line. Keep uncertain corners open for the fitted scalp views.',
      'hairmask.png'),
    target:roles('Head sculpt','Recover the volume of the head','fit',['sculpt','fit','angular'],
      ['pipeline/studio.mjs','pipeline/register.py'],
      'Prepare front, left, rear and right images in order. The adapter tracks the job and saves a GLB. The next local pass aligns the sculpt to the eyes.',
      studio,'A multiview reconstruction gives the head depth and a first texture. The reusable face mesh will take its shape from this sculpt.',
      face,'Orbit the clay head. Compare forehead, ears, jaw corner and neck across both sides. A hidden surface is a reconstruction, even when it looks convincing.',
      'target.glb'),
    angles:roles('Camera views','Cover the cheeks, ears and nape','projection',['coverage-angle','coverage-side','coverage-rear','coverage-front','uv'],
      ['pipeline/views.py','pipeline/side_normals.py',route.registeredUV?'pipeline/registered_atlas.py':'pipeline/uv_capture.py','pipeline/projector.py'],
      'Render guides from the aligned sculpt. At bake time, project only visible pixels onto the skin. Blue shows the areas still missing at each step.',
      nano,route.registeredUV?'Six views and five side normal maps guide a local texture bake. The original UV guide fills areas with poor coverage.':
        'The neutral portrait and camera guides produce six views, surface normals and a proposed flat texture. Use Input to inspect a source view.',
      face,'Across two views, follow the same ear fold or cheek mark. Check whether a ridge comes from a shadow in the image or a fold in the mesh.',
      'scan/*.png · scan/directUV.png'),
    retexture:roles('Retexture','Compare the two texture passes','skin',['surface-tripo','surface-first','uv'],
      ['pipeline/studio.mjs','pipeline/projector.py'],
      'Reuse the reconstructed model, save the second texture and register it with the skin bake. Compare the first pass with the final colour atlas.',
      studio,'Four new cardinal views go back to the same Studio model for an optional texture pass. The oblique views stay available for local projection.',
      face,'Compare unlit colour across cheek, hairline and ear. A seam that follows a camera boundary is a reason to check colour transfer.',
      'retexture.glb'),
    'fit-capture':roles('Performance studies','Study the face in motion','wrinkles',['relief-full','relief-neutral','relief-laugh','relief-compress','relief-stretch','zones'],
      ['pipeline/fit_capture.py','pipeline/oral_capture.py','pipeline/eye_capture.py','pipeline/pinna_capture.py'],
      fitted?`The fitted set has ${info.fitting.cameras} cameras and ${info.fitting.poses} pose studies. Split the speech sheets and pair each observation with its landmarks and surface fields.`:
        'Match each expression to the neutral head and prepare the local measurements.',
      nano,'Extra camera guides and portraits produce neutral views, expressions, speech shapes and close studies of teeth, lids and ears.',
      face,'Move the pose slider. Compare the same mouth corner, lash line or brow across two frames. Use Relief to distinguish a crease from a change of colour.',
      'scan/ · performance/'),
    'hair-views':roles('Hair references','Isolate the hairstyle','hair',['hair-views','hair-flow','hair-normal','hair-depth'],
      ['pipeline/hair_reference.py','pipeline/hair_field.py','pipeline/hair_orientation.py'],
      'Split the sheet into front, side, back and opposite side. Trace local hair direction at several scales.'+
        (maps?' Use agreeing map gradients where the photo has too little texture.':' Keep the original colour pixels for fine strands.'),
      nano,maps?'The concept guides a hair-only turnaround. Each crop supplies a normal and depth estimate. These estimates can disagree at wisps and edges.':
        'One request turns the portrait into a four-view sheet of the hair alone. The Studio volume supplies the depth for fitting.',
      hair,'Compare the part, length, ear openings and nape across views. Check for stray face pixels and clipped tips before reconstructing the shape.',
      maps?'hair/views.png · four map pairs':'hair/views.png · four Studio crops'),
    'hair-volume':roles('Hair volume','Trace the shape of the locks','hair',['hair-volume','hair-flow','hair-views'],
      ['pipeline/studio.mjs','pipeline/hair_volume.py','pipeline/hair_reconstruction.py','pipeline/hair_streams.py'],
      'Fit the scan to the actual head and portrait. Hide surfaces behind the head. Combine visible directions across cameras and follow each path both ways to find a plausible root.',
      studio,'The four isolated hair images go to a separate multiview reconstruction. The result is a static shape reference for the groom.',
      hair,'Compare the side projection with the live profile. Check the overall silhouette and the space around each ear before trusting an individual clump.',
      'hair/volume.glb'),
    rebuild:roles('Fit, bake & rig','Fit a reusable animation mesh','fit',['fit','angular','sculpt'],
      ['pipeline/build.py','pipeline/conform.py',...(route.compact?['pipeline/compact_fit.py','pipeline/strain.py','scripts/motion_prior.py']:[]),
        ...(route.pigment?['pipeline/portrait_pigment.py']:[]),'pipeline/multifit.py','pipeline/projector.py','pipeline/blender_faces.py'],
      `Fit the template to the sculpt, project skin and rig the eyes and mouth. The exporter builds ${levels} detail levels and ${clips} animation clips.`,
      'Blender · local',route.compact?'The neutral solve uses five views and checks two more. Four poses have images. A shared motion template estimates the other 15. Creases come from this character’s own images.':
        fitted?'A calibrated fit uses the camera studies and reserves the oblique pair for comparison. Blender reduces geometry and can save an editable scene.':
        'The basic fit uses the template, sculpt and stored observations. Blender reduces geometry and can save an editable scene.',
      face,'Switch between Clay and Wireframe. Look for uninterrupted loops at the eyelids and lips. Compare each silhouette with the reference from that angle.',
      'face.glb · lod*.glb'),
    'hair-roots':roles('Scalp fit','Locate the roots on this head','hair',['hair-left','hair-right','hair-buzz','hair-mask'],
      ['pipeline/hair_growth.py','pipeline/hair_anatomy.py','pipeline/hair_fit.py','pipeline/hair_anchors.py'],
      'Fit a growth area to the clipped views and portrait. Exclude ear triangles, space the roots by skin area and attach each one to a triangle on the animated head.',
      nano,'The fitted sheet and concept guide a close-cut turnaround. A second request marks likely hair growth in magenta on the new sheet.',
      hair,'Check both ears. Red shows where we rejected the mask. Cyan dots are strand roots. Compare Guides and Pins to see which points an artist edits and which hold cards.',
      'hair/scalp-buzz.png · scalp-mask.png'),
    hair:roles('Groom & motion',`Build the ${cut} from guides`,'hair',['hair-ends','hair-section','hair-wrap','hair-turns','hair-cards','hair-flow'],
      [...(measured?['pipeline/hair_streams.py','pipeline/hair_forehead.py','pipeline/hair_wisps.py','pipeline/hair_layers.py',
        'pipeline/hair_strokes.py','pipeline/hair_ridges.py','pipeline/hair_tails.py','pipeline/hair_tufts.py','pipeline/hair_coverage.py',
        ...(route.photographic?['pipeline/hair_drape_edge.py','pipeline/hair_profile_lock.py','pipeline/hair_palette.py']:[]),
        ...(tie?['pipeline/hair_sections.py','pipeline/hair_wrap.py','pipeline/hair_coils.py']:[])]:['pipeline/hair_guides.py']),
        'pipeline/hair_strands.py','pipeline/hair_cards.py','pipeline/hair_blender.py','web/strands.js'],
      measured?(tie?'Follow the visible turns through a measured tie. ':'Pair loose ends across views and fit strand density. ')+counts:
        'Comb a local preset over the fitted scalp and check every path against the head. '+counts,
      'Blender · local','Comb the guides and save cuts in Blender. Full detail draws the same individual hairs with wind and head-turn inertia. Lower levels use textured cards.',
      hair,hasStudy('hair-ends')?'Use Traces at full detail to compare loose ends with the images. Reverse the wind and check for gaps or hair entering the ears.':
        'Reverse the wind and orbit over the part. Watch for gaps at the crown and hair entering an ear.',
      'hair/guides.npz · roots.bin · strands.bin · lod*.glb'),
    verify:roles('Geometry checks','Test contact through motion','motion',['closed','mouth-study','mouth-mask','compress','stretch'],
      ['thrum.py','scripts/check_eyes.py','scripts/check_bite.py',...(groom?['scripts/hair_intersections.py','scripts/hair_motion.py','scripts/hair_gpu.py']:[])],
      groom?'Validate every mesh level. Check eye and mouth contact, hair pins, skin crossings and wind. A failed geometry check stops the staged build.':
        'Validate every mesh level. Test eye margins, mouth contact, jaw motion and recorded geometry against the exported files.',
      local,'The validator reads the actual assets. A Blender scene, when included, is reopened for checks. Each report belongs to a specific set of files.',
      face,'Inspect motion between poses. Compare clay with colour when a line is ambiguous. A convincing still cannot overrule a collision or a stale file hash.',
      'checks/'),
    review:roles('Visual review','Decide which evidence to keep','wrinkles',['relief-full','relief-neutral','relief-gentle','relief-laugh','zones'],
      ['pipeline/review.py','pipeline/retry.py',...(groom?['scripts/hair_review.py','scripts/hair_reprojection.py']:[])],
      'Assemble side-by-side sheets and identify missing, blocked or uncertain observations. A recorded decision is tied to both the image and the build.',
      local,'Review can use the existing files offline. A retry plan lists affected inputs. An authorised replacement uses a separate candidate and can incur new charges.',
      face,'Name the feature and two views. Recommend retain, replace or escalate and explain the uncertainty. Check whether several subjects point to one shared script issue.',
      'review/review.json · review sheets'),
    publish:roles('Viewer & delivery','Play the finished character','result',['concept','front'],
      ['pipeline/workflow.py','pipeline/studies.py','web/studio.js','scripts/package.py'],
      'Promote the checked candidate and refresh the character catalog. A failed build leaves the previous published viewer in place.',
      'Three.js · local','The browser loads the selected mesh and textures from the viewer. Changing the character or playing the Reel makes no calls to the capture services.',
      groom?hair:face,groom?'Watch the silhouette during a turn. Check the ears, nape and collar with the intended style and outfit. Report any open art questions alongside the measurements.':
        'Check the moving likeness at portrait distance and in close-up. Flag unresolved visual questions even when geometry checks pass.',
      'characters/catalog.json · viewer files')
  }
}

// Keep the plan and the image collection independent. A basic rig can lack
// coverage plates, pose relief, a Studio texture or any of the hair studies.
export function buildSteps(actor,info,studies){
  if(actor.pipeline?.version!==1||!actor.pipeline.steps?.length||!studies.length)return []
  const details=routeDetails(actor,info)
  return actor.pipeline.steps.flatMap(item=>{
    if(!Object.hasOwn(details,item.id))return []
    const data=details[item.id]
    const source=studies.find(s=>s.id===data.chapter)||
      studies.find(s=>s.id==='concept')||studies[0]
    const match=data.plates.map(key=>source.plates.find(p=>p.key===key)).filter(Boolean)
    const plates=match.length?match:source.plates
    const task={...data,id:item.id,images:item.images||0,studio:item.studio||0}
    // Inside the timeline, keep the same reference and demonstration controls
    // as Studies. The current stage selects its own first image.
    return [{...source,plates,task,name:data.name,title:data.title}]
  })
}

export function stageFor(study,plate,guide){
  const candidates=guide.filter(s=>s.id===study)
  const primary=candidates.find(s=>s.plates[0].key===plate)
  const preferred={concept:'init',angles:'capture',depth:'capture',normals:'capture',masks:'capture',
    fit:'rebuild',projection:'angles',skin:'rebuild',lighting:'rebuild',motion:'verify',
    wrinkles:'fit-capture',hair:'hair',result:'publish'}[study]
  return primary||candidates.find(s=>s.plates.some(p=>p.key===plate))||
    guide.find(s=>s.task.id===preferred)||candidates[0]||guide[0]
}

export function planCommand(actor,info){
  if(!/^[a-z][a-z0-9_-]{0,62}$/.test(actor.id))throw Error('Missing subject ID')
  const ids=new Set(actor.pipeline.steps.map(s=>s.id))
  const args=['python thrum.py create new_character --image portrait.png']
  if(actor.pipeline.photographic||actor.pipeline.compact)args.push('--photographic')
  if(!info.subject.faceOnly)args.push('--recipe templates/recipe-wardrobe.json')
  args.push(ids.has('fit-capture')?'--fitted':'--basic')
  if(!ids.has('retexture'))args.push('--skip-retexture')
  if(ids.has('hair')&&Object.hasOwn(styles,actor.hair?.style)){
    args.push('--hair',ids.has('hair-volume')?'recipe':actor.hair.style)
    for(const key of ['hair-mask','hair-views','hair-roots']){
      if(key==='hair-mask'&&(actor.pipeline.photographic||actor.pipeline.compact))continue
      const maps=actor.hair?.studies?.['hair-normal']&&actor.hair?.studies?.['hair-depth']
      if(ids.has(key))args.push(key==='hair-views'?(maps?'--hair-study':'--hair-study-rgb'):'--'+key)
    }
  }
  return [...args,'--plan'].join(' ')
}

const icon=(path)=>`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${path}"/></svg>`
const arrow=icon('M5 12h14m-6-6 6 6-6 6')
const symbol={
  script:icon('M7 6l-6 6 6 6M17 6l6 6-6 6M14 3l-4 18'),
  service:icon('M6 19a5 5 0 0 1-1-9.9 7 7 0 0 1 13.6 1.1A4.5 4.5 0 0 1 18 19ZM12 10v6m-3-3 3-3 3 3'),
  tool:icon('M3 4h18v13H3zM12 17v4M8 21h8'),
  agent:icon('M1.5 12Q12 -3 22.5 12Q12 27 1.5 12M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0')
}
export const guideMarkup=`
  <aside class="pg-side" aria-label="Build order">
    <div class="pg-heading">Build order</div>
    <div class="pg-order"></div>
    <button class="pg-total" aria-label="See the build plan"><span>Fresh plan ${arrow}</span><strong></strong></button>
  </aside>
  <div class="pg-heading-row">
    <div class="pg-titles"><small></small><h2></h2></div>
    <select aria-label="Build stage"></select>
    <div class="pg-taps">
      <button class="pg-more" aria-label="Stage details">Details</button>
      <button class="pg-prev" aria-label="Previous build stage">${arrow}</button>
      <button class="pg-next" aria-label="Next build stage">${arrow}</button>
    </div>
  </div>
  <div class="pg-notes" aria-live="polite">
    <div class="pg-script"><h3>${symbol.script} Scripted</h3><b></b><p></p></div>
    <div class="pg-service"><h3></h3><b></b><p></p></div>
    <div class="pg-agent"><h3>${symbol.agent} Agent review</h3><b></b><p></p></div>
  </div>
  <dialog class="pg-details" aria-label="Stage details and request plan">
    <div class="pg-sheet">
      <button class="pg-dismiss" aria-label="Close details"><svg><use href="#close"/></svg></button>
      <small></small><h2></h2>
      <div class="pg-code"><h3>Scripts in this stage</h3><div></div></div>
      <div class="pg-output"><h3>Output</h3><code></code></div>
      <div class="pg-brief"><h3>Review instructions</h3><code></code><p></p></div>
      <div class="pg-plan"><h3>Plan a new character</h3><strong></strong>
        <p>These are image outputs and Studio jobs for a fresh build from a portrait, before retries. Cached inputs can reduce requests to zero. This viewer reads local files.</p>
        <pre><code></code></pre>
        <p>Use an unused ID and your portrait path in the project workspace. The plan reads inputs without writing files or calling providers. Capture needs separate authorisation.</p>
        <button class="pg-copy">Copy plan command</button>
      </div>
    </div>
  </dialog>`

const number=x=>String(x).padStart(2,'0')
const work=t=>t.images?`${t.images} image${t.images===1?'':'s'}`:t.studio?'1 Studio job':'Local'

export function makeGuide(root,select){
  const get=q=>root.querySelector(q)
  const menu=get('.pg-order'),stage=get('.pg-heading-row select'),dialog=get('.pg-details')
  const copy=get('.pg-copy')
  stage.onchange=()=>select(stage.selectedIndex)
  get('.pg-prev').onclick=()=>select(stage.selectedIndex-1)
  get('.pg-next').onclick=()=>select(stage.selectedIndex+1)
  function details(plan){
    copy.textContent='Copy plan command'
    dialog.showModal()
    dialog.scrollTop=plan?dialog.scrollHeight:0
    if(plan)copy.focus({preventScroll:true})
  }
  get('.pg-more').onclick=()=>details(false)
  get('.pg-total').onclick=()=>details(true)
  get('.pg-dismiss').onclick=()=>dialog.close()
  dialog.onclick=e=>{if(e.target===dialog)dialog.close()}
  copy.onclick=async()=>{
    const cmd=get('.pg-plan code')
    try{
      await navigator.clipboard.writeText(cmd.textContent)
      copy.textContent='Copied'
    }catch{
      const range=document.createRange()
      range.selectNodeContents(cmd)
      const selected=window.getSelection()
      selected.removeAllRanges()
      selected.addRange(range)
      copy.textContent='Command selected'
    }
  }
  function populate(guide,actor,info){
    const tasks=guide.map(s=>s.task)
    const total=k=>tasks.reduce((sum,t)=>sum+t[k],0)
    const budget=`${total('images')} images · ${total('studio')} Studio job${total('studio')===1?'':'s'}`
    get('.pg-total strong').textContent=get('.pg-plan strong').textContent=budget
    get('.pg-plan code').textContent=planCommand(actor,info)
    menu.replaceChildren()
    stage.replaceChildren()
    for(const [i,t] of tasks.entries()){
      const b=document.createElement('button')
      b.type='button'
      b.dataset.stage=t.id
      b.dataset.action=t.studio?'tripo':t.images?'nano':'local'
      const n=document.createElement('span')
      n.textContent=number(i+1)
      const label=document.createElement('span')
      label.textContent=t.name
      b.title=t.provider+' · '+work(t)
      b.append(n,label)
      b.onclick=()=>select(i)
      menu.append(b)
      stage.add(new Option(number(i+1)+'   '+t.name,t.id))
    }
  }
  function show(step,i,count){
    const t=step.task
    const status=`Stage ${number(i+1)} / ${number(count)}   ·   ${work(t)}`
    stage.value=t.id
    get('.pg-prev').disabled=i===0
    get('.pg-next').disabled=i===count-1
    get('.pg-titles small').textContent=get('.pg-sheet small').textContent=status
    get('.pg-titles h2').textContent=get('.pg-sheet h2').textContent=t.title
    for(const b of menu.children){
      if(b.dataset.stage===t.id)b.setAttribute('aria-current','step')
      else b.removeAttribute('aria-current')
    }
    menu.children[i].scrollIntoView({block:'nearest'})
    get('.pg-script b').textContent=t.files[0].split('/').pop()
    get('.pg-script p').textContent=t.script
    const remote=t.images||t.studio
    get('.pg-service h3').innerHTML=remote?symbol.service+' Third-party service':symbol.tool+' Local tools'
    get('.pg-service b').textContent=t.provider===local?'No service request':t.provider
    get('.pg-service p').textContent=t.service
    get('.pg-agent b').textContent=t.skill
    get('.pg-agent p').textContent=t.review
    get('.pg-output code').textContent=t.output
    get('.pg-code div').replaceChildren(...t.files.map(path=>{
      const code=document.createElement('code')
      code.textContent=path
      return code
    }))
    get('.pg-brief code').textContent='.agents/skills/'+t.skill+'/SKILL.md'
    get('.pg-brief p').textContent=t.review+' These are instructions for a reviewer. The build does not automatically run a skill or record a decision.'
  }
  return {populate,show,dialog}
}
