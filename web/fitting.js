import './fitting.css'
import * as T from 'three'
import {studyFrame} from './poses.js'

const poses={neutral:'Neutral',closedSmile:'Closed smile',gentle:'Gentle smile',full:'Full smile',laugh:'Laugh',stretch:'Stretch',parted:'Parted lips',jaw:'Open jaw',pucker:'Pucker',blink:'Blink',surprise:'Surprise',anger:'Anger',compress:'Compress',A:'Speech · A',E:'Speech · E',O:'Speech · O',U:'Speech · U',F:'Speech · F',M:'Speech · M'}
const cameras={front:'Front',oblique:'Three-quarter',profile:'Profile'}
const sections={match:'Performance',surface:'Registration',anatomy:'Anatomy'}
const scans={front:'Original front',face:'Scan front',left30:'30° left',right30:'30° right',obliqueLeft:'47° left',obliqueRight:'47° right',left60:'60° left',right60:'60° right',west:'Profile left',east:'Profile right',back:'Rear',above:'Above',below:'Below'}
const layers={outline:'Silhouette & landmarks',error:'Normal error',normal:'Normals',depth:'Relative depth',mask:'Regions'}
const details={face:'Face',mouth:'Mouth',eyes:'Eyes'}
const modes={Beauty:'Skin',Clay:'Clay',Wire:'Wireframe',Normals:'Normals',Tangent:'Tangent normals',Creases:'Wrinkle zones',Albedo:'Albedo'}
const clamp=(x,low=0,high=1)=>Math.min(high,Math.max(low,x))
const number=(n,d=1)=>n==null?'—':Number(n).toFixed(d)
const route=()=>new URL(location.href)
const bars=['Opening','Upper teeth','Lower teeth','Upper lip','Lower lip']
const readable=k=>k.replace(/([A-Z])/g,' $1').replace(/^./,c=>c.toUpperCase())
const icon=id=>`<svg aria-hidden="true"><use href="#`+id+`"/></svg>`

const content=`
<div class="ft-header">
  <div class="ft-brand"><img src="/mark.svg" width="32" alt="Thrum"><b>Character fit</b></div>
  <div class="ft-nav fit-tabs" role="group" aria-label="Fitting mode"></div>
  <div class="ft-id"><img width="30" height="30" alt=""><select aria-label="Fitting subject"></select></div>
  <button class="ft-close" aria-label="Close character fit" title="Back to viewer (Esc)">${icon('close')}</button>
</div>
<div class="ft-body">
  <div class="ft-work">
    <div class="ft-tools">
      <select class="ft-pose" aria-label="Fitted expression"></select>
      <select class="ft-camera" aria-label="Study angle"></select>
      <select class="ft-scan" aria-label="Scan camera"></select>
      <select class="ft-field" aria-label="Diagnostic"></select>
      <div class="ft-framing fit-tabs" role="group" aria-label="Framing"></div>
      <select class="ft-mode" aria-label="Rig material"></select>
      <select class="ft-layout" aria-label="Compare images"><option value="pair">Side by side</option><option value="wipe">Split</option><option value="overlay">Overlay</option><option value="solo">3D only</option></select>
      <button class="ft-reset" title="Return to registered camera" aria-label="Return to registered camera">${icon('redo')}</button>
    </div>
    <div class="ft-workspace">
      <div class="ft-plates">
        <div class="ft-photo"><img alt=""><span class="ft-tag"></span></div>
        <div class="ft-right">
          <div class="ft-stage"></div>
          <img class="ft-diagnostic" alt="" hidden>
          <svg class="ft-annotation" aria-hidden="true" hidden>
            <path class="ft-path"></path><path class="ft-arc"></path>
            <g class="ft-pivots"><circle r="4"/><circle r="4"/></g>
            <circle class="ft-marker" r="4"/>
          </svg>
          <div class="ft-mask"><img alt=""></div>
          <div class="ft-divider"></div>
          <span class="ft-tag"></span>
        </div>
      </div>
    </div>
    <div class="ft-controls">
      <div class="ft-playback">
        <button class="ft-play" title="Play or pause (space)" aria-label="Play expression">${icon('play')}</button>
        <div class="ft-timeline">
          <div><span class="ft-from">Neutral</span><strong class="ft-to"></strong></div>
          <input class="ft-strength" type="range" min="0" max="1" step=".001" value="1" aria-label="Expression progression">
        </div>
        <output class="ft-percent">100%</output>
        <label class="ft-alpha">Mix<input type="range" min="0" max="1" step=".01" value=".50" aria-label="Reference amount"></label>
        <label class="ft-light">${icon('sun')}<input type="range" min="-180" max="180" step="1" value="0" aria-label="Fitting light azimuth"></label>
      </div>
      <div class="ft-key" hidden></div>
      <div class="ft-footnote"></div>
    </div>
  </div>
  <div class="ft-inspector">
    <div class="ft-info"></div>
    <div class="ft-contact"></div>
    <details class="ft-spec">
      <summary>Character measurements</summary>
      <select aria-label="Anatomy region"></select>
      <div class="ft-entries"></div>
    </details>
  </div>
</div>
<div class="ft-pending" role="status">Loading fitted studies…</div>`

export function makeFitting({studio,cast,select,restore}){
  const root=document.createElement('dialog')
  root.id='fitting'
  root.setAttribute('aria-label','Character fit')
  root.innerHTML=content
  document.body.appendChild(root)
  const $=sel=>root.querySelector(sel)
  const ui=k=>$('.ft-'+k)
  const stage=ui('stage'),photo=ui('photo'),right=ui('right'),ghost=ui('mask'),inspector=ui('info')
  const subject=$('.ft-id select'),region=$('.ft-spec select')
  let data,base,contact,saved,busy=false,running=false,tab='match',pose='full',camera='front'
  let framing='face',layout='pair',mode='Beauty',scan='front',field='outline',amount=1,dir=-1
  let other=null,plateWidth,plateHeight,plateGap
  const comparing=()=>tab==='match'&&other&&layout==='with-'+other.rig.id
  const label=id=>cast.find(row=>row.id===id)?.name||id
  function light(){
    // The side plates share a softly lit camera rig. Align its zero
    // with the registered camera once, then let the user orbit freely.
    const side=tab==='match'&&!comparing()&&camera!=='front'
    const yaw=side?data.captures[pose][camera][framing][5]*180/Math.PI:0
    studio.light(side?'Study':comparing()?'Studio':'Capture',lights+yaw)
    ui('light').title=side?'Rotate the study lighting around the registered view':'Rotate lighting'
  }
  let signal=[],sample,opacity=.19,showJoints=true,lining=false,exposed=[],calibrated=true
  let renderNeeded=true,regionName='lips',lights=0,split=.5,overlay=.42
  const p=ui('pose'),c=ui('camera'),s=ui('scan'),d=ui('field'),v=ui('mode'),l=ui('layout')
  function populate(el,items,chosen){
    const choices=Object.entries(items)
    el.replaceChildren(...choices.map(([value,name])=>new Option(name,value)))
    el.value=Object.hasOwn(items,chosen)?chosen:choices[0]?.[0]||''
    return el.value
  }
  function tabs(parent,values,click){
    const controls=[]
    for(const [key,name] of Object.entries(values)){
      const button=document.createElement('button')
      button.type='button'
      button.textContent=name
      button.dataset.key=key
      button.onclick=()=>click(key)
      controls.push(button)
    }
    parent.replaceChildren(...controls)
    return key=>controls.forEach(b=>b.setAttribute('aria-pressed',String(key===b.dataset.key)))
  }
  const markTab=tabs(ui('nav'),sections,k=>{
    if(k===tab||busy)return
    tab=k
    if(k==='anatomy'){framing='face';camera='oblique'}
    else if(k==='match'&&!data.captures[pose][camera])camera='front'
    arrange()
  })
  const markFrame=tabs(ui('framing'),details,k=>{framing=k;arrange()})
  function link(){
    const url=route()
    url.searchParams.set('fit',tab)
    for(const [k,val] of Object.entries({study:pose,frame:framing,angle:camera,compare:layout,material:mode,scan,field})){
      if(tab==='surface'?['scan','field'].includes(k):['study','frame','angle',...(tab==='match'?['compare','material']:[])].includes(k))url.searchParams.set(k,val)
      else url.searchParams.delete(k)
    }
    history.replaceState(null,'',url)
  }

  function options(){
    const available=(source,keys)=>Object.fromEntries(keys.map(k=>[k,source[k]||readable(k)]))
    pose=populate(p,available(poses,Object.keys(poses).filter(k=>data.captures[k])),pose)
    scan=populate(s,available(scans,Object.keys(data.scans)),scan)
    field=populate(d,available(layers,Object.keys(layers).filter(k=>data.scans[scan].layers.includes(k))),field)
    camera=populate(c,tab==='anatomy'?cameras:available(cameras,Object.keys(data.captures[pose])),camera)
    l.querySelector('optgroup')?.remove()
    const peers=cast.filter(row=>row.fitting&&row.id!==studio.active.id)
    if(peers.length){
      const group=document.createElement('optgroup')
      group.label='Same expression input'
      for(const row of peers)group.append(new Option('vs '+row.name,'with-'+row.id))
      l.append(group)
    }
    v.value=mode;l.value=layout
    markTab(tab);markFrame(framing)
    p.hidden=c.hidden=ui('framing').hidden=ui('playback').hidden=tab==='surface'
    ui('key').hidden=tab!=='surface'
    s.hidden=d.hidden=tab!=='surface'
    v.hidden=l.hidden=tab!=='match'
    ui('reset').hidden=tab==='surface'
    ui('alpha').hidden=tab!=='match'||!['overlay','wipe'].includes(layout)
    ui('alpha').firstChild.nodeValue=layout==='wipe'?'Split':'Mix'
    $('.ft-alpha input').value=layout==='wipe'?split:overlay
    ui('play').disabled=ui('strength').disabled=pose==='neutral'
    ui('to').textContent=poses[pose]
  }
  function expose(reset=false){
    for(const [obj,visible,mat,shadow] of exposed){
      if(obj.material!==mat)obj.material.dispose()
      obj.material=mat;obj.visible=visible;obj.castShadow=shadow
    }
    exposed=[]
    if(tab!=='anatomy'||reset)return
    studio.active.obj.traverse(obj=>{
      if(!obj.isMesh)return
      const mat=obj.material
      exposed.push([obj,obj.visible,mat,obj.castShadow])
      if(mat.name==='Skin'||mat.name==='Neck'){
        obj.material=new T.MeshPhongMaterial({color:0xbad5ce,emissive:0x274343,transparent:true,
          opacity,side:T.FrontSide,depthWrite:false,shininess:25,specular:0x557273})
        obj.castShadow=false
        obj.visible=opacity>.001
      }else if(mat.name==='Mouth')obj.visible=lining
      else if(!['Iris','Teeth','Gingiva','Tongue'].includes(mat.name))obj.visible=false
    })
  }
  function setOpacity(alpha){
    opacity=alpha
    for(const [obj,,mat] of exposed)if(mat!==obj.material){
      obj.material.opacity=alpha;obj.visible=alpha>.001
    }
    renderNeeded=true
  }
  function contactInfo(){
    const block=ui('contact')
    block.hidden=tab==='surface'
    if(!contact||contact.glb!==data.glb){
      block.textContent='Contact checks pending for this export.'
      return
    }
    const failed=Object.keys(contact.intersections)
    const hidden=Object.values(contact.proximal?.intersections||{}).flat().length
    const issue=hidden?hidden+' intersecting crown pairs':failed.length?failed.length+' sampled poses with contact':''
    const crowns=contact.proximal?' · '+contact.proximal.crowns+' crowns':''
    block.innerHTML=`<div class="ft-verified${issue?' ft-warning':''}"><i></i>${issue||'No detected intersections'}</div>
    <p>${contact.poseCount.toLocaleString('en-US')} sampled poses${crowns} · LOD 0</p>
    <details><summary>Test coverage</summary><p>Triangle checks cover opposing teeth, teeth and gums against skin, and tongue against teeth, gums and skin. These are offline samples of clips, controls and study transitions.${contact.proximal?' Each row is also checked for overlaps between individual teeth at rest.':''}${contact.labiodental?.intervals?' The two lip surfaces were checked against teeth and gums through '+contact.labiodental.intervals+' intervals around the F sounds.':''}</p></details>`
    if(failed.length){
      const samples=document.createElement('p');samples.textContent=failed.slice(0,5).join(', ')
      block.appendChild(samples)
    }
  }
  function measurementList(){
    const entries=ui('entries')
    regionName=region.value
    entries.replaceChildren()
    for(const [key,item] of Object.entries(data.dimensions[regionName])){
      const value=item.override??item.value
      const wrap=document.createElement('details')
      const row=document.createElement('summary')
      const label=document.createElement('span')
      const num=document.createElement('b')
      label.textContent=readable(key)
      function fmt(q){
        if(typeof q==='number')return number(q,2)
        if(Array.isArray(q))return q.map(fmt).join(' · ')
        return String(q)
      }
      const list=typeof value==='object'&&value!==null&&(!Array.isArray(value)||value.length>3||Array.isArray(value[0]))
      num.textContent=list?'View':fmt(value)+' '+item.unit
      row.append(label,num)
      wrap.append(row)
      if(list){
        const val=document.createElement('pre')
        val.textContent=Object.entries(value).map(([k,a])=>(Array.isArray(value)?'':k+'  ')+(typeof a==='object'&&!Array.isArray(a)?JSON.stringify(a):fmt(a))).join('\n')+' '+item.unit
        wrap.append(val)
      }
      const info=document.createElement('p')
      const source=item.override!=null?'Artist override':
        item.sources.some(k=>k==='template'||k==='templates/motion-prior.json')?'Motion template':
        item.editable?'Editable':studio.active.info.motionPrior?'Estimate':'Measured'
      info.textContent=`${Math.round(item.confidence*100)}% confidence · ${source} · ${item.sources.join(', ')}`
      wrap.append(info)
      entries.append(wrap)
    }
  }
  function metrics(){
    const m=data.metrics[pose]
    const categories=bars.map((name,i)=>`<div class="ft-measure">
      <span>${name}</span><b>${number(m.target[i])}</b><output></output>
      <div class="ft-spark"><div></div><i style="left:${clamp((m.target[i]??0)/(i?16:30))*100}%"${m.target[i]==null?' hidden':''}></i></div></div>`).join('')
    inspector.innerHTML=`<div class="ft-hint">Study · ${String(Object.keys(data.metrics).indexOf(pose)+1).padStart(2,'0')} / ${Object.keys(data.metrics).length}</div>
      <h3>${poses[pose]}</h3>
      <div class="ft-numbers"><div class="ft-cols"><span>Model mm</span><b>Reference</b><em>Rig</em></div>${categories}</div>
      <p class="ft-caption">Frontal measurements. The target stays fixed as the rig moves. Lip thickness tracks the visible colour boundary.</p>
      <div class="ft-plot">
        <div class="ft-row"><b>Lower incisor</b><output></output></div>
        <svg class="ft-chart" viewBox="0 0 220 54" preserveAspectRatio="none" role="img" aria-label="Incisor drop over expression progression">
          <path d="M1 7H219M1 27H219M1 47H219" stroke="#ffffff13"/>
          <path class="ft-chart-line"/><circle r="3.1"/></svg>
        <div class="ft-row"><small>Rest</small><small>Peak</small></div>
      </div>`
    const prior=studio.active.info.motionPrior
    if(prior){
      $('.ft-caption').textContent=`${prior.observed.length} poses have images. Lip edges are estimated from landmarks. The shared motion template supplies ${prior.inferred.length} more poses.`
    }
    const f=contact?.glb===data.glb&&contact?.labiodental?.study
    if(pose==='F'&&f){
      const reason=m.target[2]>.9?'The reference shows lower teeth. ':''
      $('.ft-caption').textContent=reason+'The lower lip follows the upper incisors. At full F the median 3D gap is '+f.medianGapMm.toFixed(2)+' model mm.'
    }
    const twin=comparing()?other.study.metrics[pose]?.frames:null
    if(twin){
      $('.ft-cols b').textContent=label(other.rig.id)
      $('.ft-cols em').textContent=label(studio.active.id)
      $('.ft-caption').textContent='Both columns follow the same expression input. Measurements use the front view of each rig.'
      $('.ft-plot .ft-row b').textContent=label(studio.active.id)+' · Lower incisor'
    }else if(comparing()){
      $('.ft-cols b').textContent='Reference'
      $('.ft-cols em').textContent=label(studio.active.id)
      $('.ft-caption').textContent=label(other.rig.id)+' uses the shared motion template for this pose. Values compare '+label(studio.active.id)+' with its own image.'
    }
    signal=[...inspector.querySelectorAll('.ft-measure')].map(e=>[e.querySelector('output'),e.querySelector('.ft-spark div'),e.querySelector('b'),e.querySelector('i')])
    function interpolate(rows){
      const f=clamp(amount)*(rows.length-1)
      const i=Math.floor(f),b=rows[Math.min(i+1,rows.length-1)]
      return rows[i].map((v,j)=>v+(b[j]-v)*(f-i))
    }
    const frames=m.frames
    const scale=40/Math.max(4,...frames.map(a=>data.incisor[1]-a[5]))
    const drop=y=>7+(data.incisor[1]-y)*scale
    const path=frames.length===1?'M2 7L218 7':frames.map((a,i)=>(i?'L':'M')+(3+214*i/(frames.length-1))+' '+drop(a[5])).join('')
    $('.ft-chart-line').setAttribute('d',path)
    sample=()=>{
      const q=interpolate(frames)
      const left=twin&&interpolate(twin)
      signal.forEach(([num,fill,peer,tick],i)=>{
        if(left){
          peer.textContent=number(Math.max(0,left[i]))
          tick.hidden=false
          tick.style.left=clamp(left[i]/(i?16:30))*100+'%'
        }
        num.textContent=number(Math.max(0,q[i]))
        fill.style.width=clamp(q[i]/(i?16:30))*100+'%'
      })
      $('.ft-plot output').textContent=number(Math.max(0,data.incisor[1]-q[5]))+' mm down'
      const dot=$('.ft-chart circle')
      dot.setAttribute('cx',3+214*amount)
      dot.setAttribute('cy',drop(q[5]))
      return q
    }
  }

  function anatomy(){
    metrics()
    inspector.querySelector('.ft-numbers').remove()
    inspector.querySelector('.ft-caption').remove()
    signal=[]
    const field=document.createElement('div')
    field.className='ft-anatomy'
    field.innerHTML=`<label class="ft-row">Skin opacity<output>${Math.round(opacity*100)}%</output></label>
    <input type="range" min="0" max=".76" step=".01" aria-label="Skin opacity" value="${opacity}">
    <label class="ft-check"><input type="checkbox" class="ft-joint" ${showJoints?'checked':''}>Jaw guide</label>
    <label class="ft-check"><input type="checkbox" class="ft-lining" ${lining?'checked':''}>Mouth lining</label>
    <p>The dashed guide connects the estimated hinge axis to the moving lower incisor. Drag the head to inspect the bite and tongue from any angle.</p>`
    $('.ft-plot').before(field)
    const slider=field.querySelector('input')
    slider.oninput=()=>{
      setOpacity(+slider.value)
      field.querySelector('output').textContent=Math.round(opacity*100)+'%'
    }
    ui('joint').onchange=e=>{showJoints=e.target.checked;ui('annotation').toggleAttribute('hidden',!showJoints);renderNeeded=true}
    ui('lining').onchange=e=>{lining=e.target.checked;expose();renderNeeded=true}
  }
  function jawGuide(q){
    if(!showJoints)return
    const unit=studio.active.info.ipd/data.ipd
    const {eyes}=studio.active
    const toPixel=x=>{
      const a=new T.Vector3(...x).add(new T.Vector3(...data.anchor))
      a.multiplyScalar(unit).add(eyes).project(studio.camera)
      return [(.5+.5*a.x)*stage.clientWidth,(.5-.5*a.y)*stage.clientHeight]
    }
    const p0=data.incisor
    const y=q[5],z=q[6]
    const home=toPixel([p0[0],y,z])
    const travel=p0[1]-y,arc=data.trajectory
    let j=arc.findIndex(point=>point[1]>=travel)
    if(j<0)j=arc.length-1
    const a=arc[Math.max(0,j-1)],b=arc[j]
    const excursion=a[0]+(b[0]-a[0])*clamp((travel-a[1])/Math.max(1e-6,b[1]-a[1]))
    const pivots=[-1,1].map(side=>toPixel(data.hinge.map((x,i)=>
      (i===0?side*x:x)+data.glide[i]*excursion)))
    const centers=$('.ft-pivots').children
    for(const [i,[x,y]] of pivots.entries()){
      centers[i].setAttribute('cx',x);centers[i].setAttribute('cy',y)
    }
    const points=[...pivots,home]
    ui('path').setAttribute('d','M'+points.map(pt=>pt.join(',')).join('L')+'Z')
    const joints=data.trajectory.map(([t,h,advance])=>toPixel([p0[0],p0[1]-h,p0[2]+advance]))
    ui('arc').setAttribute('d','M'+joints.map(pt=>pt.join(',')).join('L'))
    ui('marker').setAttribute('cx',home[0]);ui('marker').setAttribute('cy',home[1])
  }
  function registration(){
    const a=data.scans[scan],b=a.before
    const held=a.role==='holdout'
    const values=[['Silhouette','contourMeanMm',' mm'],['Landmarks','landmarksMm',' mm'],['Normals','normalDeg','°']]
    if(a.chinMoveMm!=null&&b.chinMoveMm!=null)values.push(['Chin shift','chinMoveMm',' mm'])
    const basis=a.normalCalibration?.degrees||0
    const rows=values.map(([label,key,unit])=>`<div class="ft-cols"><span>${label}</span><b>${number(b[key])}${b[key]==null?'':unit}</b><em>${number(a[key])}${a[key]==null?'':unit}</em></div>`).join('')
    inspector.innerHTML=`<div class="ft-hint">${held?'Withheld view':'Fit camera'}</div>
      <h3>${scans[scan]||readable(scan)}</h3>
      <div class="ft-errors"><div class="ft-cols"><span>Error</span><b>Before</b><em>GLB</em></div>${rows}</div>
      <p>Mean outline distance and median landmark and normal errors. Measured on the exported face. ${a.chinMoveMm!=null?'Chin shift is signed. Positive moves up.':''}</p>
      <div class="ft-model"><strong>Depth confidence</strong><output>${a.depthConfidence==null?'—':Math.round(100*a.depthConfidence)+'%'}</output></div>
      <p>Each depth image uses its own relative scale. ${a.landmarkWeight===0?'Landmarks excluded from this solve.':''}</p>
      ${basis?`<div class="ft-model"><strong>Normal correction</strong><output>${number(basis,1)}°</output></div>
      <p>Camera-space yaw used in fitting only. Normal errors above use the original axes after sign checks.</p>`:''}
      <div class="ft-plot"><b>Two withheld views</b><div class="ft-error-compare">${number(data.crosscheck[0].contourMeanMm,2)} → <em>${number(data.crosscheck[1].contourMeanMm,2)} mm</em></div>
      <p>Mean contour distance across the ±47° cameras. Both were withheld from the neutral refinement. They share the original sculpt.</p></div>`
    const keys={
      outline:'<b class="ft-orange">● Reference</b><b class="ft-mint">● Rig</b> <span>Circles and dots show available landmark pairs.</span>',
      error:'<span>0°</span><i class="ft-heat"></i><span>60°+</span> <span>Grey areas have no comparison.</span>',
      mask:'<span>Regions separate skin, lips, brows and eyes.</span>',
      normal:'<span>Camera-space surface direction · RGB</span>',
      depth:'<span>Relative depth · Each camera uses its own scale.</span>'
    }
    ui('key').innerHTML=keys[field]
  }
  function updateMix(){
    const wipe=layout==='wipe'
    ghost.style.clipPath=wipe?'inset(0 '+(100-100*split)+'% 0 0)':'none'
    ghost.style.opacity=wipe?1:overlay
    ui('divider').style.left=split*100+'%'
  }
  function frameRig(){
    if(!data||tab==='surface')return
    const a=studio.active,eye=a.eyes,unit=a.info.ipd/data.ipd
    const cam=studio.camera,ctl=studio.controls
    let offset
    if(tab==='match'){
      const [,w,h,center,span,theta]=data.captures[pose][camera][framing]
      const target=eye.clone().add(new T.Vector3(...center).multiplyScalar(unit))
      studio.registerView(target,theta,span*(h/w)*unit)
      calibrated=true
    }else{
      const angle={front:0,oblique:.83,profile:Math.PI*.5}[camera]
      const [x,y,z,span]=framing==='face'?[0,-19,-44,240]:framing==='eyes'?[0,-4,-1,118]:[...data.anchor,102]
      const target=eye.clone().add(new T.Vector3(x,y,z-(framing==='mouth'?22:0)).multiplyScalar(unit))
      cam.fov=17
      const factor=span*unit/(2*Math.tan(cam.fov*Math.PI/360))
      offset=new T.Vector3(Math.sin(angle),0,Math.cos(angle)).multiplyScalar(factor*Math.max(1.,.98/cam.aspect))
      studio.fly(target,offset,false)
    }
    cam.updateProjectionMatrix()
    ctl.enabled=true
    ui('reset').classList.remove('moved')
    renderNeeded=true
  }
  function resize(recenter=true){
    if(!root.open||!data)return
    const area=ui('workspace'),plates=ui('plates')
    const dual=comparing()
    const n=tab==='surface'||(tab==='match'&&layout==='pair')||dual?2:1
    plates.classList.toggle('ft-dual',!!dual)
    const aspect=tab==='anatomy'?area.clientWidth/Math.max(1,area.clientHeight):tab==='surface'?1:
      (([,w,h])=>w/h)(data.captures[pose][camera][framing])
    const gap=n>1?parseFloat(getComputedStyle(plates).columnGap):0
    const width=Math.max(2,Math.floor(Math.min((area.clientWidth-gap)/n,area.clientHeight*aspect)))
    const height=Math.round(width/aspect)
    plates.style.gridTemplateColumns='repeat('+n+', '+width+'px)'
    plates.style.width=(width*n+gap)+'px'
    plates.style.height=height+'px'
    if(tab!=='surface'){
      plateWidth=width;plateHeight=height;plateGap=gap
      studio.resize(0,0,width,height,dual?width+gap:0)
      if(recenter)frameRig()
      renderNeeded=true
    }
  }
  function play(x){
    running=!!x&&pose!=='neutral'&&tab!=='surface'
    ui('play').innerHTML=icon(running?'pause':'play')
    ui('play').setAttribute('aria-label',running?'Pause expression':'Play expression')
    if(amount>.999)dir=-1
    if(amount<.001)dir=1
  }
  function arrange(){
    if(!data)return
    const surface=tab==='surface',xray=tab==='anatomy'
    options()
    link()
    play(false)
    root.dataset.tab=tab
    ui('annotation').toggleAttribute('hidden',!xray||!showJoints)
    ui('diagnostic').hidden=!surface
    ui('divider').hidden=tab!=='match'||layout!=='wipe'
    ghost.hidden=tab!=='match'||!['overlay','wipe'].includes(layout)
    photo.hidden=xray||(tab==='match'&&layout!=='pair'&&!comparing())
    $('.ft-photo img').hidden=!!comparing()
    stage.hidden=surface
    expose()
    if(surface){
      $('.ft-photo img').src=base+scan+'-capture.jpg'
      $('.ft-photo img').alt=scans[scan]+' reference'
      $('.ft-photo .ft-tag').textContent='Capture'
      ui('diagnostic').src=base+scan+'-'+field+'.jpg'
      ui('diagnostic').alt=layers[field]
      $('.ft-right .ft-tag').textContent=layers[field]
      ui('footnote').textContent='Registered neutral cage · '+(data.scans[scan].sites||0)+' visible landmark pairs'
      registration()
    }else{
      if(!xray){
        const src=base+data.captures[pose][camera][framing][0]
        for(const img of [$('.ft-photo img'),$('.ft-mask img')]){
          img.src=src;img.alt=poses[pose]+' reference · '+cameras[camera]
        }
        $('.ft-photo .ft-tag').textContent='Reference'
        $('.ft-right .ft-tag').textContent='3D · '+modes[mode]
        if(comparing()){
          $('.ft-photo .ft-tag').textContent=label(other.rig.id)
          $('.ft-right .ft-tag').textContent=label(studio.active.id)
        }
        updateMix()
        metrics()
      }else{
        $('.ft-right .ft-tag').textContent='Anatomy · LOD 0'
        anatomy()
      }
      studio.debug(xray?'Beauty':mode)
      light()
      ui('footnote').textContent=xray?'Anatomy is inferred from visible studies. The mint line traces the modeled hinge motion.':
        comparing()?'Shared controls, camera and studio lighting · Drag either portrait to orbit':
        'Drag to orbit · Scroll to zoom · '+(camera==='front'?'Aligned by eye landmarks':'Approximate alignment · Study lighting')
    }
    contactInfo()
    regionName=populate(region,Object.fromEntries(Object.keys(data.dimensions).map(k=>[k,readable(k)])),regionName)
    measurementList()
    resize()
    renderNeeded=true
  }

  async function prepareComparison(){
    const row=cast.find(c=>c.fitting&&'with-'+c.id===layout&&c.id!==studio.active.id)
    other=null
    if(!row){
      if(layout.startsWith('with-'))layout='pair'
      return
    }
    try{
      const [rig,study]=await Promise.all([studio.partner(row.id),
        fetch('/characters/'+row.id+'/fitting/index.json',{cache:'no-cache'}).then(r=>r.json())])
      if(!study.metrics||!study.ipd||study.glb!==rig.info.fitting?.glb)throw Error('Missing matching fitting data')
      other={rig,study,scale:(studio.active.info.ipd/data.ipd)/(rig.info.ipd/study.ipd)}
    }catch(error){
      console.warn('Comparison unavailable',error)
      layout='pair'
      return 'Comparison unavailable for '+row.name+'. Showing the reference instead.'
    }
  }
  async function changeLayout(value){
    if(busy)return
    if(!value.startsWith('with-')){other=null;layout=value;arrange();return}
    const pending=ui('pending')
    pending.textContent='Loading second rig…'
    busy=true;pending.hidden=false
    layout=value
    try{
      const warning=await prepareComparison()
      arrange()
      if(warning)ui('footnote').textContent=warning
    }finally{busy=false;pending.hidden=true}
  }
  async function load(id){
    if(busy)return
    const former=data&&studio.active.id
    busy=true
    ui('pending').hidden=false
    ui('pending').textContent='Loading fitted studies…'
    try{
      const path='/characters/'+id+'/fitting/'
      const next=await fetch(path+'index.json',{cache:'no-cache'}).then(r=>r.json())
      if(!next.captures||next.format!==1)throw Error('Missing studies')
      expose(true)
      await select(id,0)
      if(studio.active?.id!==id||!window.ready)throw Error('Character could not be loaded')
      if(studio.active.info.fitting?.glb!==next.glb)throw Error('Fitting studies are from a different build')
      if(layout==='with-'+id)layout=former&&former!==id?'with-'+former:'pair'
      data=next;contact=next.contact;base=path
      subject.value=id
      $('.ft-id img').src='/characters/'+id+'/thumb.jpg'
      await studio.active.appearance('combined',false)
      studio.active.surface.divider.value=-1
      studio.canvas.setAttribute('aria-label','Drag to orbit the fitted head. Use the reset button to restore camera alignment.')
      const warning=await prepareComparison()
      arrange()
      if(warning)ui('footnote').textContent=warning
      ui('pending').hidden=true
      root.removeAttribute('data-error')
    }catch(error){
      console.warn('Fit data unavailable',error)
      ui('pending').textContent='The fitting study for this character is unavailable. Close to return to the viewer.'
      root.setAttribute('data-error','true')
    }finally{busy=false}
  }
  async function show(page,level){
    if(root.open||!window.ready)return
    saved={...studio.saveCamera(),
      fov:studio.camera.fov,aria:studio.canvas.getAttribute('aria-label'),level}
    if(page){
      tab=Object.hasOwn(sections,page)?page:'match'
      const opts=route().searchParams
      const choice=(k,options,fallback)=>Object.hasOwn(options,opts.get(k))?opts.get(k):fallback
      pose=choice('study',poses,tab==='anatomy'?'jaw':'full')
      framing=choice('frame',details,'face')
      camera=choice('angle',cameras,tab==='anatomy'?'oblique':'front')
      mode=choice('material',modes,'Beauty')
      const partners=Object.fromEntries(cast.filter(r=>r.fitting).map(r=>['with-'+r.id,1]))
      layout=choice('compare',{pair:0,overlay:0,wipe:0,solo:0,...partners},'pair')
      scan=choice('scan',scans,'front')
      field=choice('field',layers,'outline')
    }
    const roster=cast.filter(c=>c.id===studio.active.id||c.fitting!==false)
    populate(subject,Object.fromEntries(roster.map(c=>[c.id,c.name])),studio.active.id)
    data=null;amount=1
    root.showModal()
    stage.appendChild(studio.canvas)
    await load(studio.active.id)
  }
  async function close(){
    if(!root.open||busy)return
    play(false)
    busy=true
    expose(true)
    other=null
    const activeId=studio.active.id
    root.close()
    document.body.insertBefore(studio.canvas,document.getElementById('ui'))
    studio.canvas.setAttribute('aria-label',saved.aria)
    const cam=studio.camera
    cam.fov=saved.fov
    cam.updateProjectionMatrix()
    if(saved.level!==studio.active.level)await select(activeId,saved.level)
    studio.restoreCamera(saved)
    const url=route()
    for(const k of ['fit','study','angle','compare','material','frame','scan','field'])url.searchParams.delete(k)
    history.replaceState(null,'',url)
    restore()
    busy=false
  }
  function draw(dt){
    if(busy||!data||tab==='surface')return
    if(running){
      amount+=dir*dt*.36
      if(amount<0||amount>1){dir*=-1;amount=clamp(amount)}
      renderNeeded=true
    }
    if(!renderNeeded)return
    renderNeeded=false
    ui('strength').value=amount
    ui('percent').textContent=Math.round(amount*100)+'%'
    const weights=studyFrame(pose,amount)
    studio.apply(weights,null,1,0)
    if(comparing())studio.renderPair(other.rig,other.scale,weights,mode,plateWidth,plateHeight,plateGap)
    else studio.render()
    const q=sample()
    if(tab==='anatomy')jawGuide(q)
  }
  function keydown(e){
    if(e.ctrlKey||e.altKey||e.metaKey||e.repeat)return
    const key=e.key.toLowerCase()
    if(key==='escape'||key==='f'){e.preventDefault();close();return}
    if(e.target.matches('select,input[type="range"]'))return
    if(key===' '&&!e.target.matches('button:focus-visible')){e.preventDefault();play(!running)}
    if(key==='r')frameRig()
  }
  root.oncancel=e=>{e.preventDefault();close()}
  ui('close').onclick=close
  ui('reset').onclick=()=>{frameRig();arrange()}
  ui('play').onclick=()=>play(!running)
  subject.onchange=()=>load(subject.value)
  region.onchange=measurementList
  p.onchange=()=>{pose=p.value;amount=1;arrange()}
  c.onchange=()=>{camera=c.value;arrange()}
  s.onchange=()=>{scan=s.value;arrange()}
  d.onchange=()=>{field=d.value;arrange()}
  l.onchange=()=>changeLayout(l.value)
  populate(v,modes,mode)
  v.onchange=()=>{mode=v.value;arrange()}
  ui('strength').oninput=e=>{play(false);amount=+e.target.value;renderNeeded=true}
  $('.ft-light input').oninput=e=>{lights=+e.target.value;light();renderNeeded=true}
  $('.ft-alpha input').oninput=e=>{
    if(layout==='wipe')split=+e.target.value
    else overlay=+e.target.value
    updateMix()
  }
  const divider=ui('divider')
  function drag(e){
    const rect=right.getBoundingClientRect()
    split=clamp((e.clientX-rect.x)/rect.width,.02,.98)
    $('.ft-alpha input').value=split
    updateMix()
  }
  divider.onpointerdown=e=>{divider.setPointerCapture(e.pointerId);drag(e)}
  divider.onpointermove=e=>{if(divider.hasPointerCapture(e.pointerId))drag(e)}
  studio.controls.addEventListener('change',()=>{if(root.open)renderNeeded=true})
  studio.controls.addEventListener('start',()=>{
    if(!root.open||busy||tab==='surface')return
    calibrated=false
    ui('reset').classList.add('moved')
    if(comparing())return
    $('.ft-right .ft-tag').textContent='Free orbit'
    ui('footnote').textContent='Free orbit · Reset the camera to compare from the registered angle.'
  })
  const resizeObserver=new ResizeObserver(()=>{if(!busy&&root.open&&data)resize(calibrated)})
  resizeObserver.observe(ui('workspace'))
  return {show,close,draw,resize,keydown,open:()=>root.open}
}
