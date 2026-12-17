"""Compare live WebGL roots with the viewer's skinned, expressive face in Chrome."""
from pathlib import Path
import argparse, json
from playwright.sync_api import sync_playwright
from hair_compare import ROOT,roster

# getVertexPosition on a SkinnedMesh evaluates both morphs and the skeleton.
# Measure the real mesh in the coordinate system of its accessory. A mirror
# of the CPU follower wouldn't detect a missing call in Studio.render().
CHECK = """async variants=>{
  const subject=studio.active.id, lod=studio.active.level
  const face=obj.getObjectByName('Face'), controller=studio.active.hair
  const primary=controller.primary, results=[]
  const styles=[primary,...(variants?Object.keys(controller.profile.variants||{}):[])]
  const poses=[
    ['rest',{}], ['furrow',{browDownLeft:1,browDownRight:1}],
    ['raise',{browInnerUp:1,browOuterUpLeft:1,browOuterUpRight:1}],
    ['jaw',{jawOpen:1,cheekSquintLeft:1,cheekSquintRight:1}],
    ['turn',121/576],['speech',457/576],['hold',458/576],['reset',{}]
  ]
  for(const style of styles){
    if(style!==controller.profile.style){
      controller.style=style
      await studio.active.appearance('combined',true)
    }
    const hair=obj.getObjectByName('Hair'), cap=hair.getObjectByName('Undercoat')
    if(!controller.visible||controller.profile.style!==style||!cap)throw Error('Missing style '+style)
    const {uv,_scalp:pin,position:p}=hair.geometry.attributes
    const base=cap.geometry.attributes._scalp
    const roots=[]
    for(let i=0;i<uv.count;i+=2)if(uv.getY(i)===0)roots.push(i)
    if(!roots.length||!pin?.count||!base?.count)
      throw Error('Rebuild '+subject+' / '+style+' level '+lod+' with scalp attachments')
    const strands=hair.getObjectByName('Render Strands')
    const {anchors,strands:metadata}=controller.profile
    const fibres=hair.getObjectByName('Interpolated fibres')
    if(!lod&&metadata&&!strands)throw Error('Missing strand instance buffer')
    if(strands&&(strands.geometry.instanceCount!==anchors.strands||
       strands.geometry.attributes.anchor.count!==anchors.strands))throw Error('Incorrect strand count')
    if(!lod&&!strands&&(fibres.geometry.attributes.position!==p||fibres.morphTargetInfluences!==hair.morphTargetInfluences))
      throw Error('Filaments separated from animated cards')
    const neutral=[],checks=[]
    for(const [pose,input] of poses){
      if(typeof input==='number')studio.drive('Reel',input,1,1)
      else studio.apply(input,null,1,0)
      controller.rootKind='cards'
      controller.roots=pose==='raise'||pose==='speech'
      controller.update(.05,pose==='turn'?-1:1,pose==='hold'?.57:1,true)
      studio.render()
      const inverse=hair.matrixWorld.clone().invert()
      const local=inverse.clone().multiply(face.matrixWorld)
      const cache=[], vertex=i=>cache[i]??=face.getVertexPosition(i,face.position.clone()).applyMatrix4(local)
      const index=face.geometry.index.array
      const exact=hair.position.clone(),point=exact.clone(),side=exact.clone()
      function anchor(pin,i){
        const j=3*pin.getX(i),x=pin.getY(i),y=pin.getZ(i),z=pin.getW(i)
        if(x+y+z<65534)throw Error('Weak attachment')
        return exact.set(0,0,0).addScaledVector(vertex(index[j]),x)
          .addScaledVector(vertex(index[j+1]),y).addScaledVector(vertex(index[j+2]),z)
          .divideScalar(x+y+z)
      }
      let drift=0,motion=0,capError=0,dotError=0
      const dots=controller.roots?hair.getObjectByName('Card roots').geometry.attributes.position:null
      if(dots&&dots.count!==roots.length)throw Error('Marker count mismatch')
      for(let j=0;j<roots.length;j++){
        const i=roots[j],q=anchor(pin,i)
        hair.getVertexPosition(i,point)
        hair.getVertexPosition(i+1,side)
        if(!neutral[j])neutral[j]=point.clone()
        motion=Math.max(motion,neutral[j].distanceTo(point)*1000)
        drift=Math.max(drift,q.distanceTo(point)*1000,q.distanceTo(side)*1000)
        if(dots){
          point.addScaledVector(side.fromBufferAttribute(hair.geometry.attributes.normal,i),.00046)
          dotError=Math.max(dotError,point.distanceTo(side.fromBufferAttribute(dots,j))*1000)
        }
      }
      const relative=inverse.multiply(cap.matrixWorld)
      for(let i=0;i<base.count;i++){
        cap.getVertexPosition(i,point).applyMatrix4(relative)
        capError=Math.max(capError,Math.abs(point.distanceTo(anchor(base,i))*1000-.16))
      }
      let strandError=0,strandMarker=0
      if(strands){
        // Check the actual per-instance attributes and the textures bound
        // to the shader, including updates from this frame's expression.
        const {skinData,poseData,fibreData}=strands.material.uniforms
        const skin=skinData.value.image.data,offset=poseData.value.image.data
        const control=fibreData.value.image.data,first=strands.geometry.attributes.anchor
        if(controller.roots)controller.rootKind='strands'
        const markers=controller.roots?hair.getObjectByName('Strand roots').geometry.attributes.position:null
        if(markers&&markers.count!==first.count)throw Error('Strand marker count mismatch')
        for(let i=0;i<first.count;i++){
          const k=4*i*metadata.points,j=3*skin[k]
          const x=skin[k+1],y=skin[k+2],z=skin[k+3],sum=x+y+z
          if(sum<65534||sum>65536||(control[k+3]&1023)||control[k+3]<32768)
            throw Error('Detached or wind-driven root')
          exact.set(0,0,0).addScaledVector(vertex(index[j]),x)
            .addScaledVector(vertex(index[j+1]),y).addScaledVector(vertex(index[j+2]),z).divideScalar(sum)
          point.fromBufferAttribute(first,i)
            .addScaledVector(side.fromArray(offset,4*j),x/sum)
            .addScaledVector(side.fromArray(offset,4*j+4),y/sum)
            .addScaledVector(side.fromArray(offset,4*j+8),z/sum)
          strandError=Math.max(strandError,point.distanceTo(exact)*1000)
          if(markers)strandMarker=Math.max(strandMarker,exact.distanceTo(side.fromBufferAttribute(markers,i))*1000)
        }
      }
      const stats=[drift,motion,capError,dotError,strandError,strandMarker]
      if(stats.some(x=>!Number.isFinite(x)))throw Error('Non-finite measurement')
      const round=x=>Number(x.toFixed(7))
      checks.push({pose,driftMm:round(drift),motionMm:round(motion),capErrorMm:round(capError),
        markerErrorMm:round(dotError),strandDriftMm:round(strandError),strandMarkerMm:round(strandMarker)})
    }
    const file='lod'+lod+'.glb'
    results.push({subject,lod,style,roots:roots.length,cap:base.count,checks,
      fibres:strands?.geometry.instanceCount||0,observed:strands?.userData.traceCount||0,
      strandsSHA256:strands?controller.profile.resources['strands.bin']:null,
      rootsSHA256:strands?controller.profile.resources['roots.bin']:null,
      headSHA256:studio.active.info.resources[file],hairSHA256:controller.profile.resources[file]})
  }
  return results
}"""


def run(o):
    results=[]
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,
                args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for name in roster(o.names):
            for level in o.levels:
                page=browser.new_page(viewport={'width':320,'height':320})
                page.on('pageerror',lambda e: errors.append(str(e)))
                page.on('console',lambda m:errors.append(m.text[:600]) if m.type=='error' else None)
                page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
                page.goto(o.url+'?test=1&hair=1&c='+name+'&lod='+str(level))
                page.wait_for_function('window.ready===true',timeout=90000)
                rows=page.evaluate(CHECK,o.variants)
                if errors:raise ValueError(errors[0])
                for row in rows:
                    if row['subject']!=name or row['lod']!=level:raise ValueError('Subject or level fallback')
                    peak=max(x['motionMm'] for x in row['checks'])
                    drift=max(x['driftMm'] for x in row['checks'])
                    print(name,level,row['style'],row['roots'],'pins, peak movement',peak,'mm, drift',drift,'mm',flush=True)
                results.extend(rows)
                page.close()
        browser.close()
    return results


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--levels',type=int,nargs='+',choices=[0,1,2],default=[0,1,2])
    a.add_argument('--variants',action='store_true',help='Include each alternate style in the published menu')
    a.add_argument('--out',type=Path,default=ROOT/'proof/58-hair/ear-fit/viewer-pins.json')
    o=a.parse_args()
    levels=run(o)
    o.out.parent.mkdir(parents=True,exist_ok=True)
    o.out.write_text(json.dumps(dict(method='Chrome, live Face skinning and shape keys in Hair coordinates. Absolute undercoat error relative to 0.16 mm offset. Includes both vertices of each ribbon root, per-instance strand roots and pose textures, moving markers and return to rest.',levels=levels),indent=2)+'\n')
    for row in levels:
        if any(max(x['driftMm'],x['capErrorMm'],x['markerErrorMm'],x['strandDriftMm'],x['strandMarkerMm'])>.002 for x in row['checks']):
            raise SystemExit('Live scalp attachment drifted')
        if row['checks'][-1]['motionMm']>.0001:raise SystemExit('Residual displacement after returning to rest')
