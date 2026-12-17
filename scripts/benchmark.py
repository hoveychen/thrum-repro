"""Measure visible UI cadence, actual WebGL draws, expression and light travel."""
import argparse,json
from pathlib import Path
from playwright.sync_api import sync_playwright
from served_mesh import observe

SAMPLE="""async ({warm,seconds})=>{
 const canvas=document.querySelector('canvas'), gl=canvas.getContext('webgl2')
 const ext=gl.getExtension('WEBGL_debug_renderer_info')
 const id=ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER)
 const next=()=>new Promise(requestAnimationFrame)
 // The timed scene includes indexed GLB meshes. Check that the real WebGL
 // context draws between animation callbacks, even when the UI is responsive.
 const draw=gl.drawElements, instanced=gl.drawElementsInstanced
 let calls=0,instances=0
 gl.drawElements=function(...args){calls++;return draw.apply(this,args)}
 gl.drawElementsInstanced=function(...args){instances++;return instanced.apply(this,args)}
 const t0=await next()
 while((await next())-t0<warm*1000){}
 let start=await next(),last=start
 const gaps=[],draws=[],batches=[],angles=new Set(),actions=new Set()
 calls=0
 instances=0
 while(last-start<seconds*1000){
   const t=await next()
   draws.push(calls)
   batches.push(instances)
   calls=0
   instances=0
   angles.add(document.getElementById('degrees').value)
   actions.add(document.getElementById('action').textContent)
   gaps.push(t-last)
   last=t
 }
 gl.drawElements=draw
 gl.drawElementsInstanced=instanced
 const before=performance.now()
 gl.finish()
 const finalDrain=performance.now()-before
 if(gl.isContextLost())throw new Error('WebGL context lost during benchmark')
 gaps.sort((a,b)=>a-b)
 const pct=x=>Math.round(gaps[Math.min(gaps.length-1,Math.floor(gaps.length*x))]*100)/100
 return {renderer:id,width:canvas.width,height:canvas.height,frames:gaps.length,seconds:(last-start)/1000,
    instancedFrames:batches.filter(n=>n>0).length,
    renderedFrames:draws.filter(n=>n>0).length, minIndexedDraws:Math.min(...draws),
    maxIndexedDraws:Math.max(...draws),uniqueKeyAngles:angles.size,finalDrainMs:Math.round(finalDrain*100)/100,
    callbackFps:Math.round(10000*gaps.length/(last-start))/10,
    fps:Math.round(10000*draws.filter(n=>n>0).length/(last-start))/10,p50ms:pct(.50),p95ms:pct(.95),p99ms:pct(.99),
    over25ms:gaps.filter(v=>v>25).length,slowestMs:pct(1),actions:[...actions]}
}"""
def bench(o):
    results=[]
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for c in o.names:
            page=browser.new_page(viewport=dict(width=o.width,height=o.height),device_scale_factor=o.dpr)
            page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
            page.on('pageerror',lambda e: errors.append(str(e)))
            page.on('console',lambda m:errors.append(m.text[:1400]) if m.type=='error' else None)
            digest=observe(page,c,o.lod)
            # Keep the original, hairless face benchmark comparable. Check
            # the actual instanced draw separately when fibres are requested.
            detail=o.hair=='fibres' and not o.lod
            hair='&hair=1'+('' if detail else '&fibres=0') if o.hair else '&hair=0'
            page.goto(o.url+'?c='+c+'&lod='+str(o.lod)+'&shot='+o.shot+hair)
            page.wait_for_function('window.ready===true',timeout=45000)
            glb=digest()
            if page.locator('#level').input_value()!=str(o.lod):raise ValueError('Unexpected active level')
            if o.hair and not page.locator('#hairTools').is_visible():raise ValueError('No groom loaded for '+c)
            if o.rotate:page.locator('#rotate').click()
            data=page.evaluate(SAMPLE,dict(seconds=o.seconds,warm=o.warm))
            if detail and not data['instancedFrames']:raise ValueError('Missing fibre draw for '+c)
            item=dict(subject=c,level=o.lod,glb=glb,chrome=browser.version,preset=o.shot,orbitKey=o.rotate,headless=True,viewport=[o.width,o.height],dpr=o.dpr,warmSeconds=o.warm,**data)
            if o.hair:
                item.update(hair='fibres' if detail else 'cards',hairCost=page.locator('#hairCost').text_content())
            results.append(item)
            print(c,'%.1f FPS'%data['fps'],'P95 %.1f ms'%data['p95ms'],data['renderer'],flush=True)
            page.close()
        browser.close()
    o.out.parent.mkdir(parents=True,exist_ok=True)
    o.out.write_text(json.dumps(dict(samples=results,errors=errors),indent=2)+'\n')
    if errors:raise ValueError(errors[0])
if __name__=='__main__':
    import sys
    ROOT=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(ROOT/'pipeline'))
    from capture_set import bundled_roster
    a=argparse.ArgumentParser()
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--out',type=Path,default=Path('.cache/benchmark.json'))
    a.add_argument('--width',type=int,default=1920)
    a.add_argument('--height',type=int,default=1080)
    a.add_argument('--dpr',type=float,default=1.)
    a.add_argument('--names',nargs='+',default=bundled_roster(ROOT))
    a.add_argument('--seconds',type=float,default=19.2)
    a.add_argument('--warm',type=float,default=2.)
    a.add_argument('--lod',type=int,choices=[0,1,2],default=0)
    a.add_argument('--shot',choices=['Face','Portrait','Hairline','LeftEar','RightEar','Crown'],default='Face')
    a.add_argument('--hair',choices=['cards','fibres'],nargs='?',const='fibres',
                   help='Include the groom. Individual fibres are available at LOD 0.')
    a.add_argument('--rotate',action='store_true')
    bench(a.parse_args())
