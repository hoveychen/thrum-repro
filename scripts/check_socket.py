"""Look for holes around the eyes in the real renderer, including blink in-betweens."""
import argparse,json
from pathlib import Path
from playwright.sync_api import sync_playwright

SWEEP="""() => {
 const g=studio.gl.getContext(), w=g.drawingBufferWidth,h=g.drawingBufferHeight
 const dx=Math.floor(.30*w),dy=Math.floor(.40*h),nx=Math.floor(.39*w),ny=Math.floor(.22*h)
 const pixels=new Uint8Array(nx*ny*4)
 const flags=[]
 let tested=0
 const a=studio.active
 for(const sign of [-1,1]){
    const side=sign===1?'Left':'Right'
    for(const angle of [0,25,40,45,52,60]){
      studio.preset('Eyes',false)
      const t=studio.controls.target
      t.x+=sign*a.info.ipd*.5
      t.z-=.003
      studio.camera.position.copy(t)
      studio.camera.position.z+=.122*Math.cos(angle*Math.PI/180)
      studio.camera.position.x+=.122*sign*Math.sin(angle*Math.PI/180)
      studio.controls.update()
      for(const gaze of ['','eyeLookOut','eyeLookIn','eyeLookUp','eyeLookDown']){
        for(const blink of [0,.24,.51,.73,1]){
          const pose={['eyeBlink'+side]:blink}
          if(gaze)pose[gaze+side]=1
          studio.apply(pose,null,1,0)
          studio.render()
          g.readPixels(dx,dy,nx,ny,g.RGBA,g.UNSIGNED_BYTE,pixels)
          let count=0,x=0,y=0
          for(let k=3;k<pixels.length;k+=4)if(pixels[k]<249){
            count++
            x+=(k>>2)%nx
            y+=Math.floor((k>>2)/nx)
          }
          if(count)flags.push({side,angle,gaze,blink,count,center:[Math.round(dx+x/count),Math.round(h-dy-y/count)]})
          tested++
        }
      }
    }
 }
 return {tested,width:w,height:h,region:[dx,h-dy-ny,nx,ny],flags}
}"""

if __name__=='__main__':
    import sys
    ROOT=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(ROOT/'pipeline'))
    from capture_set import bundled_roster
    a=argparse.ArgumentParser()
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--out',type=Path,default=Path('.cache/check-socket.json'))
    a.add_argument('--names',nargs='+',default=bundled_roster(ROOT))
    a.add_argument('--levels',type=int,nargs='+',default=[0])
    o=a.parse_args()
    o.out.parent.mkdir(exist_ok=True,parents=True)
    records={}
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for c in o.names:
            for level in o.levels:
                page=browser.new_page(viewport=dict(width=1000,height=680))
                page.on('pageerror',lambda e: errors.append(str(e)))
                page.on('console',lambda m:errors.append(m.text[:1400]) if m.type=='error' else None)
                page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
                page.goto(o.url+'?test=1&c='+c+'&lod='+str(level))
                page.wait_for_function('window.ready===true',timeout=45000)
                item=page.evaluate(SWEEP)
                key=c+'-lod'+str(level)
                records[key]=item
                print(key,'frames',item['tested'],'flagged',len(item['flags']),item['flags'][:1],flush=True)
                page.close()
        browser.close()
    o.out.write_text(json.dumps(dict(samples=records,errors=errors),indent=2)+'\n')
    if errors or any(q['flags'] for q in records.values()):raise SystemExit(1)
