"""Look development under a fixed lens and expression, rendered by the test viewer."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from plate import plate,ROOT,selection
import argparse,base64

styles={
  'Studio':(6,0,[2.78,.59,2.1,.60,.63,1.19]),
  'Portrait':(6,6,[3.19,.32,2.69,.55,.39,1.035]),
  'Filmic':(4,4,[2.7,.58,2.26,.39,.45,.72]),
  'Neutral':(7,3,[2.68,.78,2.17,.54,.66,1.03]),
  'Softbox':(7,11,[2.8,.58,2.6,.47,.47,1.03])
}

def shot(page,name,o):
    page.goto(o.url+'?test=1&c='+name)
    page.wait_for_function('window.ready===true',timeout=45000)
    page.evaluate("""() => {
      const cc=document.createElement('canvas'),w=cc.width=studio.canvas.width,h=cc.height=studio.canvas.height
      const ctx=cc.getContext('2d',{alpha:false})
      const gradient=ctx.createRadialGradient(w*.52,h*.5,h*.14,w*.49,h*.51,h*.75)
      gradient.addColorStop(0,'#4e595d');gradient.addColorStop(1,'#11181b')
      window.portrait=([map,az,light,rot,lens])=>{
        studio.gl.toneMapping=map
        studio.gl.toneMappingExposure=light[5]
        studio.lamps.forEach((v,i)=>{v.intensity=light[i]})
        studio.bounce.intensity=light[4]
        studio.rig.rotation.y=az*Math.PI/180
        const dist=.585*lens/52
        studio.camera.fov=360/Math.PI*Math.atan(12/lens)
        studio.camera.updateProjectionMatrix()
        studio.turn(rot*Math.PI/180,dist)
        studio.apply({},null,1,0)
        studio.render()
        ctx.fillStyle=gradient;ctx.fillRect(0,0,w,h);ctx.drawImage(studio.canvas,0,0)
        return cc.toDataURL('image/jpeg',.98).split(',')[1]
      }
    }""")
    for deg in (0,-29):
        for key,(mapper,az,lamps) in styles.items():
            src=page.evaluate('a=>portrait(a)',[mapper,az,lamps,deg,float(key) if o.lenses else 52])
            (o.out/f'{name}-{key}{deg}.jpg').write_bytes(base64.b64decode(src))
    print(name,'shot',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--out',type=Path,default=ROOT/'.cache/grades')
    a.add_argument('--lenses',action='store_true')
    a.add_argument('--names',nargs='+')
    o=a.parse_args()
    cast=selection(o.names)
    if o.lenses:styles={str(lens):(6,5,[3.0,.41,2.38,.55,.49,1.08]) for lens in (52,85,110,155)}
    o.out.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for name in cast:
            page=browser.new_page(viewport=dict(width=940,height=1050))
            page.on('pageerror',lambda e: print(e,flush=True))
            page.on('console',lambda m:print(m.type,m.text[:1400],flush=True) if m.type in ['error'] else None)
            page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
            shot(page,name,o)
            page.close()
        browser.close()
        for angle in [0,-29]:
            plate(o.out/f'swatch{angle}.jpg',[[o.out/f'{c}-{k}{angle}.jpg' for k in styles] for c in cast],list(styles),width=510,aspect=.895)
