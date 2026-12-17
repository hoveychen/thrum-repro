"""Render local subject stress views in a temporary, empty Chromium profile."""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
dst=ROOT/'.cache'
def render(page,c,poses):
    page.goto('http://127.0.0.1:5189/?c='+c+'&test=1')
    page.wait_for_function('window.ready===true',timeout=30000)
    print(c,page.evaluate("""() => {let gl=document.querySelector('canvas').getContext('webgl2');return gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL)}"""),flush=True)
    for k in poses:
        if k[0].isupper():
            parts=k.split('_')
            page.evaluate("([key,time,detail])=>{turn(0,.63);drive(key,time,detail)}",[parts[0],float(parts[1]) if len(parts)>1 and parts[1]!='off' else None,'off' not in parts])
            page.evaluate('()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(1))))')
            page.screenshot(path=dst/(c+'-'+k+'.png'))
            print(k,flush=True)
            continue
        data={'hero':[0,{}],'three':[.65,{}],'profile':[1.43,{}],'rear':[3.14,{}],'face':[0,{}],'side':[1.35,{}],'angle':[.62,{}],'blink':[0,{'eyeBlinkLeft':1,'eyeBlinkRight':1}],'smile':[0,{'mouthSmileLeft':.9,'mouthSmileRight':.9,'jawOpen':.27,'cheekSquintLeft':.45,'cheekSquintRight':.45,'mouthUpperUpLeft':.4,'mouthUpperUpRight':.4}],'open':[.2,{'jawOpen':.8}],'eyes':[0,{}]}
        if k in ('full','portrait','chest'):
            page.evaluate('([a,b])=>pose(a,b)',{'full':[.94,4.55],'portrait':[1.64 if c=='ivar' else 1.53,1.31],'chest':[1.35,2.4]}[k])
            page.wait_for_timeout(300)
            page.screenshot(path=dst/(c+'-'+k+'.png'))
            continue
        a,w=data[k]
        page.evaluate('([a,w,z])=>{turn(a,z); setShape(w)}',[a,w,.275 if k=='eyes' else (.85 if k in ('hero','three','profile','rear') else .61)])
        page.evaluate('()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(1))))')
        page.screenshot(path=dst/(c+'-'+k+'.png'))
        print(k,flush=True)
if __name__=='__main__':
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport={'width':950,'height':920})
        page.on('pageerror',lambda e:print('PAGE ERROR',e,flush=True))
        page.on('console',lambda m:print(m.type,m.text[:1300],flush=True) if m.type in ['error','warning'] else None)
        for c in ['ivar','mara']:render(page,c,sys.argv[1:] or ['face','angle','side','blink','smile','open'])
        browser.close()
