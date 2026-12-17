"""Render different texture bakes on the SAME mesh. Test textures stay outside the web root."""
import sys,argparse,base64
from pathlib import Path
from playwright.sync_api import sync_playwright
from plate import plate,ROOT,Image

def shoot(page,name,o):
    folder=ROOT/o.out
    folder.mkdir(exist_ok=True,parents=True)
    src=ROOT/'sources'/name
    pathmap={
      'Original':src/'scan/original.jpg','DirectUV':src/'scan/directUV.png',
      'FirstTripo':src/'scan/tripo-first.jpg','Projection':src/'scan/projection.jpg','Tripo':src/'scan/retexture.jpg',
      'Hybrid':src/'maps/base.jpg','Bare':src/'maps/skin.jpg',
    }
    if o.baseline:pathmap['Before']=ROOT/o.baseline/name/'before.jpg'
    for k,path in pathmap.items():
        page.route('**/__study/'+k,lambda route,request:route.fulfill(path=pathmap[request.url.split('/')[-1]]))
    page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
    page.goto(o.url+'?test=1&c='+name+'&lens='+str(o.lens))
    page.wait_for_function('window.ready===true',timeout=45000)
    page.evaluate("""({wide,debug,angle,hair})=>{
      const cc=document.createElement('canvas'),w=cc.width=studio.canvas.width,h=cc.height=studio.canvas.height
      const ctx=cc.getContext('2d',{alpha:false})
      const gradient=ctx.createRadialGradient(w*.52,h*.5,h*.14,w*.49,h*.51,h*.75)
      gradient.addColorStop(0,'#4e595d');gradient.addColorStop(1,'#11181b')
      const skin=studio.active.obj.getObjectByName('Face').material
      const groom=studio.active.obj.getObjectByName('Groom')
      if(groom)groom.visible=hair
      const orig=skin.map
      window.mapTest=async name=>{
        if(skin.map!==orig)skin.map.dispose()
        const texture=orig.clone()
        const img=new Image()
        img.src='/__study/'+name
        await img.decode()
        texture.source=new orig.source.constructor(img)
        texture.needsUpdate=true
        skin.map=texture
      }
      window.shot=theta=>{
        studio.debug(debug)
        studio.drive('Idle',0,1,0)
        studio.light('Studio',angle)
        const a=theta*Math.PI/180
        const camera=studio.camera,ctl=studio.controls
        const target=studio.home.clone()
        target.z-=.054
        target.y+=.004
        const d=wide*Math.tan(13*Math.PI/180)/Math.tan(camera.fov*Math.PI/360)
        ctl.target.copy(target)
        camera.position.set(target.x+Math.sin(a)*d,target.y,target.z+Math.cos(a)*d)
        ctl.update()
        studio.render()
        ctx.fillStyle=gradient;ctx.fillRect(0,0,w,h);ctx.drawImage(studio.canvas,0,0)
        return cc.toDataURL('image/jpeg',.98).split(',')[1]
      }
    }""",vars(o))
    for k in o.maps:
        page.evaluate('k=>mapTest(k)',k)
        for t in o.degrees:
            file=folder/(name+'-'+k+str(t)+'.jpg')
            file.write_bytes(base64.b64decode(page.evaluate('theta=>shot(theta)',t)))
        print(name,k,flush=True)
    names={'FirstTripo':'TRIPO   /   FIRST','Original':'FIRST BAKE','DirectUV':'NANO   /   DIRECT UV','Projection':'SIX VIEWS','Tripo':'TRIPO   /   4K PASS','Hybrid':'COMBINED','Bare':'COMBINED   /   SKIN','Before':'BEFORE'}
    plate(folder/(name+'-grid.jpg'),[[folder/(name+'-'+k+str(t)+'.jpg') for k in o.maps] for t in o.degrees],[names[k] for k in o.maps],width=505,aspect=.875)
    page.close()
if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT/'pipeline'))
    from capture_set import bundled_roster
    a=argparse.ArgumentParser()
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--out',default='.cache/textureTest')
    a.add_argument('--baseline',help='Folder with a preceding albedo map per subject')
    a.add_argument('--names',nargs='+',default=bundled_roster(ROOT))
    a.add_argument('--maps',nargs='+',default=['Original','DirectUV'])
    a.add_argument('--degrees',nargs='+',type=int,default=[0,48,90])
    a.add_argument('--lens',type=float,default=110)
    a.add_argument('--wide',type=float,default=.591)
    a.add_argument('--angle',type=float,default=0)
    a.add_argument('--debug',default='Beauty')
    a.add_argument('--hair',action='store_true')
    o=a.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for c in o.names:
            page=browser.new_page(viewport=dict(width=940,height=1050))
            page.on('pageerror',lambda e: print(e,flush=True))
            page.on('console',lambda m:print(m.type,m.text[:1400],flush=True) if m.type in ['error'] else None)
            shoot(page,c,o)
        browser.close()
