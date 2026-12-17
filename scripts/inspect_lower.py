"""Matched lower-face probes for replay, including material ownership in motion."""
from pathlib import Path
import argparse, base64, json
from playwright.sync_api import sync_playwright
from served_mesh import observe


VIEWS = {
    # Millimetres from the same registered oral anchor as the viewer.
    'jaw': ([0, -27, -26], -34, -26, 113),
    'chin': ([0, -31, -10], -28, -34, 72),
    'chinReverse': ([0, -31, -10], 28, -34, 72),
    'chinEast': ([-22, -24, -12], -42, -24, 58),
    'chinWest': ([22, -24, -12], 42, -24, 58),
    'throat': ([-15, -47, -58], -56, -28, 122),
    'cheek': ([-38, -7, -21], -31, -5, 68),
    'left': ([38, -7, -21], 31, -5, 68),
    'front': ([0, -3, -6], 0, 0, 66),
    'corner': ([-19, -3, -7], -20, -3, 43),
    'reverse': ([19, -3, -7], 20, -3, 43),
    'profile': ([-22, -3, -7], -87, 0, 52),
    'opposite': ([22, -3, -7], 87, 0, 52),
}

SETUP = """size=>{
  studio.gl.setPixelRatio(1)
  studio.gl.setSize(size,size)
  const a=studio.active,c=studio.camera,k=a.info.ipd/a.info.pupilSpanMm
  const mouth=a.info.framing?.mouth||[0,-.062,.018]
  const centre=a.eyes.clone().add(a.eyes.clone().set(...mouth))
  const cc=document.createElement('canvas'),s=cc.width=cc.height=size
  const ctx=cc.getContext('2d',{alpha:false})
  c.aspect=1
  studio.flight=studio.aligned=null
  window.patch=({view:[p,yaw,pitch,area],mode,time,pass,light,rot})=>{
    const t=centre.clone().add(a.eyes.clone().set(...p).multiplyScalar(k))
    const x=yaw*Math.PI/180,y=pitch*Math.PI/180
    const offset=t.clone().set(Math.sin(x)*Math.cos(y),Math.sin(y),Math.cos(x)*Math.cos(y))
    c.position.copy(t).add(offset.multiplyScalar(.47))
    c.fov=Math.atan(area*k/.94)*360/Math.PI
    c.lookAt(t);c.updateProjectionMatrix()
    studio.light(light,rot)
    const hide=pass.startsWith('no-')?pass.slice(3):null
    const off=pass==='Still'||pass==='Flat'
    studio.debug(hide||off?'Beauty':pass)
    const w=mode==='Rest'?studio.apply({},null,1,0):studio.drive(mode,time,off?0:1,0)
    const old=[]
    a.obj.traverse(x=>{
      if(!x.material)return
      if(x.material.name===hide){
        old.push(()=>{x.visible=true})
        x.visible=false
      }
      if(pass==='Flat'&&x.material.normalScale){
        let s=x.material.normalScale.clone()
        old.push(()=>x.material.normalScale.copy(s))
        x.material.normalScale.set(0,0)
      }
    })
    studio.render()
    for(const f of old)f()
    ctx.fillStyle='#252f33';ctx.fillRect(0,0,s,s)
    ctx.drawImage(studio.canvas,0,0)
    return {image:cc.toDataURL('image/png').split(',')[1],weights:w}
  }
  return {mouth,unit:k}
}"""


def record(browser, args, subject):
    page = browser.new_page(viewport=dict(width=args.size, height=args.size))
    page.on('pageerror',lambda error:print(subject,'page error',error,flush=True))
    page.on('console',lambda message:print(subject,message.text[:400],flush=True)
            if message.type=='error' else None)
    if args.characters:
        from local_assets import mount
        mount(page,args.characters)
    digest = observe(page, subject, args.lod)
    page.goto(f'{args.url.rstrip("/")}/?test=1&c={subject}&lod={args.lod}')
    page.wait_for_function('window.ready===true',timeout=90000)
    if page.evaluate('studio.active.id')!=subject:raise ValueError('Missing '+subject)
    if args.maps:
        from matched import test_maps
        test_maps(page,args.maps,subject)
        strain=args.maps/subject/'maps'/'strain.png'
        if strain.is_file():
            path='/__local_preview__/'+subject+'/strain.png'
            page.route('**'+path,lambda route:route.fulfill(path=strain))
            page.evaluate("""async path=>{
              const blob=await fetch(path).then(r=>r.blob())
              const img=await createImageBitmap(blob,{colorSpaceConversion:'none',premultiplyAlpha:'none'})
              const face=studio.active.obj.getObjectByName('Face').material
              const compile=face.onBeforeCompile,key=face.customProgramCacheKey()
              face.customProgramCacheKey=()=>key+'-strain-study'
              face.onBeforeCompile=function(shader,gl){
                compile.call(this,shader,gl)
                const tex=shader.uniforms.foldAtlas.value
                if(tex.image.width!==img.width||tex.image.height!==img.height)throw Error('Different atlas sizes')
                tex.image=img
                tex.needsUpdate=true
              }
              face.needsUpdate=true
            }""",path)
    meta = page.evaluate(SETUP,args.size)
    observed=digest()
    if args.characters:
        from hashlib import file_digest
        with (args.characters/subject/f'lod{args.lod}.glb').open('rb') as stream:
            if observed!=file_digest(stream,'sha256').hexdigest():raise ValueError('Different mesh served')
    meta.update(mesh=observed,lod=args.lod,previewMaps=bool(args.maps),light=args.light,rotation=args.rotate,
                width=args.size,cameras={k: VIEWS[k] for k in args.views},poses={})
    out=args.out/subject
    out.mkdir(exist_ok=True,parents=True)
    for name in args.poses:
        mode,_,when=name.partition('@')
        time=float(when) if when else None
        for key in args.views:
            for channel in args.passes:
                data=page.evaluate('q=>patch(q)',dict(view=VIEWS[key],mode=mode,time=time,
                    light=args.light,rot=args.rotate,**{'pass':channel}))
                meta['poses'][name]=data['weights']
                (out/f'{key}-{name}-{channel}.png').write_bytes(base64.b64decode(data['image']))
        print(subject,name,flush=True)
    (out/'measurements.json').write_text(json.dumps(meta,indent=2)+'\n')
    page.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--url',default='http://127.0.0.1:5189/')
    parser.add_argument('--characters',type=Path,help='Serve a staged public characters directory over loopback')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--maps',type=Path,help='Optional unpublished texture study on the same geometry')
    parser.add_argument('--lod',type=int,default=0,choices=(0,1,2))
    parser.add_argument('--size',type=int,default=640)
    parser.add_argument('--views',choices=VIEWS,nargs='+',default=['jaw','throat','cheek'])
    parser.add_argument('--poses',nargs='+',default=['Rest','Compress'],
                        help='Viewer clip or clip@fraction')
    parser.add_argument('--passes',nargs='+',default=['Beauty','Clay','Albedo','Tangent','Still'])
    parser.add_argument('--light',default='Capture')
    parser.add_argument('--rotate',type=float,default=0.)
    args=parser.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,
            args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for subject in args.names:record(browser,args,subject)
        browser.close()


if __name__=='__main__':main()
