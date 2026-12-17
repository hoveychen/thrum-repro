"""Frame-matched WebGL study of groom layers, including a neutral front view."""
from pathlib import Path
import argparse, sys, base64
from playwright.sync_api import sync_playwright
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import roster
from hair_config import OPTIONS


def run(o,assets=None):
    characters=getattr(o,'characters',None)
    if characters and assets:raise ValueError('Specify either a full catalog or a hair trial')
    root=characters.resolve().parents[2] if characters else ROOT
    o.out.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for name in roster(o.names):
            page = browser.new_page(viewport={'width':o.size,'height':o.size})
            errors = []
            loaders = []
            page.on('request',lambda r:loaders.append(r.url) if 'GLTFLoader' in r.url else None)
            def report(e):
                errors.append(str(e))
                print('Viewer error',str(e)[:1600],flush=True)
            page.on('pageerror',report)
            page.on('console',lambda msg:report(msg.text) if msg.type=='error' else None)
            page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
            if characters:
                from local_assets import mount
                mount(page,characters)
            elif assets:
                # Private hairstyle trials use the ordinary viewer and face
                # but serve their own catalog and separately verified hair.
                page.route('**/characters/catalog.json',lambda req:req.fulfill(path=assets/'catalog.json'))
                from local_assets import address
                files=('lod0.glb','lod1.glb','lod2.glb','roots.bin','strands.bin')
                url=address(assets,tuple(name+'/hair/'+file for file in files))+name+'/hair/'
                def serve_mesh(file):
                    return lambda route:route.continue_(url=url+file)
                for file in files:
                    page.route(f'**/characters/{name}/hair/{file}*',
                               serve_mesh(file))
            style=getattr(o,'style',None)
            page.goto(o.url+'?test=1&hair=1&c='+name+'&lens=110&lod='+str(getattr(o,'lod',0))+
                      ('&style='+style if style else ''))
            page.wait_for_function('window.ready===true',timeout=60000)
            if page.evaluate('studio.active.id')!=name:
                raise ValueError('Missing subject '+name)
            if getattr(o,'expected',None):
                current=page.evaluate('studio.active.hair.profile')
                if current['resources']!=o.expected['resources'] or current['head']!=o.expected['head']:
                    raise ValueError('The viewer is serving a different revision of '+name)
            if style and page.evaluate('studio.active.hair.profile.style')!=style:
                raise ValueError('Missing style '+name+'/'+style)
            if getattr(o,'scan',None):
                page.route('**/study.glb',lambda r:r.fulfill(path=o.scan/(name+'.glb')))
                page.evaluate("""async module=>{
                  const {GLTFLoader}=await import(module)
                  const study=(await new GLTFLoader().loadAsync('/study.glb')).scene
                  study.traverse(v=>{if(v.isMesh)v.castShadow=v.receiveShadow=true})
                  studio.active.obj.getObjectByName('Head').add(study)
                  window.study=study
                }""",loaders[0])
            page.evaluate("""light => {
              const src=studio.canvas
              const aux=document.createElement('canvas'), w=aux.width=src.width,h=aux.height=src.height
              const ctx=aux.getContext('2d',{alpha:false})
              const bg=ctx.createRadialGradient(w*.52,h*.47,0,w*.5,h*.46,h*.76)
              bg.addColorStop(0,'#647078')
              bg.addColorStop(1,'#273036')
              studio.light(light,0)
              studio.drive('Reel',0,1,0)
              studio.active.hair.update(0,0,1,false)
              window.photo=({angle,mode,ear,hairline,crown,isolated,temple,nape})=>{
                // Every layer uses the same fitted camera. A preceding bare
                // pass must not crop the next view to the smaller naked head.
                const mesh=studio.active.obj.getObjectByName('Hair')
                mesh.visible=true
                studio.preset(crown?'Crown':angle===0?'Portrait':'Turn',false)
                if(isolated){
                  // Fixed millimetre gate and near-orthographic projection.
                  // Skin is a depth occluder in this pass.
                  studio.apply({},null,1,0)
                  const target=studio.active.eyes.clone()
                  target.y+=isolated.center[1]*.001
                  target.z+=isolated.center[2]*.001
                  studio.camera.fov=2*Math.atan(isolated.width*.001/32)*180/Math.PI
                  studio.camera.near=15
                  studio.camera.far=17
                  studio.camera.updateProjectionMatrix()
                  studio.fly(target,target.clone().set(0,0,16),false)
                  studio.active.obj.traverse(obj=>{
                    if(!obj.isMesh||['Hair','Render Strands','Undercoat','Interpolated fibres'].includes(obj.name))return
                    obj.material.colorWrite=false
                  })
                }
                if(ear||hairline||temple||nape){
                  const target=studio.active.eyes.clone()
                  const [x,y,z,gate]=temple?[temple*.075,-.042,-.043,.174]:
                    nape?[0,-.061,-.151,.225]:ear?[0,-.008,-.072,.14]:[0,.057,-.022,.18]
                  target.x+=x
                  target.y+=y
                  target.z+=z
                  studio.camera.fov=2*Math.atan(gate/3.2)*180/Math.PI
                  studio.camera.updateProjectionMatrix()
                  studio.fly(target,target.clone().set(0,0,1.67),false)
                  studio.apply({},null,1,0)
                }
                studio.orbitAt(angle)
                studio.active.hair.fibres=mode==='all'||mode==='filaments'
                mesh.visible=mode!=='bare'&&!window.study
                if(window.study)window.study.visible=mode!=='bare'
                mesh.castShadow=mode==='cards'||mode==='all'
                mesh.material.visible=mode==='cards'||mode==='all'
                if(mesh.getObjectByName('Undercoat'))mesh.getObjectByName('Undercoat').visible=mode!=='filaments'
                studio.render()
                ctx.fillStyle=isolated?'#ffffff':bg
                ctx.fillRect(0,0,w,h)
                ctx.drawImage(src,0,0)
                return aux.toDataURL('image/png').split(',')[1]
              }
            }""",getattr(o,'light','Studio'))
            isolated=None
            angles=[1.56,-1.56,1.12,-1.12,1.99,-1.99] if getattr(o,'ear',False) else o.angles
            if getattr(o,'isolated',False):
                import json,math
                from exported import parse, joint_origins
                face=root/'exports'/name/'face.glb'
                joints=joint_origins(face,('EyeLeft','EyeRight'))
                midpoint=(joints['EyeLeft']+joints['EyeRight'])*.5
                vertices=dict(parse(face,('Face',),neutral=True))['Face'][0]
                crown=json.loads((face.parent/'hair/hair.json').read_text())['tripo']['crownMm']
                isolated=dict(center=[0.,.1*crown,.423*float((vertices[:,2]-midpoint[2]).min())*1000],
                              width=o.gate,size=o.size)
                angles=[0,math.pi/2,math.pi,-math.pi/2]
                (o.out/(name+'-camera.json')).write_text(json.dumps(isolated,indent=2))
            for j,angle in enumerate(angles):
                for mode in o.modes:
                    b64 = page.evaluate('opt=>photo(opt)',dict(angle=angle,mode=mode,ear=getattr(o,'ear',False),crown=getattr(o,'crown',False),
                                                               hairline=getattr(o,'hairline',False),isolated=isolated,
                                                               temple=getattr(o,'temple',None),nape=getattr(o,'nape',False)))
                    (o.out/f'{name}-{j}-{mode}.png').write_bytes(base64.b64decode(b64))
                print(name,j,'frame',angle,flush=True)
            if errors: raise ValueError(errors[0])
            page.close()
        browser.close()


if __name__=='__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--size',type=int,default=1024)
    a.add_argument('--light',choices=['Studio','Capture','Soft','Study','Raking'],default='Studio')
    a.add_argument('--lod',type=int,choices=[0,1,2],default=0)
    a.add_argument('--style',choices=OPTIONS,help='Select a published hairstyle')
    framing=a.add_mutually_exclusive_group()
    framing.add_argument('--ear',action='store_true',help='Inspect both ears at three angles each')
    framing.add_argument('--temple',type=int,nargs='?',const=1,choices=[1,-1],help='Frame the temple on the right or left in a front view')
    framing.add_argument('--nape',action='store_true',help='Inspect the nape and any low knot')
    framing.add_argument('--hairline',action='store_true',help='Frame the hairline at the requested angles')
    framing.add_argument('--crown',action='store_true',help='Look down on the part and the crown at the requested angles')
    framing.add_argument('--isolated',action='store_true',help='Four hair-only views with the exact head as the depth mask')
    a.add_argument('--gate',type=float,default=354.,help='Square field of view in mm for isolated views')
    a.add_argument('--angles',type=float,nargs='+',default=[0,1.3,3.14159265,-.84])
    a.add_argument('--modes',nargs='+',choices=['all','cards','filaments','undercoat','bare'],default=['all'])
    a.add_argument('--out',type=Path,default=Path('.cache/hair-compare'))
    a.add_argument('--assets',type=Path,help='Read a private catalog and hair from this characters directory')
    a.add_argument('--characters',type=Path,help='Read the entire staged web/public/characters tree with matching exports')
    a.add_argument('--scan',type=Path,help='Inspect a private head-local study from hair_scan.py on the same actor')
    o=a.parse_args()
    run(o,o.assets)
