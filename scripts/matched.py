"""Calibrated expression comparisons in the shipping WebGL renderer."""
import sys,argparse,base64,json
from pathlib import Path
import cv2,numpy as np
from playwright.sync_api import sync_playwright
from plate import plate,ROOT
from PIL import Image,ImageOps,ImageDraw,ImageFont
sys.path.insert(0,str(ROOT/'pipeline'))
from conform import conform
from articulation import pose_weights
from observations import load
from raster import read

from virtual_camera import crop

def test_maps(page,folder,name):
    """Preview a new bake on unchanged geometry without modifying published files."""
    root=folder/name/'maps'
    candidates=['skin.jpg','normal.jpg','orm.png','iris.png','neck.jpg','neck-n.jpg']
    files=[f for f in candidates if (root/f).is_file()]
    if not files:raise FileNotFoundError(root)
    def serve(route):
        f=route.request.url.split('/')[-1]
        if f in files:route.fulfill(path=root/f)
        else:route.abort()
    path='/__local_preview__/'+name+'/'
    page.route('**'+path+'*',serve)
    page.evaluate("""async ([base,files])=>{
      const face=studio.active.obj.getObjectByName('Face').material
      for(const f of files){
        const src=await fetch(base+f).then(r=>r.blob())
        const img=await createImageBitmap(src,{colorSpaceConversion:"none"})
        const bind=t=>{t.image=img;t.needsUpdate=true}
        if(f==='skin.jpg')bind(face.map)
        if(f.startsWith('neck'))studio.active.obj.traverse(o=>{
          if(o.material?.name==='Neck'){
            const map=f==='neck.jpg'?o.material.map:o.material.normalMap
            if(map)bind(map)
          }
        })
        if(f==='normal.jpg')bind(face.normalMap)
        if(f==='orm.png'){
          for(const k of ['aoMap','roughnessMap','metalnessMap'])if(face[k])bind(face[k])
        }
        if(f==='iris.png')studio.active.obj.traverse(o=>{if(o.material?.name==='Iris')bind(o.material.map)})
      }
    }""",[path,files])
    page.unroute('**'+path+'*',serve)

def weights_for(poses,modes):
    """Apply one-sided closure with the shipped corrective weights on each frame."""
    weights=pose_weights()
    if not any(':' in mode for mode in modes):
        return {key:{mode:weights[key] for mode in modes} for key in poses if key in weights}
    import subprocess
    return json.loads(subprocess.check_output(['node','--input-type=module','-e',"""
        import {studyPoses,studyFrame} from './web/poses.js'
        import {resolveMouth} from './web/performance.js'
        const [poses,modes]=JSON.parse(process.argv[1]),out={}
        for(const pose of poses){
          out[pose]={}
          for(const mode of modes){
            const w={...studyPoses[pose]},[,instruction]=mode.split(':')
            if(instruction){
              const [side,amount]=instruction.split('=')
              const q=Number(amount)
              if(!['Left','Right','Both','Amount'].includes(side)||!(q>=0&&q<=1)) throw new Error('Use Beauty:Left=1 for a wink or Beauty:Amount=0.5 for a mid-pose frame')
              if(side==='Amount'){
                out[pose][mode]=resolveMouth(studyFrame(pose,q))
                continue
              }
              for(const k of ['Left','Right'])if(side==='Both'||k===side)w['eyeBlink'+k]=q
            }
            out[pose][mode]=resolveMouth(w)
          }
        }
        console.log(JSON.stringify(out))
    """,json.dumps([poses,modes])],cwd=ROOT))


def subject(page,name,opt):
    d=Path(opt.out)
    d.mkdir(exist_ok=True,parents=True)
    if getattr(opt,'local_assets',False) or getattr(opt,'assets',None):
        from local_assets import mount
        mount(page,getattr(opt,'assets',None) or ROOT/'web/public/characters')
    fit=conform(name)
    center=(np.mean([eye[0] for eye in fit.eyes],0)-[0,fit.eye_y,fit.eye_z])*100
    span=fit.cfg.get('pupilSpanMm',62.5)
    if getattr(opt,'maps',None):
        from capture_set import digest
        spec=json.loads((ROOT/'web/public/characters'/name/'asset.json').read_text())
        if (opt.maps/name/'maps/orbital.png').is_file():
            spec.setdefault('orbitalAtlas',{'file':'orbital.png'})
        if (opt.maps/name/'maps/strain.png').is_file():
            from strain import manifest
            spec['strainAtlas']=manifest()
        for file in ('blink.png','wrinkles.png','labial.png','labial-n.png','orbital.png','strain.png'):
            src=opt.maps/name/'maps'/file
            if src.is_file():
                if 'resources' in spec:spec['resources'][file]=digest(src)
                page.route('**/characters/'+name+'/'+file+'*',lambda route,request,p=src:route.fulfill(path=p))
        page.route('**/characters/'+name+'/asset.json',lambda route,request,j=spec:route.fulfill(json=j))
    page.goto(opt.url+'?test=1&c='+name+'&lens=110')
    page.wait_for_function('window.ready===true',timeout=45000)
    active=page.evaluate('studio.active.id')
    if active!=name:
        raise ValueError(f'Cannot compare {name} with viewer character {active}. Check the published catalog.')
    if getattr(opt,'maps',None):test_maps(page,opt.maps,name)
    if getattr(opt,'rig',None):
        page.evaluate('p=>window.testRig=p',json.loads(opt.rig.read_text())['parameters'])
    if getattr(opt,'omit',None):
        page.evaluate('names=>studio.active.obj.traverse(o=>{if(names.includes(o.material?.name))o.visible=false})',opt.omit)
    page.evaluate("""() => {
      const cc=document.createElement('canvas'),w=cc.width=studio.canvas.width,h=cc.height=studio.canvas.height
      const ctx=cc.getContext('2d',{alpha:false})
      window.calibrationShot=([weights,center,span,windowHeight,debug,lighting,key,detail,angle,bg,parallel])=>{
        const a=studio.active,eye=a.eyes,scale=a.info.ipd/span
        studio.flight=null
        const target=eye.clone().add(eye.clone().set(...center).multiplyScalar(scale))
        studio.registerView(target,angle,windowHeight*scale,parallel)
        studio.light(lighting,key)
        a.surface.scatter.value=debug==='NoWrap'?0:.88
        const p=window.testRig
        if(p){
          const light=studio.lamps[0],distance=light.position.length()
          light.position.set(p.horizontal,p.vertical,1).setLength(distance)
          light.color.setRGB(1.,p.green,p.blue)
          light.shadow.intensity=p.shadow
          studio.lamps.forEach((v,i)=>{v.intensity=[p.key,p.fill,p.leftRim,p.rightRim][i]})
          studio.bounce.intensity=p.sky
        }
        if(a.surface.reflection)a.surface.reflection.value=debug==='Matte'?0:(p?.reflection??studio.panelEnergy??1.)
        a.surface.foldResponse?.value.set(
          ['Flat','Pressure'].includes(debug)?0:1,['Flat','Slope'].includes(debug)?0:1)
        studio.debug(['NoWrap','Matte','Flat','Pressure','Slope'].includes(debug)?'Beauty':debug)
        studio.apply(weights,null,detail,0);studio.render()
        ctx.fillStyle=bg;ctx.fillRect(0,0,w,h)
        ctx.drawImage(studio.canvas,0,0)
        return cc.toDataURL('image/png').split(',')[1]
      }
    }""")
    samples=weights_for(opt.poses,opt.mode)
    for view in opt.views:
        grid=[]
        for k in opt.poses:
            if k not in fit.studies:continue
            result=crop(fit,k,view,opt.width,opt.height,opt.reference)
            if result is None:continue
            ref,target,s,basis=result
            path=d/(name+'-'+view+'-'+k)
            row=[Path(str(path)+'-ref.jpg')]
            Image.fromarray(ref).save(row[0],quality=98,subsampling=0)
            bg='#252f33'
            if opt.match_background:
                values=np.median(np.vstack([ref[:20,:20],ref[:20,-20:]]).reshape(-1,3),0)
                bg='#%02x%02x%02x'%tuple(np.uint8(values))
            for mode in opt.mode:
                data=page.evaluate('v=>calibrationShot(v)',[samples[k][mode],(target-center).tolist(),span,opt.height/s,mode.split(':')[0],opt.lighting,opt.key,opt.detail,opt.angle+float(np.arctan2(basis[2,0],basis[2,2])),bg,not getattr(opt,'perspective',False)])
                row.append(Path(str(path)+'-'+mode+'.png'))
                row[-1].write_bytes(base64.b64decode(data))
            grid.append(row)
        if not grid:continue
        plate(d/(name+'-'+view+'-comparison.jpg'),grid,['NANO BANANA   /   REFERENCE']+[k.upper()+'   /   WEBGL' for k in opt.mode],width=opt.plate,aspect=opt.width/opt.height)
        print(name,view,len(grid),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--out',required=True)
    a.add_argument('--local-assets',action='store_true',help='Use assets and catalog from this workspace with an existing local viewer')
    a.add_argument('--assets',type=Path,help='Optional prior characters directory for fixed-camera regression comparisons')
    a.add_argument('--maps',type=Path,help='Optional preview directory containing <name>/maps/ with local bake replacements')
    a.add_argument('--poses',nargs='+',default=['neutral','closedSmile','gentle','full','stretch'])
    a.add_argument('--views',nargs='+',default=['mouth'])
    a.add_argument('--omit',nargs='+',help='Hide selected material groups for occlusion diagnostics')
    a.add_argument('--mode',nargs='+',help='Use Beauty:Left=1 for a wink, Clay:Both=0.5 for half closure or Beauty:Amount=0.5 at the midpoint of the motion',default=['Beauty','Albedo','Clay'])
    a.add_argument('--names',nargs='+')
    a.add_argument('--width',type=int,default=944)
    a.add_argument('--height',type=int,default=620)
    a.add_argument('--key',type=float,default=0)
    a.add_argument('--detail',type=float,default=1)
    a.add_argument('--reference',default='front')
    a.add_argument('--match-background',action='store_true',help='Use the median reference background for a controlled comparison')
    a.add_argument('--perspective',action='store_true',help='Use the old 4 m perspective camera for historical comparisons')
    a.add_argument('--angle',type=float,default=0.)
    a.add_argument('--lighting',default='Capture')
    a.add_argument('--rig',type=Path,help='Preview the lighting parameters from fit_lighting.py')
    a.add_argument('--plate',type=int,default=470)
    o=a.parse_args()
    from plate import selection
    o.names=selection(o.names)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport=dict(width=o.width,height=o.height))
        page.on('pageerror',lambda e: print(e,flush=True))
        page.on('console',lambda m:print(m.type,m.text[:1400],flush=True) if m.type in ['error'] else None)
        page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
        for name in o.names:subject(page,name,o)
        browser.close()
