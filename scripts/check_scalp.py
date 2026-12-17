"""Calibrated viewer closeups for the pinna, scalp seams and crown."""
from pathlib import Path
import argparse,sys,base64,json
import numpy as np
from playwright.sync_api import sync_playwright
from plate import ROOT,plate
sys.path.insert(0,str(ROOT/'pipeline'))
from conform import conform,EAR_EDGE,EAR_ROOT,mirror
from articulation import normalised
from matched import test_maps
from shadow_review import ANGLES

def targets(fit):
    eyes=np.mean([v[0] for v in fit.eyes],axis=0)
    origin=normalised(fit,eyes)
    points=normalised(fit,fit.v)
    result={}
    for s,tag in [(1,'left'),(-1,'right')]:
        ids=np.r_[EAR_ROOT,EAR_EDGE]
        if s<0:ids=mirror()[ids]
        anchor=np.median(points[ids],axis=0)
        anchor[1]=(points[ids,1].max()+points[ids,1].min())*.5
        for deg in (0,10,20,30,45,60,75,88,121,145,163):
            result[tag+str(deg)]=[(anchor-origin).tolist(),s*deg,0 if deg<88 else 6,104]
    top=points[np.argmax(points[:,1])]
    for k,yaw,pitch,size in [('crown',0,89,181),('vault',0,49,164),('occiput',180,49,170),('rear',180,2,222)]:
        c=top.copy()
        c[0]=0
        if k=='rear':c[1]=-5
        if k=='vault':c[2]+=36
        if k=='occiput':c[2]-=36
        result[k]=[(c-origin).tolist(),yaw,pitch,size]
    # A true overhead view foreshortens the lines that appear when a
    # frontal guide stretches across the pole. Frame the apex head-on too.
    for yaw,pitch,key in [(0,0,'topFront'),(22,16,'topLeft'),(-22,16,'topRight')]:
        c=top.copy()
        c[0]=0
        c[1]-=11
        c[2]+=26
        result[key]=[(c-origin).tolist(),yaw,pitch,106]
    return result


def compare(page,name,o):
    folder=o.out/name
    folder.mkdir(exist_ok=True,parents=True)
    # Keep the camera fixed in the eye frame even when an ear moves.
    previous=getattr(o,'cameras',None)
    spec=json.loads((previous/name/'cameras.json').read_text()) if previous else targets(conform(name))
    page.goto(o.url+'?test=1&c='+name)
    page.wait_for_function('window.ready===true',timeout=45000)
    if o.maps:test_maps(page,o.maps,name)
    page.evaluate("""() => {
      const cc=document.createElement('canvas'),s=cc.width=cc.height=studio.canvas.width
      const ctx=cc.getContext('2d',{alpha:false})
      window.inspectPatch=([[centre,yaw,pitch,area],mode,rot,clear])=>{
        const a=studio.active,c=studio.camera,k=a.info.ipd/a.info.pupilSpanMm
        const t=a.eyes.clone().add(a.eyes.clone().set(...centre).multiplyScalar(k))
        const x=yaw*Math.PI/180,y=pitch*Math.PI/180
        studio.flight=null
        const offset=t.clone().set(Math.sin(x)*Math.cos(y),Math.sin(y),Math.cos(x)*Math.cos(y))
        c.position.copy(t).add(offset.multiplyScalar(1.7))
        c.fov=Math.atan(area*k/3.4)*360/Math.PI
        c.lookAt(t);c.updateProjectionMatrix()
        studio.light('Studio',rot);studio.debug(mode)
        if(clear)studio.lamps[0].shadow.intensity=0
        studio.apply({},null,1,0);studio.render()
        ctx.fillStyle='#252f33';ctx.fillRect(0,0,s,s)
        ctx.drawImage(studio.canvas,0,0)
        return cc.toDataURL('image/png').split(',')[1]
      }
    }""")
    keys=o.keys or list(spec)
    frames=[]
    for key in keys:
        src=[]
        for mode in o.mode:
            file=folder/(key+'-'+mode+'.png')
            b=page.evaluate('q=>inspectPatch(q)',[spec[key],mode,o.light])
            file.write_bytes(base64.b64decode(b))
            src.append(file)
        frames.append(src)
        if getattr(o,'probe_shadows',False):
            for rot in ANGLES.get(key,()):
                for clear,suffix in [(False,'lit'),(True,'clear')]:
                    file=folder/f'{key}-key{rot}-{suffix}.png'
                    b=page.evaluate('q=>inspectPatch(q)',[spec[key],'Beauty',rot,clear])
                    file.write_bytes(base64.b64decode(b))
    (folder/'cameras.json').write_text(json.dumps(spec,indent=2))
    from PIL import Image,ImageDraw
    w=o.plate
    canvas=Image.new('RGB',(len(o.mode)*w,len(keys)*(w+24)),'#161c20')
    pen=ImageDraw.Draw(canvas)
    for i,files in enumerate(frames):
        for j,path in enumerate(files):
            at=(w*j,i*(w+24))
            pen.text((at[0]+7,at[1]+4),keys[i]+'   /   '+o.mode[j],fill='#dae3e1')
            with Image.open(path) as im:canvas.paste(im.resize((w,w),Image.Resampling.LANCZOS),(at[0],at[1]+23))
    canvas.save(folder/'comparison.jpg',quality=95,subsampling=0)
    print(name,len(keys),'views',o.mode,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--names',nargs='+',required=True)
    a.add_argument('--keys',nargs='+')
    a.add_argument('--width',type=int,default=636)
    a.add_argument('--mode',nargs='+',default=['Beauty','Albedo','Clay','Tangent'])
    a.add_argument('--light',type=float,default=0)
    a.add_argument('--plate',type=int,default=274)
    a.add_argument('--maps',type=Path)
    a.add_argument('--cameras',type=Path,help='Reuse subject camera files from an earlier output directory')
    a.add_argument('--probe-shadows',action='store_true',help='Pair each 88 degree ear with three lit and shadow-free Studio views')
    a.add_argument('--local-assets',action='store_true')
    opt=a.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for name in opt.names:
            page=browser.new_page(viewport=dict(width=opt.width,height=opt.width))
            errors=[]
            page.on('pageerror',lambda e: errors.append(str(e)))
            page.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
            if opt.local_assets:
                from local_assets import mount
                mount(page,ROOT/'web/public/characters')
            compare(page,name,opt)
            page.close()
            if errors:raise RuntimeError(errors)
        browser.close()
