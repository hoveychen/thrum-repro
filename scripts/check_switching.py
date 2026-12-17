"""Compare a fresh portrait with the same rig after swaps, LOD changes and a stale response."""
import argparse,base64,hashlib,json
from pathlib import Path
from PIL import Image,ImageChops,ImageStat
from playwright.sync_api import sync_playwright
from plate import ROOT,selection,plate

# Freeze camera, expression time, head motion, light and GPU viewport. Include
# the whole chin and both cheeks where reading a stale speech row is obvious.
FRAME="""([pose,view])=>{
  const a=studio.active,k=a.info.ipd/a.info.pupilSpanMm,c=studio.camera,t=a.eyes.clone()
  t.y-=k*41
  studio.flight=null
  c.position.copy(t);c.position.z+=k*765;c.position.x-=k*73
  c.fov=2*Math.atan(72/765)*180/Math.PI;c.lookAt(t);c.updateProjectionMatrix()
  studio.light('Capture',0)
  if(pose==='Neutral')studio.apply({},null,1,0)
  else studio.drive(pose,pose==='Speech'?.34:undefined,1,0)
  studio.debug(view);studio.render()
  return [a.id,a.level,studio.canvas.toDataURL('image/png').split(',')[1]]
}"""


def check(browser,opt):
    names=selection(opt.names)
    work=opt.work
    work.mkdir(parents=True,exist_ok=True)
    errors=[]
    samples=[]
    baseline={}
    poses=[('Neutral','Beauty'),('Neutral','Albedo'),('Smile','Beauty'),('Speech','Beauty')]

    def page():
        p=browser.new_page(viewport=dict(width=620,height=610))
        p.on('pageerror',lambda e:errors.append(str(e)))
        p.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
        return p

    def start(p,name):
        p.goto(opt.url.rstrip('/')+'/?test=1&shot=Portrait&lens=110&c='+name)
        p.wait_for_function('window.ready===true',timeout=60000)

    def switch(p,name,level):
        p.evaluate("""async ([name,lod])=>{
            await studio.load(name,lod)
            await studio.active.appearance()
            if(studio.active.id!==name||studio.active.level!==lod)throw Error('Incorrect selection')
        }""",[name,level])

    def record(p,name,stage):
        for pose,view in poses:
            actual,lod,image=p.evaluate(FRAME,[pose,view])
            if actual!=name or lod:raise ValueError('Wrong subject or LOD')
            key=f'{name}-{pose}-{view}'
            path=work/f'{key}-{stage}.png'
            path.write_bytes(base64.b64decode(image))
            if stage=='direct':
                baseline[key]=hashlib.sha256(path.read_bytes()).hexdigest()
                continue
            with Image.open(work/f'{key}-direct.png') as a,Image.open(path) as b:
                delta=ImageChops.difference(a.convert('RGB'),b.convert('RGB'))
                mean=max(ImageStat.Stat(delta).mean)
                peak=max(x[1] for x in delta.getextrema())
            samples.append(dict(frame=key,via=stage,mean=round(mean,6),peak=peak))
        print(name,stage,flush=True)

    for name in names:
        p=page()
        start(p,name)
        record(p,name,'direct')
        p.close()
    p=page()
    start(p,names[-1])
    for cycle in range(2):
        for name in names:
            switch(p,name,0)
            record(p,name,'switch'+str(cycle))
    for name in names:
        for lod in (1,2):
            switch(p,name,lod)
            p.evaluate("""()=>{studio.drive('Speech',.34);studio.render()}""")
            switch(p,name,0)
            record(p,name,'lod'+str(lod))
    p.close()

    # Supply valid PNG bytes from the wrong layer. Same size, different
    # digest. The second fetch should bypass the stale entry. No file on
    # disk or response in the artist's browser is changed.
    failures=[]
    injected=[]
    for name in names:
        folder=ROOT/'web/public/characters'/name
        info=json.loads((folder/'asset.json').read_text())
        lips=info.get('lipAtlas')
        if not lips:continue
        p=page()
        calls=[]
        def intercept(route):
            calls.append(route.request.url)
            if len(calls)==1:route.fulfill(path=folder/lips['albedo'])
            else:route.continue_()
        p.route('**/characters/'+name+'/'+lips['normal']+'*',intercept)
        start(p,name)
        record(p,name,'stale')
        if len(calls)!=2 or not all('rev='+info['resources'][lips['normal']] in u for u in calls):
            failures.append('Stale map was not retried exactly once for '+name)
        injected.append(dict(subject=name,layer=lips['normal'],requests=len(calls)))
        p.close()
    sheet=work/'switches.jpg'
    plate(sheet,[[work/f'{n}-Neutral-Beauty-{s}.png' for s in ('direct','switch1','lod2')]
                 for n in names],['DIRECT','SWITCH','LOD RETURN'],width=330,aspect=1)
    failures.extend(s for s in samples if s['mean']>.02 or s['peak']>2)
    return dict(subjects=names,baselines=baseline,comparisons=samples,injected=injected,
                maximum=max(s['peak'] for s in samples),errors=errors,failures=failures)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--names',nargs='+')
    a.add_argument('--out',type=Path,default=ROOT/'exports/checks/switching.json')
    a.add_argument('--work',type=Path,default=ROOT/'.cache/switching')
    opt=a.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=[
            '--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        result=check(browser,opt)
        browser.close()
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    opt.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(len(result['comparisons']),'comparisons, maximum RGB difference',result['maximum'])
    if result['errors'] or result['failures']:raise SystemExit('Switching checks failed. See '+str(opt.out))
