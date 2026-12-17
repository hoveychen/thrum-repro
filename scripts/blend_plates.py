"""Frame-step public expression blends in the local development viewer."""
import argparse, base64, hashlib, json, re
from pathlib import Path
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright
from plate import plate, selection, ROOT
from served_mesh import observe


def capture(browser, url, name, directory, source, paths, steps):
    """Supply the same poses module to both the page and the public driver."""
    page = browser.new_page(viewport=dict(width=600, height=360), service_workers='block')
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.route('**/@vite/client', lambda route: route.fulfill(content_type='application/javascript', body=''))
    page.route(re.compile(r'/poses\.js(?:\?.*)?$'), lambda route: route.fulfill(
        content_type='application/javascript', body=source))
    digest = observe(page, name, 0)
    page.goto(url+'?test=1&c='+name+'&lens=110&hair=0')
    page.wait_for_function('window.ready===true', timeout=65000)
    if page.evaluate('studio.active.id') != name:
        raise ValueError('Missing actor '+name)
    model = digest()
    if model != hashlib.sha256((ROOT/'web/public/characters'/name/'lod0.glb').read_bytes()).hexdigest():
        raise ValueError('Unexpected viewer mesh for '+name)
    page.evaluate("""async () => {
      const {studyPoses, mixPose}=await import('/poses.js')
      const canvas=document.createElement('canvas'), ctx=canvas.getContext('2d',{alpha:false})
      canvas.width=studio.canvas.width
      canvas.height=studio.canvas.height
      studio.preset('Mouth',false)
      const focus=studio.controls.target.clone()
      const unit=studio.active.info.ipd/studio.active.info.pupilSpanMm
      window.blendShot=([a,b,t,yaw,material])=>{
        studio.registerView(focus,yaw*Math.PI/180,62*unit)
        studio.light('Studio',0)
        studio.debug(material)
        studio.apply(mixPose(studyPoses[a],studyPoses[b],t),null,1,0)
        studio.render()
        ctx.fillStyle='#252f33'
        ctx.fillRect(0,0,canvas.width,canvas.height)
        ctx.drawImage(studio.canvas,0,0)
        return canvas.toDataURL('image/jpeg',.98).split(',')[1]
      }
    }""")
    directory.mkdir(exist_ok=True,parents=True)
    for a,b in paths:
        for i in range(steps+1):
            views=[(0,'Beauty')]
            if i==steps//2:
                views.extend([(0,'Clay'),(47,'Beauty'),(85,'Clay')])
            for yaw,material in views:
                data=page.evaluate('p=>blendShot(p)',[a,b,i/steps,yaw,material])
                path=directory/f'{a}-{b}-{yaw}-{material}-{i:03}.jpg'
                path.write_bytes(base64.b64decode(data))
        print(name,directory.name,a,b,flush=True)
    page.close()
    if errors:
        raise RuntimeError(errors[:2])
    return model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:5189/')
    parser.add_argument('--names',nargs='+')
    parser.add_argument('--before',type=Path,help='Trusted previous web/poses.js for a paired render')
    parser.add_argument('--out',type=Path,default=ROOT/'.cache/blend-plates')
    parser.add_argument('--steps',type=int,default=20)
    parser.add_argument('--paths',nargs='+',default=['closedSmile-compress','pucker-M','closedSmile-anger',
                       'stretch-pucker','pucker-O','laugh-jaw','stretch-jaw','stretch-A'])
    args=parser.parse_args()
    base=urlparse(args.url)
    if base.scheme!='http' or base.hostname not in ('127.0.0.1','localhost','::1'):
        parser.error('Use the local Vite development server')
    if args.steps<4 or args.steps%4:
        parser.error('Choose a positive multiple of four steps')
    if any(not re.fullmatch('[a-zA-Z]+-[a-zA-Z]+',p) for p in args.paths):
        parser.error('Use pairs such as closedSmile-compress')
    paths=[k.split('-') for k in args.paths]
    sources={'before':args.before.read_bytes()} if args.before else {}
    sources['current']=(ROOT/'web/poses.js').read_bytes()
    out=args.out.resolve()
    names=selection(args.names)
    hashes={}
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=[
            '--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for name in names:
            for version,source in sources.items():
                hashes[name]=capture(browser,args.url,name,out/name/version,source,paths,args.steps)
        browser.close()
    for path in args.paths:
        for view in ('0-Beauty','0-Clay','47-Beauty','85-Clay'):
            rows=[[out/name/v/f'{path}-{view}-{args.steps//2:03}.jpg' for v in sources] for name in names]
            plate(out/f'{path}-{view}.jpg',rows,[v.upper() for v in sources],5/3,540)
        rows=[[out/name/'current'/f'{path}-0-Beauty-{i*args.steps//4:03}.jpg' for i in range(5)] for name in names]
        plate(out/f'{path}-motion.jpg',rows,[f'{i*25}%' for i in range(5)],5/3,300)
    record=dict(steps=args.steps,paths=args.paths,rows=list(names),glb=hashes,
                drivers={k:hashlib.sha256(v).hexdigest() for k,v in sources.items()})
    (out/'captures.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    main()
