"""Evaluate strand shimmer with a subpixel camera slide over a stationary pose.

Render the same fitted head with and without its strand layer at every
sample. A second temporal difference of that paired signal measures jumps
during a constant-speed translation. Numbers are in 8-bit display levels,
not a perceptual pass threshold.
"""
import argparse,base64,json
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from playwright.sync_api import sync_playwright
from matched import subject,weights_for,ROOT
from served_mesh import observe
from capture_set import digest
from workflow import write


def jumps(sequence):
    if len(sequence)<3:raise ValueError('Need a moving camera')
    change=np.diff(np.asarray(sequence,dtype='f'),n=2,axis=0)
    return dict(rms=round(float(np.sqrt(np.mean(change*change))),5),
                p99=round(float(np.percentile(abs(change),99)),5),
                p999=round(float(np.percentile(abs(change),99.9)),5),
                peak=round(float(np.max(abs(change))),5))


def capture(browser,o):
    name=o.subject
    home=o.assets/name
    info=json.loads((home/'asset.json').read_text())
    page=browser.new_page(viewport=dict(width=o.width,height=o.height))
    errors=[]
    page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('console',lambda e:errors.append(e.text[:600]) if e.type=='error' else None)
    loaded=observe(page,name,0)
    opts=SimpleNamespace(**vars(o),views=[],poses=[o.pose],mode=['Beauty'])
    subject(page,name,opts)
    mesh=loaded()
    if mesh!=digest(home/'lod0.glb'):raise ValueError('Mismatched geometry')
    weights=weights_for([o.pose],opts.mode)[o.pose]['Beauty']
    span=info['pupilSpanMm']
    center=np.asarray(info['framing']['mouth'])*span/info['ipd']+[0.,-13.,-11.]
    def shot(mode,yaw,enabled,step=0.):
        # Move the camera tangent to the view plane. Orthographic projection
        # keeps every depth at the same image velocity.
        r=np.radians(yaw)
        offset=o.span/o.width*step*np.array([np.cos(r),0.,-np.sin(r)])
        args=[weights,(center+offset).tolist(),span,o.span*o.height/o.width,mode,
              o.lighting,0.,1.,r,'#192125',True]
        encoded=page.evaluate("""([q,groom])=>{
            studio.active.beard.combined=groom
            return calibrationShot(q)
        }""",[args,enabled])
        return base64.b64decode(encoded)
    stats=[]
    for angle in o.angles:
        change=[]
        skin=[]
        combined=[]
        for j in range(o.steps):
            pair=[]
            for strands in [False,True]:
                raw=shot('Beauty',angle,strands,j/(o.steps-1))
                if not j:
                    file=f'{angle}-'+('combined' if strands else 'skin')+'.png'
                    (o.out/file).write_bytes(raw)
                pair.append(cv2.imdecode(np.frombuffer(raw,'B'),cv2.IMREAD_GRAYSCALE).astype('f'))
            skin.append(pair[0])
            combined.append(pair[1])
            change.append(pair[1]-pair[0])
        if o.components:
            for mode,strands,tag in [('Matte',False,'skin-matte'),('Matte',True,'matte'),('Albedo',False,'albedo')]:
                (o.out/f'{angle}-{tag}.png').write_bytes(shot(mode,angle,strands))
        stats.append(dict(angle=angle,total=jumps(combined),base=jumps(skin),
                          strands=jumps(change),meanEffect=float(np.mean(abs(np.array(change))))))
    if errors:raise RuntimeError(errors)
    if mesh!=digest(home/'lod0.glb'):raise ValueError('Replaced during review')
    page.close()
    return dict(subject=name,mesh=mesh,beard=digest(home/'beard.bin'),pose=o.pose,
                width=o.width,height=o.height,spanMm=o.span,centerMm=center.tolist(),
                lighting=o.lighting,samples=o.steps,travelPixels=1.,measurements=stats)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('subject')
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--assets',type=Path,default=ROOT/'web/public/characters')
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--pose',default='neutral')
    a.add_argument('--lighting',default='Capture')
    a.add_argument('--span',type=float,default=155.)
    a.add_argument('--width',type=int,default=800)
    a.add_argument('--height',type=int,default=510)
    a.add_argument('--angles',nargs='+',type=float,default=[0.,47.])
    a.add_argument('--steps',type=int,default=9)
    a.add_argument('--components',action='store_true')
    opt=a.parse_args()
    if opt.steps<3:a.error('The sweep needs at least three samples.')
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        result=capture(browser,opt)
        browser.close()
    write(opt.out/'pixels.json',result)
    print(json.dumps(result['measurements']))
