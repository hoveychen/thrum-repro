"""Measure how skin detail survives the browser's texture filtering at three projected sizes.

Render every size independently. Use the same lossless high-resolution registered
reference, area downsampled at smaller sizes to avoid high-frequency aliasing.
For a new character, confirm that the eye-centred patches still fall on skin.
"""
import argparse,json,hashlib
from pathlib import Path
import cv2
from playwright.sync_api import sync_playwright
from matched import ROOT,subject,conform,crop
from capture_set import bundled_roster,roster
from skin_stats import evaluate
from served_mesh import observe


def measure(browser,name,opt):
    width=opt.width
    fit=conform(name)
    refs={pose:crop(fit,pose,'face',width,width*5//4,'front')[0] for pose in opt.poses}
    glb=(ROOT/'web/public/characters'/name/'lod0.glb')
    with glb.open('rb') as f:mesh=hashlib.file_digest(f,'sha256').hexdigest()
    results={}
    for w in [width//4,width//2,width]:
        h=w*5//4
        stage=opt.work/str(w)
        errors=[]
        page=browser.new_page(viewport=dict(width=w,height=h))
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('console',lambda msg:errors.append(msg.text[:1000]) if msg.type=='error' else None)
        page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
        digest=observe(page,name,0)
        conf=argparse.Namespace(out=stage,url=opt.url,width=w,height=h,poses=opt.poses,views=['face'],
             mode=['Beauty','Albedo'],reference='front',angle=0.,key=0.,detail=1.,lighting='Capture',
             match_background=True,plate=340)
        subject(page,name,conf)
        if errors:raise ValueError(errors)
        if page.evaluate('studio.active.id')!=name or digest()!=mesh:raise ValueError('Unexpected GLB for '+name)
        page.close()
        results[w]={}
        for pose in refs:
            ref=cv2.resize(refs[pose],(w,h),interpolation=cv2.INTER_AREA)
            ref=cv2.cvtColor(ref,cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(stage/f'{name}-face-{pose}-area.png'),ref):raise IOError(stage)
            d=evaluate(stage,name,pose,reference_bgr=ref,fit=fit)
            if 'Albedo' not in d:raise ValueError('Missing albedo')
            results[w][pose]=d
            print(name,w,pose,d['Beauty']['median'],flush=True)
    return dict(glb=mesh,frames=results)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--names',nargs='+',default=bundled_roster(ROOT))
    a.add_argument('--poses',nargs='+',default=['neutral','full'])
    a.add_argument('--width',type=int,default=1664,help='Width of the largest capture, divisible by 16')
    a.add_argument('--out',type=Path,default=ROOT/'exports/checks/portrait-scale.json')
    a.add_argument('--work',type=Path,default=ROOT/'.cache/portrait-scale')
    opt=a.parse_args()
    if opt.width<1024 or opt.width%16:a.error('Width must be at least 1024 and divisible by 16')
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        data={name:measure(browser,name,opt) for name in roster(opt.names)}
        browser.close()
    report=dict(method='Area-resampled registered front. Full-detail WebGL, Capture lighting. Median of 16 eye-centred regions.',
                fields='CIE76 distance and fine and medium spatial band amplitude ratios relative to reference. Perioral values average CIE76 after 1.52 mm smoothing.',
                referenceWidth=opt.width,subjects=data)
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    opt.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
