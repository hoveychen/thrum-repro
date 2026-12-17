"""Relight two offline bakes through the exact same live WebGL head.

After relief_study.py, start the viewer, then run this script on the same IDs.
The loopback preview replaces only the normal texture. No public asset changes.
"""
import argparse
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from plate import ROOT, selection, plate
from matched import subject, test_maps
from skin_relief import MODES

SWEEP = (-65, -35, 0, 35, 65)


def render(browser, name, opt):
    data = json.loads((opt.maps/(name+'.json')).read_text())
    root = opt.out/name
    root.mkdir(exist_ok=True, parents=True)
    page = browser.new_page(viewport=dict(width=1200,height=1500))
    page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
    options = SimpleNamespace(url=opt.url,out=root,poses=['neutral'],mode=['Beauty'],views=[])
    subject(page,name,options)
    span = json.loads((ROOT/'sources'/name/'recipe.json').read_text()).get('pupilSpanMm',62.5)
    def frame(mode, angle):
        # Eye centre is 12 model mm above the frame centre. Same coverage for
        # every actor, independent of the original concept crop and IPD.
        value = page.evaluate('v=>calibrationShot(v)',
                              [{},[0,-12,0],span,241.25,mode,'Studio',angle,1,0,'#262a2e',True])
        return base64.b64decode(value)
    albedo = None
    cols = []
    for mode in MODES:
        folder = opt.maps/mode/name/'maps'
        if {p.name for p in folder.iterdir()} != {'normal.jpg'}:
            raise ValueError(f'Preview expected only normal.jpg in {folder}')
        import hashlib
        if hashlib.sha256((folder/'normal.jpg').read_bytes()).hexdigest()!=data[mode]['sha256']:
            raise ValueError('Stale study texture')
        test_maps(page,opt.maps/mode,name)
        shot = frame('Albedo',0)
        if albedo is not None and shot != albedo:
            raise RuntimeError(f'{name} albedo render changed between trials')
        albedo = shot
        (root/'albedo.png').write_bytes(shot)
        col = []
        for angle in SWEEP:
            p = root/f'{mode}-{angle}.png'
            p.write_bytes(frame('Beauty',angle))
            col.append(p)
        cols.append(col)
    page.close()
    # Read a native-scale sample on each side under moving light. Index relative
    # to the eye midpoint to avoid mixing eye glints, lips or head background.
    rows = []
    changes = []
    for angle, pair in zip(SWEEP,zip(*cols)):
        frames = [Image.open(p).convert('RGB') for p in pair]
        if frames[0].size!=(1200,1500):raise RuntimeError('Unexpected viewport')
        panels = []
        for mode, im in zip(MODES,frames):
            tile = im.crop((252,675,948,970))
            crop = root/f'{mode}-cheeks-{angle}.png'
            tile.save(crop)
            panels.append(crop)
        rows.append(panels)
        a,b=[np.asarray(frame).astype('f') for frame in frames]
        changes.append(dict(angle=angle,cheekMeanAbs=float(np.mean(abs(a-b)[765:906,810:902]))))
    if max(c['cheekMeanAbs'] for c in changes)==0:
        raise RuntimeError('No observable normal-map change')
    data['webgl']=dict(sweep=changes,albedoIdentical=True,viewport=[1200,1500])
    (root/'study.json').write_text(json.dumps(data,indent=2)+'\n')
    plate(root/'light.jpg',rows,['Hybrid     /     fields + brightness','Fields     /     no extra skin bump'],aspect=696/295,width=696)
    print(name,changes,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--url',default='http://127.0.0.1:5189/')
    p.add_argument('--maps',type=Path,default=ROOT/'.cache/relief')
    p.add_argument('--out',type=Path,default=ROOT/'.cache/relief/renders')
    opts=p.parse_args()
    if urlparse(opts.url).hostname not in ('127.0.0.1','localhost','::1'):
        p.error('Use the local Thrum viewer')
    opts.out=opts.out.resolve()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for name in selection(opts.names):
            render(browser,name,opts)
        browser.close()
