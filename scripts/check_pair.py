"""Verify fitted identities under a single expression and light in real WebGL."""
import argparse,io
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright


def run(page,base,dst,first,second,third):
    dst.mkdir(parents=True,exist_ok=True)
    diagnostics=[]
    page.on('pageerror',lambda e:diagnostics.append(str(e)))
    page.on('console',lambda e:diagnostics.append(e.text[:140]) if e.type=='error' else None)
    root=page.locator('#fitting')
    item=lambda key:root.locator('.ft-'+key)
    def ready():
        page.wait_for_function("""window.ready && document.querySelector('#fitting[open] .ft-pending')?.hidden""",timeout=55000)
        page.evaluate('()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r())))')
        assert not diagnostics,diagnostics
    def capture(name):
        ready()
        assert root.locator('.ft-dual').is_visible()
        assert root.evaluate('el=>el.scrollWidth<=el.clientWidth+1'),name
        page.mouse.move(1,1)
        raw=page.screenshot()
        frame=Image.open(io.BytesIO(raw)).convert('RGB')
        frame.save(dst/(name+'.jpg'),quality=96,subsampling=0)
        def panel(key):
            rect=item(key).bounding_box()
            x,y,w,h=[rect[k] for k in ('x','y','width','height')]
            assert w>100 and h>80,rect
            box=tuple(round(z) for z in [x+w*.21,y+h*.32,x+w*.79,y+h*.82])
            return np.array(frame.crop(box).resize((160,160)),float)
        a,b=panel('photo'),panel('right')
        stats=tuple(round(f,2) for f in (a.std(),b.std(),abs(a-b).mean()))
        print(name,stats,flush=True)
        assert min(stats[:2])>12 and stats[2]>2,(name,stats)
        return a,b
    def change(key,value):
        item(key).select_option(value)
        ready()
        assert item(key).input_value()==value
    page.goto(base+f'?c={first}&fit=match&compare=with-{second}&study=full&material=Clay')
    ready()
    a,b=capture('clay')
    assert item('cols b').text_content()==item('photo .ft-tag').text_content()
    assert item('cols em').text_content()==item('right .ft-tag').text_content()
    item('strength').fill('0')
    low=capture('rest')
    assert min(abs(x-y).mean() for x,y in zip((a,b),low))>1.5
    item('strength').fill('1')
    ready()
    item('light input').fill('-52')
    light=capture('light')
    assert min(abs(x-y).mean() for x,y in zip((a,b),light))>2
    item('light input').fill('0')
    change('camera','oblique')
    change('mode','Beauty')
    capture('skins')
    change('layout','with-'+third)
    change('pose','jaw')
    change('camera','profile')
    capture('profile')
    change('id select',third)
    assert item('layout').input_value()=='with-'+first
    change('camera','front')
    change('pose','full')
    page.set_viewport_size(dict(width=831,height=918))
    capture('tablet')
    page.set_viewport_size(dict(width=390,height=844))
    capture('phone')
    change('layout','pair')
    assert item('photo img').is_visible() and not root.locator('.ft-dual').count()
    item('close').click()
    root.wait_for(state='hidden')
    assert 'compare=' not in page.url
    assert not diagnostics,diagnostics
    print('Character comparison passed',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--out',type=Path,default=Path('.cache/pair-ui'))
    a.add_argument('--names',nargs=3)
    opt=a.parse_args()
    from plate import selection
    opt.names=selection(opt.names) if opt.names else selection()[::-1][:3]
    if len(opt.names)!=3:a.error('This comparison tests switching among three fitted subjects')
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist'])
        try:
            run(browser.new_page(viewport=dict(width=1580,height=966)),opt.url,opt.out,*opt.names)
        finally:browser.close()
