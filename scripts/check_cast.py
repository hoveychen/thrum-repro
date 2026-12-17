"""Verify every roster entry through the real, responsive controls."""
from pathlib import Path
import argparse,io,json
from PIL import Image,ImageChops,ImageStat
from playwright.sync_api import sync_playwright


def run(page,base,dest,require_fit,quick,assets=None):
    dest.mkdir(parents=True,exist_ok=True)
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('console',lambda e:errors.append(e.text[:400]) if e.type=='error' else None)
    page.on('response',lambda r:errors.append([r.status,r.url[:120]]) if r.status>=400 else None)
    page.set_default_timeout(30000)
    if assets:
        from local_assets import mount
        mount(page,assets)
        cast=json.loads((assets/'catalog.json').read_text())
    else:cast=page.request.get(base+'characters/catalog.json').json()
    page.goto(base+'?shot=Portrait')
    assert cast
    def ready():
        page.wait_for_function('window.ready===true',timeout=45000)
        page.evaluate('()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))')
        assert not errors,errors[:2]
    def shot(name):
        page.mouse.move(2,2)
        page.wait_for_timeout(425)
        page.screenshot(path=dest/(name+'.jpg'),quality=95)
        print(name,flush=True)
    def option(group,key):
        page.locator('#'+group+' [data-key="'+key+'"]').click()
    def bounds():
        return page.evaluate("""() => {
          let visible=[...document.querySelectorAll('header .brand,#cast,.utilities')].filter(e=>e.offsetWidth)
          return visible.map(el=>{let b=el.getBoundingClientRect();return [Math.floor(b.left),Math.ceil(b.right),el.scrollWidth-el.clientWidth]})
        }""")
    ready()
    page.locator('#run').click()
    sizes=[(1512,940),(1211,850),(1130,860),(981,768),(851,788),(831,918),
           (590,850),(480,864),(419,839),(390,844),(360,766),(320,679)]
    layout={}
    restored={}
    for w,h in sizes:
        page.set_viewport_size(dict(width=w,height=h))
        ready()
        boxes=bounds()
        layout[w]=boxes
        print(w,boxes)
        if boxes[-1][1]>w+1 or boxes[0][0]<-1 or any(b[1]>c[0]+1 for b,c in zip(boxes,boxes[1:])):
            shot('overlap-'+str(w))
            errors.append((w,boxes))
    page.set_viewport_size(dict(width=1512,height=940))
    ready()
    order=cast[1:]+[cast[0]] if len(cast)>1 else cast
    for item in order:
        key=item['id']
        if page.locator('#cast select').count():
            page.select_option('#cast select',key)
        else:
            page.locator('#cast button[data-id="'+key+'"]').click()
        ready()
        assert ('c='+key) in page.url and page.locator('#subject').text_content()==item['name']
        if page.locator('#cast button').count():
            selected=page.locator('#cast button[aria-pressed=true]')
            assert selected.get_attribute('data-id')==key
            selected.locator('img').evaluate('img=>img.decode()')
        assert bool(item.get('fitting'))==page.locator('#fitButton').is_visible()
        if require_fit:assert item.get('fitting'),key
        option('shots','Portrait')
        option('clips','Idle')
        page.wait_for_function("Number(document.querySelector('#fps').value)>0",timeout=12000)
        # Let the first camera flight and shader compilation finish before
        # recording the steady-state portrait. Benchmark separately.
        page.wait_for_timeout(935)
        shot(key+'-portrait')
        if quick:continue
        option('clips','Smile')
        option('shots','Face')
        shot(key+'-smile')
        option('shots','Eyes')
        option('clips','Blink')
        shot(key+'-eyes')
        option('shots','Mouth')
        option('clips','Speech')
        shot(key+'-mouth')
        option('shots','Portrait')
        page.locator('#compare').click()
        page.select_option('#sheet','front')
        photo=page.locator('#reference img')
        assert '/'+key+'/' in photo.get_attribute('src')
        photo.evaluate('img=>img.decode()')
        page.locator('#dismiss').click()
        if item.get('fitting'):
            page.locator('#fitButton').click()
            root=page.locator('#fitting')
            root.wait_for(state='visible')
            root.locator('.ft-pending').wait_for(state='hidden')
            assert root.locator('.ft-id select').input_value()==key
            assert not root.get_attribute('data-error')
            shot(key+'-fit')
            page.keyboard.press('Escape')
            root.wait_for(state='hidden')
            ready()
        option('clips','Idle')
        page.locator('#makingOf').click()
        deck=page.locator('#process')
        deck.wait_for(state='visible')
        deck.locator('.pc-pending').wait_for(state='hidden')
        if deck.locator('.pg-studies').is_visible():
            deck.locator('.pg-studies').click()
            page.wait_for_function('document.querySelector(".pc-scene").getAttribute("aria-busy")!=="true"')
        for label in ('Depth','Wrinkles'):
            deck.locator('.pc-strip').get_by_role('button',name=label,exact=True).click()
            page.wait_for_function('document.querySelector(".pc-scene").getAttribute("aria-busy")!=="true"')
            photo=deck.locator('.pc-source img')
            photo.evaluate('img=>img.decode()')
            assert '/'+key+'/' in photo.get_attribute('src')
        page.set_viewport_size(dict(width=390,height=844))
        shot(key+'-phone-plates')
        selected=deck.locator('.pc-cast [aria-pressed=true]')
        assert selected.text_content()==item['name']
        assert selected.evaluate('b=>b.offsetLeft+b.offsetWidth<=b.parentElement.scrollLeft+b.parentElement.clientWidth+1')
        page.keyboard.press('Escape')
        deck.wait_for(state='hidden')
        ready()
        shot(key+'-phone')
        # A dialog can interrupt an active camera flight and be closed
        # on a different viewport. A direct click on the selected preset
        # must yield the same framing as restoring the paused portrait.
        def centre():
            return Image.open(io.BytesIO(page.screenshot())).convert('RGB').crop((12,117,378,719))
        before=centre()
        option('shots','Portrait')
        page.mouse.move(2,2)
        page.wait_for_timeout(600)
        after=centre()
        delta=ImageStat.Stat(ImageChops.difference(before,after)).mean
        restored[key]=round(max(delta),3)
        assert restored[key]<1.5,(key,'Portrait moved after dialog',restored[key])
        page.set_viewport_size(dict(width=1512,height=940))
        ready()
        for level in ('2','1','0'):
            if not page.locator('#level option[value="'+level+'"]').count():continue
            page.select_option('#level',level)
            ready()
            assert page.locator('#level').input_value()==level
        assert not errors,errors[:2]
    (dest/'cast.json').write_text(json.dumps(dict(cast=cast,layout=layout,restored=restored,errors=errors),indent=2)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--out',type=Path,default=Path('.cache/cast'))
    a.add_argument('--require-fit',action='store_true')
    a.add_argument('--assets',type=Path,help='Serve only these locally built character files')
    a.add_argument('--quick',action='store_true')
    opt=a.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        run(browser.new_page(viewport=dict(width=1512,height=940)),opt.url,opt.out,opt.require_fit,opt.quick,opt.assets)
        browser.close()
