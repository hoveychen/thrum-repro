"""Exercise the published, subject-specific build guide without external requests."""
from pathlib import Path
from urllib.parse import urlparse,parse_qs,quote,unquote
import argparse,json
from playwright.sync_api import sync_playwright


def run(page,base,dst,names=(),sample=False,characters=None):
    dst.mkdir(parents=True,exist_ok=True)
    if characters:
        characters=characters.resolve()
        catalog=json.loads((characters/'catalog.json').read_text())
        from local_assets import address
        assets=address(characters)
    else:
        catalog=page.request.get(base+'characters/catalog.json').json()
    records={c['id']:c for c in catalog}
    errors=[]
    origin=urlparse(base)
    def failed(msg):
        errors.append(str(msg))
        print('Viewer error',str(msg)[:410],flush=True)
    def restrict(route):
        u=urlparse(route.request.url)
        if u.scheme in ('data','blob'):return route.continue_()
        if u.netloc!=origin.netloc or u.scheme!=origin.scheme or route.request.method!='GET':
            failed('Unexpected request to '+u.netloc)
            return route.abort()
        if characters and u.path.startswith('/characters/'):
            file=(characters/unquote(u.path[len('/characters/'):])).resolve()
            if not file.is_relative_to(characters) or not file.is_file():
                failed('Missing staged viewer asset '+u.path)
                return route.abort()
            return route.continue_(url=assets+quote(file.relative_to(characters).as_posix()))
        route.continue_()
    page.route('**/*',restrict)
    page.on('pageerror',failed)
    page.on('console',lambda m:failed(m.text) if m.type=='error' else None)
    page.set_default_timeout(12000)
    root=page.locator('#process')
    images=root.locator('.pc-source img')
    current=root.locator('.pg-order button[aria-current=step]')
    def ready():
        root.wait_for(state='visible')
        root.locator('.pc-pending').wait_for(state='hidden',timeout=65000)
        page.wait_for_function('document.querySelector(".pc-scene").getAttribute("aria-busy")!=="true"',timeout=60000)
        images.evaluate('img=>img.decode()')
        page.evaluate('()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))')
        assert not errors,errors[:2]
    def capture(file):
        page.mouse.move(2,2)
        page.screenshot(path=dst/(file+'.jpg'),quality=94)
        print(file,flush=True)
    def stage(key):
        root.locator('.pg-order button[data-stage="'+key+'"]').click()
        ready()
        assert current.get_attribute('data-stage')==key
        assert parse_qs(urlparse(page.url).query)['stage']==[key]
    checks=[]
    for name in names or records:
        plan=records[name]['pipeline']['steps']
        keys=[item['id'] for item in plan]
        prefix=name+'-'
        page.set_viewport_size(dict(width=1440,height=934))
        page.goto(base+'?c='+name)
        page.wait_for_function('window.ready===true',timeout=65000)
        page.locator('#makingOf').click()
        ready()
        assert root.locator('.pg-order').is_visible(), 'Making of must open with the build guide at desktop width'
        assert parse_qs(urlparse(page.url).query).get('process')==['pipeline']
        assert root.locator('.pg-order button').evaluate_all('rows=>rows.map(b=>b.dataset.stage)')==keys
        for item in plan:
            key=item['id']
            if sample and key not in ('init','hair-roots','hair','publish'):continue
            stage(key)
            text=root.locator('.pg-notes').inner_text()
            assert ('thrum-' in text and 'undefined' not in text and 'null' not in text)
            if item.get('images'):assert 'Nano Banana' in text
            if item.get('studio'):assert 'Tripo Studio' in text
            if key=='publish' and records[name].get('hair'):
                toggle=root.locator('.pc-finish input')
                assert toggle.is_checked()
                toggle.uncheck()
                ready()
                assert parse_qs(urlparse(page.url).query)['pcHair']==['0']
                toggle.check()
                ready()
                assert 'pcHair' not in parse_qs(urlparse(page.url).query)
            assert root.evaluate('el=>el.scrollWidth<=el.clientWidth+1')
            capture(prefix+key)
        root.locator('.pg-more').click()
        box=root.locator('.pg-details')
        box.wait_for(state='visible')
        assert box.locator('.pg-plan code').inner_text().endswith('--plan')
        assert '.agents/skills/' in box.locator('.pg-brief code').inner_text()
        capture(prefix+'details')
        page.keyboard.press('Escape')
        box.wait_for(state='hidden')
        root.locator('.pg-studies').click()
        ready()
        assert root.locator('.pc-strip').is_visible()
        root.locator('.pg-choose').click()
        ready()
        assert current.get_attribute('data-stage')=='publish'
        sizes=[]
        if not checks:
            for width,height in [(1280,760),(950,770),(390,844),(320,667)]:
                page.set_viewport_size(dict(width=width,height=height))
                ready()
                target='hair' if 'hair' in keys else 'init'
                select=root.locator('.pg-heading-row select')
                if width<1010:
                    assert select.is_visible()
                    select.select_option(target)
                    ready()
                    assert current.get_attribute('data-stage')==target
                else:stage(target)
                root.evaluate('el=>el.scrollTop=0')
                bounds=root.evaluate("""el=>({
                    width:el.clientWidth,scrollWidth:el.scrollWidth,
                    controls:[...el.querySelectorAll('.pg-taps button,.pg-heading-row select,.pc-close,.pc-scene canvas')].
                      map(a=>a.getBoundingClientRect()).filter(r=>r.width>0).
                      map(r=>[r.left,r.right,r.top,r.bottom])
                })""")
                capture(prefix+target+'-'+str(width))
                assert bounds['scrollWidth']<=bounds['width']+1,(width,bounds)
                assert all(x>=-1 and r<=width+1 and y>=-1 and b<=height+1
                           for x,r,y,b in bounds['controls']),(width,bounds)
                root.locator('.pg-more').click()
                box.wait_for(state='visible')
                assert box.evaluate('el=>el.scrollWidth<=el.clientWidth+1')
                page.keyboard.press('Escape')
                box.wait_for(state='hidden')
                sizes.append(width)
            page.set_viewport_size(dict(width=1440,height=934))
            ready()
        root.locator('.pc-close').click()
        root.wait_for(state='hidden')
        assert not {'stage','process','pcHair','plate'}&parse_qs(urlparse(page.url).query).keys()
        checks.append(dict(subject=name,stages=keys,widths=sizes,images=sum(x.get('images',0) for x in plan),
                           studio=sum(x.get('studio',0) for x in plan)))
    (dst/'guide.json').write_text(json.dumps(checks,indent=2)+'\n')
    assert not errors,errors[:2]
    print('Build guide passed',flush=True)
    return checks


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='*')
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--sample',action='store_true')
    a.add_argument('--characters',type=Path,help='Serve a staged characters directory in this test page only')
    a.add_argument('--out',type=Path,default=Path('.cache/check-pipeline'))
    opt=a.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        try:run(browser.new_page(service_workers='block'),opt.url,opt.out,opt.names,opt.sample,opt.characters)
        finally:browser.close()
