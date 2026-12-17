"""Drive the reference, registration and anatomical inspection modes on the real viewer."""
import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright


def run(page,base,dst):
    dst.mkdir(parents=True,exist_ok=True)
    errors=[];requests=[]
    page.on('pageerror',lambda e: errors.append(str(e)))
    page.on('console',lambda e: print(e.type,e.text[:170]) if e.type in ('error','warning') else None)
    page.on('console',lambda e: errors.append(e.text[:140]) if e.type=='error' else None)
    page.on('request',lambda r:requests.append(r.url))
    page.set_default_timeout(12000)
    root=page.locator('#fitting')
    item=lambda key:root.locator('.ft-'+key)
    def visit(q):
        page.goto(base+'?'+q)
        page.wait_for_function('window.ready===true',timeout=45000)
    def ready():
        root.wait_for(state='visible')
        page.wait_for_function("document.querySelector('#fitting .ft-pending')?.hidden || document.querySelector('#fitting')?.dataset.error", timeout=35000)
        if root.get_attribute('data-error'):
            raise RuntimeError(item('pending').text_content())
        root.evaluate("el=>Promise.all([...el.querySelectorAll('img')].filter(i=>i.offsetWidth).map(i=>i.decode()))")
        page.evaluate('()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve())))')
        assert not errors,errors[:2]
    def pick(key,value):
        item(key).select_option(value)
        ready()
        assert item(key).input_value()==value,(key,value)
    def press(key,value):
        el=item(key).locator('[data-key="'+value+'"]')
        el.click()
        ready()
        assert el.get_attribute('aria-pressed')=='true',(key,value)
    def capture(name):
        ready()
        page.mouse.move(2,2)
        page.screenshot(path=dst/(name+'.jpg'),quality=94)
        print(name,flush=True)
        assert root.evaluate('el=>el.scrollWidth<=el.clientWidth+1'),name+' horizontal overflow'
        assert root.locator('.ft-right').evaluate('el=>el.clientHeight>50')
    def drag(target,dx,dy):
        box=target.bounding_box()
        x=box['x']+box['width']/2
        y=box['y']+box['height']/2
        page.mouse.move(x,y);page.mouse.down()
        page.mouse.move(x+dx,y+dy,steps=6)
        page.mouse.up()
        ready()

    visit('c=mara&shot=Profile&surface=first&right=tripo&split=1')
    assert not any('/fitting/' in u for u in requests)
    page.locator('#run').click()
    start=page.locator('#time').input_value()
    page.locator('#fitButton').click()
    capture('smile')
    assert item('pose').locator('option').count()>=19
    assert item('measure output').count()==5
    assert item('contact').locator('.ft-verified').count()==1
    press('framing','mouth')
    capture('lips')
    pick('pose','F')
    assert 'median 3D gap' in item('caption').text_content()
    capture('speech-f')
    pick('pose','full')
    assert 'median 3D gap' not in item('caption').text_content()
    pick('camera','oblique')
    capture('oblique')
    pick('camera','profile')
    pick('mode','Clay')
    pick('layout','wipe')
    drag(item('divider'),51,0)
    assert float(item('alpha input').input_value())>.5
    capture('profile')
    pick('layout','overlay')
    item('alpha input').fill('.31')
    assert abs(float(item('mask').evaluate('e=>getComputedStyle(e).opacity'))-.31)<.01
    pick('camera','front')
    press('framing','face')
    capture('overlay')
    pick('layout','solo')
    drag(item('stage canvas'),70,10)
    assert 'moved' in item('reset').get_attribute('class')
    item('reset').click()
    assert 'moved' not in item('reset').get_attribute('class')
    item('strength').fill('.234')
    ready()
    assert item('percent').text_content()=='23%'
    item('play').click()
    page.wait_for_function("document.querySelector('.ft-percent').textContent!=='23%'")
    item('play').click()
    pick('layout','pair')
    pick('pose','laugh')
    pick('mode','Beauty')
    capture('laugh')
    press('nav','anatomy')
    pick('pose','jaw')
    capture('anatomy')
    assert item('annotation').is_visible() and item('arc').get_attribute('d').startswith('M')
    item('joint').uncheck()
    assert not item('annotation').is_visible()
    item('joint').check()
    press('framing','mouth')
    item('anatomy input[type=range]').fill('.08')
    capture('jaw')
    item('lining').check()
    item('strength').fill('.48')
    ready()
    item('lining').uncheck()
    item('id select').select_option('ivar')
    ready()
    assert '/ivar/' in item('id img').get_attribute('src')
    pick('camera','profile')
    capture('ivar-internal')
    press('nav','surface')
    pick('scan','obliqueLeft')
    capture('registration')
    pick('field','error')
    capture('error')
    for scan in item('scan').locator('option').evaluate_all('a=>a.map(e=>e.value)'):
        pick('scan',scan)
        for layer in item('field').locator('option').evaluate_all('a=>a.map(e=>e.value)'):
            pick('field',layer)
    item('spec summary').first.click()
    for region in item('spec select').locator('option').evaluate_all('a=>a.map(e=>e.value)'):
        pick('spec select',region)
        item('entries details').first.locator('summary').click()
        assert item('inspector').evaluate('e=>e.scrollWidth<=e.clientWidth+1'),region
    item('spec summary').first.click()
    page.set_viewport_size(dict(width=831,height=918))
    pick('scan','face')
    pick('field','normal')
    capture('tablet')
    press('nav','match')
    pick('camera','front')
    pick('pose','full')
    press('framing','face')
    capture('tablet-smile')
    page.set_viewport_size(dict(width=390,height=844))
    capture('mobile')
    press('framing','mouth')
    capture('mobile-mouth')
    press('nav','anatomy')
    capture('mobile-anatomy')
    page.keyboard.press('Escape')
    root.wait_for(state='hidden')
    page.locator('#wipe').wait_for(state='visible')
    assert page.locator('#time').input_value()==start
    assert page.locator('#rightSide').input_value()=='tripo'
    assert page.locator('#shots [aria-pressed=true]').text_content()=='Profile'
    assert 'fit=' not in page.url
    page.set_viewport_size(dict(width=1280,height=720))
    page.keyboard.press('f')
    capture('laptop')
    item('close').click()
    root.wait_for(state='hidden')
    visit('c=ivar&fit=match&study=gentle&frame=mouth&angle=oblique&lod=1')
    capture('deep-link')
    assert item('pose').input_value()=='gentle'
    assert item('camera').input_value()=='oblique'
    page.keyboard.press('f')
    root.wait_for(state='hidden')
    page.wait_for_function('window.ready===true')
    assert 'lod=1' in page.url
    assert not errors,errors[:2]
    print('Character fitting passed')


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--out',type=Path,default=Path('.cache/fitting-ui'))
    args=a.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist'])
        try:
            run(browser.new_page(viewport=dict(width=1580,height=966)),args.url,args.out)
        finally:browser.close()
