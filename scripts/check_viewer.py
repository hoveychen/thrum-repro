"""Interactive inspection in a disposable Chrome profile."""
import argparse,sys,json
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
def inspect(page,options):
    dest=Path(options.out)
    dest.mkdir(parents=True,exist_ok=True)
    err=[]
    def record(e):
        print('ERROR',str(e)[:800],flush=True)
        err.append(str(e))
    page.on('pageerror',record)
    page.on('console',lambda m:record(m.text) if m.type=='error' else None)
    page.goto(options.url)
    page.wait_for_function('window.ready===true',timeout=30000)
    def capture(name):
        page.wait_for_timeout(580)
        print(name,page.locator('#fps').text_content(),flush=True)
        page.screenshot(path=dest/(name+'.png'))
    def click(css):
        page.locator(css).click(timeout=5000)
    def choose(group,name):click('#'+group+' [data-key="'+name+'"]')
    page.wait_for_timeout(1600)
    capture('desktop')
    click('#run')
    choose('clips','Frown')
    capture('frown')
    if options.short:return
    choose('shots','Eyes')
    click('#compare')
    capture('eyes')
    click('#dismiss')
    if page.locator('#surface').is_visible():
        choose('shots','Profile')
        capture('profile')
        for key in ['original','direct','views','first','tripo','combined']:
            page.select_option('#surface',key)
            page.wait_for_function("document.getElementById('sampleStatus').textContent!=='Loading albedo…'")
            assert page.locator('#surface').input_value()==key
            capture('profile-'+key)
        click('#splitToggle')
        page.wait_for_function("document.getElementById('sampleStatus').textContent!=='Loading albedo…'")
        assert page.locator('#wipe').is_visible()
        assert page.locator('#surface').input_value()=='tripo'
        capture('split-tripo')
        page.select_option('#rightSide','first')
        page.wait_for_function("document.getElementById('sampleStatus').textContent!=='Loading albedo…'")
        assert 'right=first' in page.url and 'shot=Profile' in page.url
        capture('split-both-tripo')
        click('#turntable')
        assert page.locator('#turntable').get_attribute('aria-pressed')=='true' and 'turn=1' in page.url
        capture('orbit')
        assert page.locator('#wipe').is_visible()
        page.keyboard.press('o')
        assert page.locator('#turntable').get_attribute('aria-pressed')=='false'
        page.keyboard.press('o')
        choose('shots','Profile')
        assert page.locator('#turntable').get_attribute('aria-pressed')=='false' and 'turn=1' not in page.url
        page.select_option('#rightSide','combined')
        page.select_option('#surface','original')
        page.wait_for_function("document.getElementById('sampleStatus').textContent!=='Loading albedo…'")
        capture('split-original')
        drag=page.locator('#wipeTrack')
        box=drag.bounding_box()
        x,y=box['x']+16,box['y']+box['height']*.5
        page.mouse.move(x,y)
        page.mouse.down()
        page.mouse.move(x+140,y,steps=6)
        page.mouse.up()
        assert int(drag.get_attribute('aria-valuenow'))>55
        capture('dragged')
        click('#splitToggle')
        assert page.locator('#wipe').is_hidden()
        page.select_option('#surface','tripo')
        page.select_option('#surface','combined')
        click('#run')
        page.locator('canvas').focus()
        page.keyboard.press('t')
        assert page.locator('#surface').input_value()=='tripo'
        page.keyboard.press('t')
        assert page.locator('#surface').input_value()=='combined'
        click('#run')
        choose('shots','Rear')
        capture('rear')
        choose('shots','Eyes')
    for key in ['Albedo','Tangent','Creases','Normals','Wire','Beauty']:
        choose('views',key)
        capture(key.lower())
    click('[data-id=mara]')
    page.wait_for_function('window.ready===true',timeout=30000)
    choose('clips','Smile')
    choose('shots','Face')
    capture('mara')
    if page.locator('#level option').count()==3:
        for lod in ['1','2','0']:
            page.select_option('#level',lod)
            page.wait_for_function('window.ready===true',timeout=30000)
            assert page.locator('#level').input_value()==lod
            capture('level'+lod)
    restore=page.locator('#groom').is_checked()
    if not restore:click('#groom')
    capture('hair')
    if not restore:click('#groom')
    click('[data-tool=shapes]')
    assert page.locator('#mix input').count()==52
    page.fill('#search','jawOpen')
    assert page.locator('#mix input:visible').count()==1
    page.locator('#mix input:visible').press('End')
    capture('shape')
    click('#neutral')
    click('#reset')
    click('#rotate')
    page.wait_for_timeout(600)
    assert page.locator('#azimuth').input_value()!='0'
    click('#rotate')
    click('#creases')
    capture('rotated')
    page.set_viewport_size(dict(width=390,height=844))
    choose('shots','Face')
    capture('phone')
    click('#turntable')
    page.wait_for_timeout(780)
    page.mouse.move(160,333)
    page.mouse.down()
    page.mouse.move(211,353,steps=4)
    page.mouse.up()
    assert page.locator('#turntable').get_attribute('aria-pressed')=='false'
    click('#mobile')
    capture('phone-controls')
    if err:raise ValueError(err[0])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--out',default='.cache/ui')
    a.add_argument('--short',action='store_true')
    o=a.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport={'width':1512,'height':940})
        inspect(page,o)
        browser.close()
