"""Exercise the built-in presenter on the local viewer and record review stills."""
import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright

def run(page,base,dst):
    dst.mkdir(parents=True,exist_ok=True)
    errors=[]
    def error(value):
        errors.append(str(value))
        print('Viewer error',str(value)[:480],flush=True)
    page.on('pageerror',error)
    page.on('console',lambda e:error(e.text) if e.type=='error' else None)
    requests=[]
    page.on('request',lambda r:requests.append(r.url))
    page.set_default_timeout(12000)
    page.goto(base+'?c=ivar&shot=Profile&surface=first&right=tripo&split=1')
    page.wait_for_function('window.ready===true',timeout=45000)
    assert page.locator('#process').count()==0
    assert not any('/process/' in url for url in requests)
    page.locator('#run').click()
    rt=page.locator('#time').input_value()
    page.mouse.move(1,1)
    page.get_by_role('button',name='Making of',exact=True).click()
    deck=page.locator('#process')
    source=deck.locator('.pc-source img')
    def ready():
        deck.wait_for(state='visible')
        deck.locator('.pc-pending').wait_for(state='hidden',timeout=30000)
        source.evaluate('img=>img.decode()')
        page.wait_for_function('document.querySelector(".pc-scene").getAttribute("aria-busy")!=="true"')
        page.evaluate('()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve())))')
        assert deck.evaluate('n=>n.scrollWidth<=n.clientWidth+1')
    def click(area,label):
        deck.locator('.pc-'+area).get_by_role('button',name=label,exact=True).click()
        ready()
    def capture(name):
        ready()
        page.mouse.move(2,2)
        page.screenshot(path=dst/(name+'.jpg'),quality=94)
        print(name,flush=True)
    ready()
    def studies():
        if deck.locator('.pg-studies').is_visible():
            deck.locator('.pg-studies').click()
            ready()
    studies()
    has_hair=deck.locator('.pc-strip').get_by_role('button',name='Hair',exact=True).count()>0
    assert deck.locator('.pc-strip button').count()==12+int(has_hair)
    capture('concept')
    for key in ['Views','Depth','Normals','Masks','Mesh','Projection','Skin','Lighting','Poses','Wrinkles',*(['Hair'] if has_hair else []),'Result']:
        page.keyboard.press('ArrowRight')
        ready()
        assert deck.locator('.pc-strip [aria-pressed=true]').text_content()==key
        capture(key.lower())
        for option in deck.locator('.pc-plates button').all():
            option.click()
            ready()
        if key=='Hair':
            assert deck.locator('.pc-scene').get_attribute('data-surface')=='hair'
            assert '/ivar/hair/study/hair-cards.jpg' in source.get_attribute('src')
            if deck.locator('.pc-plates').get_by_role('button',name='Left ear').count():
                click('plates','Left ear')
                assert deck.locator('.pc-modes [aria-pressed=true]').text_content()=='Roots'
                assert not deck.locator('.pc-strength').is_visible()
                capture('ivar-ear-roots')
                click('modes','Groom')
                wind=deck.get_by_label('Wind strength')
                wind.fill('-65')
                assert 'pcMode=Groom' in page.url and 'pcValue=-65' in page.url
                capture('ivar-ear-groom')
                click('modes','Cards')
                click('plates','Right ear')
                assert 'hair-right' in source.get_attribute('src')
                click('modes','Groom')
                capture('ivar-ear-right')
        if key=='Result':
            if has_hair:
                assert deck.locator('.pc-scene').get_attribute('data-surface')=='hair'
                deck.locator('.pc-finish input').uncheck()
                ready()
                assert 'pcHair=0' in page.url
            assert deck.locator('.pc-scene').get_attribute('data-surface')=='combined'
        if key=='Projection':
            click('plates','Front')
            assert deck.locator('.pc-scene').get_attribute('data-surface')=='coverage-front'
            deck.locator('.pc-input').click()
            ready()
            assert 'camera-face' in source.get_attribute('src')
            click('plates','+ Sides')
            assert 'camera-west' in source.get_attribute('src')
            capture('projection-profile')
            deck.locator('.pc-input').click()
            click('plates','Final')
            assert deck.locator('.pc-scene').get_attribute('data-surface')=='combined'
        if key=='Lighting':
            click('plates','Ear')
            assert 'transmission' in source.get_attribute('src')
            from io import BytesIO
            from PIL import Image,ImageChops
            scene=deck.locator('.pc-scene canvas')
            live=lambda:Image.open(BytesIO(scene.screenshot())).convert('RGB')
            a=live()
            page.keyboard.press('w')
            ready()
            assert deck.locator('.pc-modes [aria-pressed=true]').text_content()=='Off'
            delta=ImageChops.difference(a,live())
            assert delta.getextrema()[0][1]>=5,'No visible transmission response'
            click('modes','On')
            slide=deck.get_by_label('Light angle')
            slide.fill('-35')
            ready()
            assert deck.locator('.pc-strength output').text_content()=='-35°'
            assert ImageChops.difference(a,live()).getextrema()[0][1]>15,'Lighting did not rotate'
            click('plates','Face')
            assert 'curvature' in source.get_attribute('src')
            capture('curvature')
            click('plates','Shade')
            assert 'occlusion' in source.get_attribute('src')
            assert deck.locator('.pc-label').text_content()=='Sheltered skin'
            capture('occlusion')
            slide.fill('-61')
            click('modes','Off')
            assert 'plate=occlusion' in page.url and 'pcValue=-61' in page.url
            click('cast','Ren')
            assert '/ren/process/occlusion' in source.get_attribute('src')
            assert slide.input_value()=='-61'
            assert deck.locator('.pc-modes [aria-pressed=true]').text_content()=='Off'
            click('modes','On')
            capture('ren-shade')
            click('cast','Ivar')
        if key=='Wrinkles':
            click('plates','Smile')
            assert 'study-full' in source.get_attribute('src')
            capture('smile')
            deck.locator('.pc-input').click()
            ready()
            assert 'relief-full' in source.get_attribute('src')
            capture('relief')
            click('plates','Squint')
            assert 'relief-compress' in source.get_attribute('src')
            deck.locator('.pc-input').click()
            ready()
            assert 'study-compress' in source.get_attribute('src')
            slider=deck.get_by_label('Pose strength')
            slider.fill('35')
            assert deck.locator('.pc-strength output').text_content()=='35%'
            page.keyboard.press('w')
            assert deck.locator('.pc-modes [aria-pressed=true]').text_content()=='Off'
            assert slider.input_value()=='35'
            slider.fill('100')
            click('modes','Zones')
            click('plates','Four zones')
            click('modes','Zones')
            capture('zones')
            deck.locator('.pc-source').click()
            deck.locator('.pc-zoom').wait_for(state='visible')
            page.keyboard.press('Escape')
            deck.locator('.pc-zoom').wait_for(state='hidden')
            ready()
    deck.locator('.pc-play').click()
    assert deck.locator('.pc-play').text_content()=='Play'
    page.keyboard.press('Escape')
    deck.wait_for(state='hidden')
    page.locator('#wipe').wait_for(state='visible')
    assert page.locator('#time').input_value()==rt
    assert page.locator('#rightSide').input_value()=='tripo'
    assert page.locator('#shots [aria-pressed=true]').text_content()=='Profile'
    page.locator('.brand img').dblclick()
    ready()
    studies()
    click('strip','Wrinkles')
    click('cast','Mara')
    assert '/mara/' in source.get_attribute('src')
    click('modes','Zones')
    capture('mara-zones')
    page.set_viewport_size(dict(width=390,height=844))
    capture('mobile')
    deck.get_by_label('Source image').select_option('relief-stretch')
    deck.get_by_label('3D display').select_option('Off')
    ready()
    assert 'study-stretch' in source.get_attribute('src')
    deck.locator('.pc-input').click()
    ready()
    assert 'relief-stretch' in source.get_attribute('src')
    capture('relief-mobile')
    assert deck.locator('.pc-modes [aria-pressed=true]').text_content()=='Off'
    click('strip','Projection')
    deck.get_by_label('Source image').select_option('coverage-angle')
    ready()
    assert deck.locator('.pc-scene').get_attribute('data-surface')=='coverage-angle'
    capture('projection-mobile')
    deck.locator('.pc-input').click()
    ready()
    assert '/mara/process/camera-obliqueLeft' in source.get_attribute('src')
    page.keyboard.press('p')
    deck.wait_for(state='hidden')
    page.get_by_role('button',name='Making of',exact=True).click()
    ready()
    page.keyboard.press('Escape')
    deck.wait_for(state='hidden')
    page.locator('.brand img').click(delay=800)
    ready()
    page.keyboard.press('Escape')
    deck.wait_for(state='hidden')
    page.goto(base+'?c=mara&process=depth')
    ready()
    assert deck.locator('.pc-strip [aria-pressed=true]').text_content()=='Depth'
    page.set_viewport_size(dict(width=1280,height=720))
    click('strip','Projection')
    click('plates','+ Back')
    capture('mara-rear')
    click('plates','Final')
    capture('mara-bake')
    click('strip','Mesh')
    capture('laptop')
    deck.locator('.pc-close').click()
    assert 'process=' not in page.url
    assert not errors,errors[:2]
    page.goto(base+'?c=ren&process=lighting&plate=occlusion&pcMode=Off&pcValue=-56')
    ready()
    assert '/ren/process/occlusion' in source.get_attribute('src')
    assert deck.locator('.pc-modes [aria-pressed=true]').text_content()=='Off'
    assert deck.get_by_label('Light angle').input_value()=='-56'
    deck.locator('.pc-close').click()
    assert 'pcMode' not in page.url and 'plate=' not in page.url and 'pcValue=' not in page.url
    if has_hair:
        page.goto(base+'?c=ivar&hair=1&style=crop&cut=.71&process=hair&plate=hair-cards&pcMode=Cards&pcValue=-38')
        ready()
        assert deck.locator('.pc-scene').get_attribute('data-surface')=='hair'
        assert deck.get_by_label('Wind strength').input_value()=='-38'
        assert deck.locator('.pc-modes [aria-pressed=true]').text_content()=='Cards'
        deck.locator('.pc-close').click()
        page.wait_for_function('document.querySelector("#sampleStatus").hidden')
        if page.locator('#hairStyle option[value=crop]').count():
            assert page.locator('#hairStyle').input_value()=='crop'
        assert page.locator('#hairCut').input_value()=='0.71'
        assert 'process=' not in page.url and 'pcMode=' not in page.url
    assert not errors,errors[:2]
    print('Process walkthrough passed')

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--out',type=Path,default=Path('.cache/process-ui'))
    args=a.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist'])
        try:
            run(browser.new_page(viewport=dict(width=1480,height=950)),args.url,args.out)
        finally:browser.close()
