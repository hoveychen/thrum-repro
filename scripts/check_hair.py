"""Exercise the actual controls and shaders in a disposable, headless Chrome profile."""
import argparse
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from capture_set import roster


def exercise(page, url, dest, names):
    errors = []
    profiles = {c['id']:c.get('hair',{}) for c in page.request.get(url+'characters/catalog.json').json()}
    def error(message):
        errors.append(str(message))
        print('ERROR', str(message)[:1200], flush=True)
    page.on('pageerror', error)
    page.on('console', lambda message: error(message.text) if message.type == 'error' else None)
    def ready():
        page.wait_for_function('window.ready === true', timeout=90000)
        page.wait_for_timeout(650)
        assert not errors, errors[:1]
    def capture(file):
        page.wait_for_timeout(650)
        page.screenshot(path=dest/(file+'.png'))
        print(file, page.locator('#fps').text_content(), flush=True)
    def slider(name, value):
        page.locator('#'+name).evaluate('(el,value)=>{el.value=value;el.dispatchEvent(new Event("input"))}', value)
    for name in names:
        page.goto(url+'?c='+name)
        ready()
        assert page.locator('#groom').is_checked() and 'shot=Portrait' in page.url
        assert 'hair=1' in page.url
        assert page.locator('#hairTools').is_visible()
        # At a normal desktop height both sliders should be reachable alongside playback.
        assert page.evaluate("""() => document.querySelector('#hairCut').getBoundingClientRect().bottom
                                 <=document.querySelector('#panel').getBoundingClientRect().bottom""")
        page.locator('#run').click()
        capture(name)
        cost = page.locator('#hairCost').text_content()
        page.uncheck('#hairFibres')
        assert 'fibres=0' in page.url and page.locator('#hairCost').text_content()!=cost
        capture(name+'-cards')
        page.check('#hairFibres')
        page.uncheck('#hairFollow')
        assert 'inertia=0' in page.url and page.locator('#hairCost').text_content()==cost
        page.check('#hairFollow')
        assert 'fibres=0' not in page.url and 'inertia=0' not in page.url
        page.click('#ears [data-key=LeftEar]')
        assert 'shot=LeftEar' in page.url
        capture(name+'-left')
        page.check('#hairRoots')
        def count():
            return int(page.locator('#hairCost').text_content().split()[0].replace(',',''))
        assert 'roots=1' in page.url and count()>0
        capture(name+'-roots')
        if page.locator('#rootOptions').is_visible():
            original_count=count()
            page.select_option('#hairRootKind','guides')
            assert 'rootKind=guides' in page.url and 0<count()<original_count
            capture(name+'-guides')
            page.select_option('#hairRootKind','cards')
            assert 'rootKind=cards' in page.url and 0<count()<original_count
            page.select_option('#hairRootKind','strands')
            assert 'rootKind=' not in page.url and count()==original_count
        page.click('#ears [data-key=RightEar]')
        assert 'shot=RightEar' in page.url
        capture(name+'-other-roots')
        page.uncheck('#hairRoots')
        assert 'roots=' not in page.url and page.locator('#hairCost').text_content()==cost
        page.click('#ears [data-key=Crown]')
        assert 'shot=Crown' in page.url and page.locator('#sheet').input_value()=='back'
        capture(name+'-crown')
        page.click('#hairClose [data-key=Temple]')
        assert 'shot=Temple' in page.url and page.locator('#sheet').input_value()=='front'
        capture(name+'-temple')
        page.click('#hairClose [data-key=Nape]')
        assert 'shot=Nape' in page.url and page.locator('#sheet').input_value()=='back'
        capture(name+'-nape')
        focus=page.locator('#hairClose [data-key=Gather]')
        assert focus.is_visible()==bool(profiles[name].get('gather'))
        if focus.is_visible():
            focus.click()
            assert 'shot=Gather' in page.url and page.locator('#sheet').input_value()=='back'
            capture(name+'-tie')
            page.click('#hairClose [data-key=Nape]')
        traced=profiles[name].get('strands',{}).get('observed')
        if traced:assert page.locator('#hairTraces').is_visible()
        if page.locator('#hairTraces').is_visible():
            page.check('#hairTraces')
            assert 'traces=1' in page.url and count()>0
            if traced:assert count()==traced
            capture(name+'-traces')
            page.uncheck('#hairTraces')
            assert 'traces=' not in page.url and page.locator('#hairCost').text_content()==cost
        page.click('#shots [data-key=Portrait]')
        style = page.locator('#hairStyle')
        original = style.input_value()
        for value in style.locator('option').evaluate_all('opts=>opts.slice(1).map(o=>o.value)'):
            style.select_option(value)
            page.wait_for_function("key=>new URL(location.href).searchParams.get('style')===key",arg=value)
            assert page.locator('#groom').is_checked()
            capture(name+'-'+value)
        if style.input_value()!=original:
            style.select_option(original)
            page.wait_for_function("!new URL(location.href).searchParams.has('style')")
            assert page.locator('#hairCost').text_content()==cost
        page.keyboard.press('h')
        page.locator('#shots button[data-key=Profile]').evaluate('b=>b.click()')
        capture(name+'-profile')
        page.locator('#shots button[data-key=Rear]').evaluate('b=>b.click()')
        capture(name+'-back')
        page.keyboard.press('h')
        page.locator('#shots button[data-key=Portrait]').click()
        slider('hairWind', -1)
        slider('hairCut', .62)
        assert 'wind=-1' in page.url and 'cut=0.62' in page.url
        capture(name+'-cut')
        slider('hairCut', 1)
        for lod in ['1', '2']:
            page.select_option('#level', lod)
            ready()
            assert 'lod='+lod in page.url and page.locator('#groom').is_checked()
            assert page.locator('#hairFibres').is_disabled() and not page.locator('#hairFibres').is_checked()
            capture(name+'-lod'+lod)
        page.uncheck('#groom')
        page.wait_for_function("new URL(location.href).searchParams.get('hair')==='0'")
        assert not page.locator('#hairTools').is_visible()
        page.reload()
        ready()
        assert not page.locator('#groom').is_checked()
        capture(name+'-off')
        page.goto(url+'?c='+name+'&shot=Hairline&lod=2')
        ready()
        assert 'hair=1' in page.url and page.locator('#groom').is_checked()
        capture(name+'-hairline-low')
        page.click('#hairDetail')
        ready()
        assert page.locator('#level').input_value()=='0' and page.locator('#hairFibres').is_checked()
        assert 'shot=Hairline' in page.url and 'lod=' not in page.url
        capture(name+'-hairline')
        page.set_viewport_size({'width':390,'height':844})
        page.goto(url+'?c='+name+'&shot=Portrait&lod=2')
        ready()
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        capture(name+'-mobile')
        page.click('#mobile')
        assert page.locator('#hairTools').is_visible()
        page.uncheck('#groom')
        page.wait_for_function("new URL(location.href).searchParams.get('hair')==='0'")
        page.check('#groom')
        page.wait_for_function("new URL(location.href).searchParams.get('hair')==='1'")
        page.wait_for_function("""() => document.querySelector('#hairCut').getBoundingClientRect().bottom
                                 <=document.querySelector('#panel').getBoundingClientRect().bottom""")
        capture(name+'-mobile-tools')
        studies=profiles[name].get('studies',{})
        if 'hair-left' in studies:
            page.goto(url+'?c='+name+'&lod=2&process=hair&plate=hair-left')
            deck=page.locator('#process')
            def study():
                deck.wait_for(state='visible',timeout=45000)
                page.wait_for_function("""() => document.querySelector('.pc-scene')?.dataset.surface==='hair'""",
                                        timeout=45000)
                deck.locator('.pc-source img').evaluate('img=>img.decode()')
                assert deck.evaluate('n=>n.scrollWidth<=n.clientWidth+1')
            study()
            display=deck.get_by_label('3D display')
            assert display.input_value()=='Roots'
            assert display.locator('option[value=Cards]').count()==0
            capture(name+'-study-mobile')
            display.select_option('Groom')
            deck.get_by_label('Source image').select_option('hair-right')
            study()
            assert 'hair-right' in page.url
            page.keyboard.press('Escape')
            deck.wait_for(state='hidden')
        page.set_viewport_size({'width':1360,'height':920})
        if 'hair-left' in studies:
            page.goto(url+'?c='+name+'&process=hair&plate=hair-left&pcMode=Groom&pcValue=70')
            study()
            assert deck.get_by_label('Wind strength').input_value()=='70'
            capture(name+'-study')
            deck.locator('.pc-modes').get_by_text('Roots',exact=True).click()
            capture(name+'-study-roots')
            if 'hair-volume' in studies:
                deck.locator('.pc-plates').get_by_text('Tripo',exact=True).click()
                study()
                capture(name+'-study-tripo')
            assert not errors, errors[:1]
    assert not errors, errors[:1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='+')
    parser.add_argument('--url', default='http://127.0.0.1:5189/')
    parser.add_argument('--out', type=Path, default=Path('.cache/hair-viewer'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True,
                args=['--enable-webgl', '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader'])
        page = browser.new_page(viewport={'width':1360, 'height':920})
        exercise(page, args.url, args.out, roster(args.names))
        browser.close()
