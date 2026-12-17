"""Exercise the local beard preview without contacting a server."""
from pathlib import Path
import argparse
import json
from playwright.sync_api import sync_playwright


def verify(home):
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport=dict(width=1150,height=900))
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.route('https://**',lambda route:route.abort())
        page.route('http://**',lambda route:route.abort())
        page.goto((home/'index.html').resolve().as_uri()+'#verify')
        page.wait_for_function('!document.querySelector("#status").textContent.startsWith("Loading")',timeout=20000)
        status=page.locator('#status').inner_text()
        if errors or 'strands attached' not in status:raise RuntimeError([errors,status])
        audit=page.evaluate('window.attachmentTest')
        print(audit)
        assert audit['poses']>=53 and audit['checked']==audit['poses']*audit['roots']
        assert audit['maxMm']<.001
        info=json.loads((home/'preview.json').read_text())
        (home/'attachments.json').write_text(json.dumps(dict(**audit,resources=info['resources']),indent=2)+'\n')
        def record(key):
            return page.locator('canvas').screenshot(path=home/(key+'.png'))
        first=record('front')
        page.locator('#fibres').click()
        assert record('base')!=first
        page.locator('#fibres').click()
        page.locator('#turn').fill('52')
        side=record('oblique')
        assert side!=first
        page.locator('#smile').fill('42')
        page.locator('#jaw').fill('25')
        assert record('motion')!=side
        page.locator('#clay').click()
        record('clay')
        page.locator('#reset').click()
        assert record('front')==first
        page.set_viewport_size(dict(width=350,height=740))
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        assert not errors,errors
        print(status)
        browser.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('home',type=Path)
    verify(parser.parse_args().home)
