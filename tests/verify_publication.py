"""Exercise local catalog refresh in a private Chrome page with a simulated publication.

No server files change. Test both a cached actor and a visible actor with the
same scalp groom. A full navigation would lose the user's orbit and pose.
"""
import argparse
import json
from pathlib import Path
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright


def exercise(browser,url):
    page=browser.new_page(viewport=dict(width=1210,height=810),service_workers='block')
    page.set_default_timeout(90000)
    saved=[]
    changes={}
    seen=[]
    errors=[]
    def intercept(route):
        if not saved:
            saved.extend(route.fetch().json())
        rows=[{**entry,**changes.get(entry['id'],{})} for entry in saved]
        route.fulfill(json=rows,headers={'Cache-Control':'no-store'})
    def observe(request):
        path=urlparse(request.url).path
        if request.is_navigation_request():seen.append('navigation')
        if path.endswith('/asset.json'):seen.append(path.split('/')[-2])
    page.route('**/characters/catalog.json',intercept)
    page.on('request',observe)
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('console',lambda msg:errors.append(msg.text) if msg.type=='error' else None)
    page.goto(url.rstrip('/')+'/?shot=Face&lod=2&hair=0')
    page.wait_for_function('window.ready')
    if len(saved)<2:raise ValueError('Need two published subjects')
    a,b=[row['id'] for row in saved[:2]]
    def select(n):
        selector=page.locator('#cast select')
        if selector.count():selector.select_option(n)
        else:page.locator(f'#cast button[data-id="{n}"]').click()
        page.wait_for_function("n=>window.ready&&new URL(location.href).searchParams.get('c')===n",arg=n)
    select(b)
    page.locator('#run').click()
    if seen!=['navigation',a,b]:raise ValueError('Initial loads '+str(seen))
    # Replace the inactive subject. The playing surface must stay intact.
    def publish(actor):
        changes[actor]={'revision':'f'*64}
        with page.expect_response('**/characters/catalog.json'):
            page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
        page.wait_for_timeout(350)
    publish(a)
    if seen!=['navigation',a,b]:raise ValueError('Unrelated load '+str(seen))
    select(a)
    if seen!=['navigation',a,b,a]:raise ValueError('Stale cache '+str(seen))
    page.mouse.move(380,310)
    page.mouse.down()
    page.mouse.move(560,365,steps=13)
    page.mouse.up()
    page.wait_for_timeout(1200)
    # The second publication only changes the selected face revision.
    changes[a]={'revision':'a'*64}
    with page.expect_request('**/characters/'+a+'/asset.json'):
        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
    page.wait_for_function('window.ready')
    if seen!=['navigation',a,b,a,a]:raise ValueError('Wrong refresh sequence '+str(seen))
    if page.locator('#run').get_attribute('aria-label')=='Pause':raise ValueError('Playback resumed')
    if errors:raise ValueError(errors)
    result=dict(requests=seen,cachedReload=True,currentReload=True,
                documentReload=False,paused=True,errors=errors)
    page.close()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:5189/')
    parser.add_argument('--out',type=Path)
    opt=parser.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,
                 args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        result=exercise(browser,opt.url)
        browser.close()
    print(result)
    if opt.out:
        opt.out.parent.mkdir(parents=True,exist_ok=True)
        opt.out.write_text(json.dumps(result,indent=2)+'\n')
