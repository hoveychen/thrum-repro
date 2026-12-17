"""Exercise the local review, all films, full-size stills and portable ZIP."""
import argparse, sys
from pathlib import Path
from urllib.parse import urlparse,unquote
from playwright.sync_api import sync_playwright
sys.path.insert(0,str(Path(__file__).resolve().parent))
from readback import ROOT,extract,write


def run(index,shots,report):
    shots.mkdir(parents=True,exist_ok=True)
    errors=[]
    films={}
    def require_local(url):
        link=urlparse(url)
        if link.scheme!='file' or not Path(unquote(link.path)).is_file():
            raise ValueError('Missing review asset '+link.path.rsplit('/',1)[-1])
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True)
        page=browser.new_page(viewport=dict(width=1480,height=950),service_workers='block')
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('requestfailed',lambda r:errors.append(r.failure)
                if r.failure!='net::ERR_ABORTED' else None)
        page.set_default_timeout(12000)
        page.goto(index.resolve().as_uri())
        ids=page.evaluate('thrumEvidence.cast.map(c=>c.id)')
        def check_bounds(width):
            bounds=page.evaluate("""()=>[document.documentElement.scrollWidth,
                ...[...document.querySelectorAll('main,video,.stage,header,footer,.selector,#photo')].
                map(e=>Math.ceil(e.getBoundingClientRect().right))]""")
            if max(bounds)>width+1:raise AssertionError((width,bounds))
        def ready():
            page.wait_for_function("""() => {
                const f=document.getElementById('film')
                return f.currentSrc===f.src && f.readyState>=2 && f.duration>0 && !f.seeking
            }""")
        def select(kind,actor):
            page.locator('.list [data-key="'+kind+'"]').click()
            if kind!='study':page.locator('#cast [data-id="'+actor+'"]').click()
            page.evaluate("document.getElementById('film').play()")
            ready()
            page.wait_for_function("document.getElementById('film').currentTime>0.04")
            page.evaluate("document.getElementById('film').pause()")
            url,poster,width,height,seconds=page.evaluate("""()=>{const v=document.querySelector('video')
                return [v.currentSrc,v.poster,v.videoWidth,v.videoHeight,v.duration]}""")
            require_local(url)
            require_local(poster)
            if page.locator('#openFilm').evaluate('e=>e.href')!=url:raise ValueError('Link differs')
            if kind=='study':expected=(1920,736*len(ids))
            else:expected=(780 if actor else 780*len(ids),992)
            if (width,height)!=expected:raise AssertionError((kind,actor,width,height))
            films[kind+'/'+(actor or 'all')]=[width,height,round(seconds,2)]
        ready()
        page.wait_for_timeout(1150)
        page.screenshot(path=shots/'cover.jpg',quality=96)
        page.screenshot(path=shots/'desktop.jpg',quality=92,full_page=True)
        for k in ('reel','clay','orbit'):
            for who in ['',*ids]:select(k,who)
            if k=='reel' and len(ids)>1:
                page.evaluate("document.getElementById('film').currentTime=4.2")
                ready()
                page.locator('#cast [data-id="'+ids[0]+'"]').click()
                ready()
                pos=page.locator('#film').evaluate('e=>e.currentTime')
                if abs(pos-4.2)>.15:raise AssertionError('Actor switch lost film time')
        select('study','')
        page.screenshot(path=shots/'study.jpg',quality=92)
        stills=page.locator('.selector button').count()
        if stills<10:raise ValueError('Stills missing')
        for b in page.locator('.selector button').all():
            b.click()
            img=page.locator('#photo img')
            img.evaluate("img=>img.decode()")
            if img.evaluate("e=>e.src")!=page.locator('#openImage').evaluate("e=>e.href"):
                raise ValueError('Photo link differs')
        for url in page.eval_on_selector_all('a[href]','els=>els.map(e=>e.href)'):require_local(url)
        for width in (1480,1140,825,640,390,320):
            page.set_viewport_size(dict(width=width,height=850))
            page.reload()
            ready()
            check_bounds(width)
            if width==390:
                assert page.locator('#cast [aria-pressed=true]').get_attribute('data-id')==ids[-1]
                page.screenshot(path=shots/'phone.jpg',quality=95,full_page=True)
            if width in (1480,390,320):
                select('clay',ids[-1])
                check_bounds(width)
                select('study','')
                check_bounds(width)
        report.update(subjects=ids,films=films,stills=stills,browser=browser.version,errors=errors)
        if errors:raise AssertionError(errors[:4])
        browser.close()
    write(shots/'check.json',report)
    print('Gallery',ids,len(films),'films and',stills,'stills checked')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,help='Test your own locally built review ZIP')
    p.add_argument('--shots',type=Path,default=ROOT/'.cache/review-gallery')
    opt=p.parse_args()
    if opt.archive:
        with extract(opt.archive) as (root,report):run(root/'index.html',opt.shots,report)
    else:run(ROOT/'proof/index.html',opt.shots,{})

