"""Open an extracted static viewer with no development server or remote requests."""
import argparse, functools, json, sys, threading
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from playwright.sync_api import sync_playwright
sys.path.insert(0,str(Path(__file__).resolve().parent))
from readback import ROOT,extract,write
sys.path.insert(0,str(ROOT/'scripts'))
from check_cast import run

class Local(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=ROOT/'exports/thrum-viewer.zip')
    parser.add_argument('--out',type=Path,default=ROOT/'exports/checks/viewer-archive.json')
    parser.add_argument('--shots',type=Path,default=ROOT/'.cache/viewer-archive')
    opt=parser.parse_args()
    with extract(opt.archive) as (work,report):
        site=functools.partial(Local,directory=str(work))
        with ThreadingHTTPServer(('127.0.0.1',0),site) as server:
            base=f'http://127.0.0.1:{server.server_port}/'
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                with sync_playwright() as pw:
                    browser=pw.chromium.launch(channel='chrome',headless=True,
                                               args=['--enable-webgl','--ignore-gpu-blocklist'])
                    page=browser.new_page(viewport=dict(width=1512,height=940),service_workers='block')
                    external=[]
                    def restrict(route):
                        u=route.request.url
                        if u.startswith((base,'data:','blob:')):return route.continue_()
                        external.append(u.split(':')[0])
                        route.abort()
                    page.route('**/*',restrict)
                    run(page,base,opt.shots,True,False)
                    check=json.loads((opt.shots/'cast.json').read_text())
                    ids=[c['id'] for c in check['cast']]
                    if ids!=json.loads((work/'subjects.json').read_text())['subjects']:
                        raise ValueError('Catalog and roster differ')
                    catalog=json.loads((work/'characters/catalog.json').read_text())
                    if all(c.get('pipeline') for c in catalog):
                        from check_pipeline import run as check_pipeline
                        guide=browser.new_page(service_workers='block')
                        report['guide']=check_pipeline(guide,base,opt.shots/'pipeline',ids,sample=True)
                        guide.close()
                    if external:raise ValueError('Unexpected external request')
                    report.update(subjects=ids,layoutWidths=list(map(int,check['layout'])),
                             restored=check['restored'],levels=[2,1,0],externalRequests=len(external),
                             errors=check['errors'],browser=browser.version)
                    for subject in ids:
                        for level in report['levels']:
                            if not (work/'characters'/subject/f'lod{level}.glb').is_file():
                                raise ValueError('Missing detail level')
                    browser.close()
            finally:
                server.shutdown()
                thread.join()
    write(opt.out,report)
    print(report['archive'],report['subjects'],'ok')

if __name__=='__main__':main()

