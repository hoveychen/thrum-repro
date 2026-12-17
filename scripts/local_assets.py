"""Stream large local GLBs to a Playwright comparison over loopback.

Routing 75+ MB binary files as base64 in a single DevTools message can
close the browser target. Serve only files inside the public cast folder.
"""
from functools import partial
from pathlib import Path
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import atexit,threading
from urllib.parse import unquote,urlparse,quote
from functools import lru_cache


@lru_cache(maxsize=4)
def address(folder,allow=None):
    root=Path(folder).resolve()
    if not (root/'catalog.json').is_file():raise ValueError('Missing public character catalog')
    class Handler(SimpleHTTPRequestHandler):
        def log_message(self,*args):pass
        def end_headers(self):
            self.send_header('Access-Control-Allow-Origin','*')
            self.send_header('Cache-Control','no-store')
            super().end_headers()
        def send_head(self):
            path=Path(self.translate_path(self.path)).resolve()
            if (not path.is_relative_to(root) or not path.is_file() or
                    (allow is not None and path.relative_to(root).as_posix() not in allow)):
                self.send_error(404)
                return
            return super().send_head()
    service=ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,directory=str(root)))
    t=threading.Thread(target=service.serve_forever,args=(.15,),daemon=True)
    t.start()
    atexit.register(service.server_close)
    atexit.register(service.shutdown)
    return 'http://127.0.0.1:'+str(service.server_address[1])+'/'


def mount(page,folder):
    url=address(folder)
    def forward(route):
        path=unquote(urlparse(route.request.url).path)
        if path.startswith('/characters/'):
            route.continue_(url=url+quote(path.removeprefix('/characters/')))
        else:route.abort()
    page.route('**/characters/**',forward)
