"""Receive short-lived Studio transfer metadata on stdin, without persisting it."""
from pathlib import Path
import sys,json,requests,os
root=Path(__file__).resolve().parents[1]
def main():
    for line in sys.stdin:
        data=json.loads(line)
        if data.get('end'):break
        path=(root/data['path']).resolve()
        if not path.is_relative_to(root/'sources'): raise ValueError('bad path')
        if data['action']=='upload':
            assert path.suffix=='.jpg'
            r=requests.put(data['url'],data=path.read_bytes(),headers=data['headers'],allow_redirects=False,timeout=140)
        else:
            assert path.suffix=='.glb'
            r=requests.get(data['url'],timeout=300)
            if r.ok:
                assert r.content[:4]==b'glTF'
                path.write_bytes(r.content)
        print(path.name,r.status_code,flush=True)
if __name__=='__main__':
    try: main()
    except Exception as e:
        print(type(e).__name__,'transfer failure',flush=True)
        sys.exit(1)
