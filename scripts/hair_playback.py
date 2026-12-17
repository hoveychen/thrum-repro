"""Reconstruct every frame of a viewer Reel, including head-turn inertia and wind."""
import argparse,hashlib,json
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
from playwright.sync_api import sync_playwright
from hair_motion import ROOT,roster,inspect,write
from capture_set import digest
from hair_config import STYLES

RECORD="""({count,fps,wind})=>{
  const active=studio.active, file='lod'+active.level+'.glb'
  const face=obj.getObjectByName('Face'), hair=obj.getObjectByName('Hair')
  if(!active.hair.visible||!hair)throw Error('Missing hair')
  const {resources}=active.hair.profile
  const result={id:active.id,lod:active.level,style:active.hair.profile.style,
    roots:resources['roots.bin'],strands:resources['strands.bin'],
    head:active.info.resources[file],hair:active.hair.profile.resources[file],
    channels:face.morphTargetDictionary,frames:[]}
  for(let i=0;i<count;i++){
    studio.drive('Reel',i/count,1,1)
    active.hair.update(1/fps,wind,1,true)
    result.frames.push({face:[...face.morphTargetInfluences],air:[...hair.morphTargetInfluences]})
  }
  return result
}"""


def record(o,names):
    """Use the same time steps, normalized clip time and controller as scripts/reel.py."""
    tracks={}
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,
                 args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for name in names:
            for level in o.levels:
                page=browser.new_page(viewport={'width':320,'height':320})
                page.on('pageerror',lambda e: errors.append(str(e)))
                page.on('console',lambda m:errors.append(m.text[:600]) if m.type=='error' else None)
                page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
                if o.work!=ROOT:
                    from local_assets import mount
                    mount(page,o.work/'web/public/characters')
                page.goto(o.url+'?test=1&hair=1&c='+name+'&lod='+str(level)+('&style='+o.style if o.style else ''))
                page.wait_for_function('window.ready===true',timeout=90000)
                track=page.evaluate(RECORD,dict(count=round(o.seconds*o.fps),fps=o.fps,wind=o.wind))
                if errors:raise ValueError(errors[0])
                base=o.work/'web/public/characters'/name
                file=f'lod{level}.glb'
                if (track['id']!=name or track['lod']!=level or (o.style and track['style']!=o.style)
                    or track['head']!=digest(base/file) or track['hair']!=digest(base/o.layer/file)):
                    raise ValueError(f'The viewer and files disagree for {name} at level {level}')
                if not level and o.fibres and track.get('strands') and any(
                          track[k]!=digest(base/o.layer/(k+'.bin')) for k in ('roots','strands')):
                    raise ValueError('Strand data changed during playback')
                if not all(len(row['air'])==3 and np.isfinite(row['face']+row['air']).all() for row in track['frames']):
                    raise ValueError('Invalid playback values')
                tracks[name,level]=track
                print('Recorded',name,level,track['style'],len(track['frames']),'viewer frames',flush=True)
                page.close()
        browser.close()
    return tracks


def run(o):
    tracks=record(o,roster(o.names))
    levels=[]
    for (name,level),track in tracks.items():
        row=inspect(name,o,level,track)
        if row['headSHA256']!=track['head'] or row['hairSHA256']!=track['hair']:
            raise ValueError(f'Assets changed while checking {name} at level {level}')
        if not level and o.fibres and track.get('strands') and any(
                  row[k+'SHA256']!=track[k] for k in ('roots','strands')):
            raise ValueError('Strand data changed after playback')
        row['trackSHA256']=hashlib.sha256(json.dumps(track,sort_keys=True,allow_nan=False).encode()).hexdigest()
        levels.append(row)
    o.out.parent.mkdir(parents=True,exist_ok=True)
    write(o.out,dict(method='Chrome Reel controls sampled in playback order, full length with inertia. CPU reconstruction of head, ribbons and optional close-up filament centre lines. First 0.01 mm of intentional root contact excluded.',
                     fps=o.fps,seconds=o.seconds,wind=o.wind,levels=levels))
    if o.strict and any(x['posesWithHits'] or x['maxDriftMm']>.001 for x in levels):
        raise SystemExit('Playback crossed the head or lost an attachment')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--work',type=Path,default=ROOT,help='Private build to verify against a local viewer')
    a.add_argument('--seconds',type=float,default=19.2,help='Duration of one complete Reel')
    a.add_argument('--fps',type=int,default=30)
    a.add_argument('--wind',type=float,default=1)
    a.add_argument('--levels',type=int,nargs='+',choices=[0,1,2],default=[0,1,2])
    a.add_argument('--style',choices=STYLES,help='One published alternate style for the selected actors')
    a.add_argument('--fibres',action='store_true')
    a.add_argument('--strict',action='store_true')
    a.add_argument('--out',type=Path,default=ROOT/'proof/58-hair/ear-fit/playback.json')
    o=a.parse_args()
    if not -1<=o.wind<=1 or not 1<=o.fps<=240 or not 1<=o.seconds*o.fps<=12000:
        a.error('Use wind from -1 to 1, frame rate from 1 to 240 and up to 12,000 samples.')
    o.work=o.work.resolve()
    if o.work!=ROOT:
        url=urlparse(o.url)
        if url.scheme!='http' or url.hostname not in ('127.0.0.1','localhost','::1') or url.query or url.fragment:
            a.error('Use the root of a local HTTP viewer for a private build.')
    o.layer,o.loads,o.rigid='hair-styles/'+o.style if o.style else 'hair',['playback'],False
    run(o)
