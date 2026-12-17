"""Resumable Nano Banana 3 calls. Credentials are read locally and never serialized."""
import argparse, base64, hashlib, io, json, os, re
from pathlib import Path
import tempfile
from threading import Event
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'gemini-nano-banana-3'
CAST = {
    'ren': 'Ren, a magnetic 36-year-old Japanese maritime search and rescue pilot. A strikingly beautiful, distinctive face with a quietly reassuring look in her eyes. A broad, compact square face. Wide high cheekbones above a visible strong flared jaw tapering abruptly to a short gently recessed dimpled chin. A low rounded broad cranium. Long softly hooded almond eyes with epicanthic folds, one lid unfolding a little more than the other, warm dark amber irises, straight expressive black brows. A short nose with a low bridge and softly modelled tip. A precisely shaped cupid bow with one corner slightly raised and a subtle, almost imperceptible closed-mouth smile. Light golden olive sun-touched skin, wind-pink cheeks, subtle individual marks and a small distinctive dark mole beneath her left eye. Glossy blue-black hair brushed back in a practical low knot behind both exposed ears, a few loose damp strands in the sea air. Worn vivid signal vermilion immersion suit open over a dark navy ribbed collar with a little pale reflective piping. Practical, confident and effortlessly charismatic.',
    'ivar': 'Ivar, 67, a rugged North Atlantic cable ship engineer. Long rectangular gaunt face with a strong broken Roman nose, broad craggy cheekbones, thin upper lip, pale grey blue deep set eyes, windburnt fair weathered skin, broken capillaries and fine sun spots. Deep forehead wrinkles and pronounced crows feet and folds, an old short diagonal healed scar high on his left cheek. Thick greying salt and pepper eyebrows, coarse silver grey 2mm stubble over jaw, receding and cropped windswept silver hair brushed back with dark roots and tight short sides. Worn ochre yellow waterproof deck jacket unzipped at the raised collar over a charcoal rib knit high neck sweater.',
    'mara': 'Mara, a 29 year old Afro-Brazilian salvage diver with warm rich brown skin scattered with small freckles across nose and cheeks, strong arched natural dark brows, intense amber brown eyes, wide defined cheekbones, heart shaped face, broad rounded nose with a slight upturn and full sculpted lips. Complex layered deep mahogany dark curly bob with a left side part, dense tousled glossy loose corkscrew curls sweeping up then out and down to her jaw, shorter at the temples, a few fine copper sunlit curls springing away at her hairline. Forehead mostly visible. Worn petrol teal technical flight suit with a vermilion red inner collar over a black wetsuit.'
}
DIRECTION = '''A single original fictional lead for a grounded near-future maritime thriller set in the far north. A front-facing head and tops of shoulders character concept photograph, an arresting, specific human face. Looks directly at camera, level and centered, neutral mouth gently closed, emotion restrained. Premium live action casting still, 105mm portrait lens, nearly orthographic. Entire hair silhouette in frame. Cool slate seamless background. Soft broad side light with a fine cold rim. Tack sharp, extremely high frequency true skin pores, imperfections, asymmetric features, lifelike wet eyes, individual hair fibers and realistic fabric weave. Unretouched, no glam retouching or smoothing. One person, no headgear, jewelry, glasses, logos, graphics, writing or frame. '''

def secret(name):
    if os.getenv(name): return os.environ[name]
    if (ROOT/'.env').exists():
        for l in (ROOT/'.env').read_text().splitlines():
            if l.strip().startswith(name+'='): return l.split('=',1)[1].strip().strip('"\'')
    return ''

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def publish(dest,im,details,raw=None):
    """Commit a complete PNG plus its provenance. A partial response is never a cache hit."""
    im.load()
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.capture-') as tmp:
        pending=Path(tmp)/dest.name
        if raw is None:im.save(pending,format='PNG')
        else:pending.write_bytes(raw)
        details.update(sha256=sha(pending),size=im.size)
        pending.with_suffix('.json').write_text(json.dumps(details,indent=2))
        if dest.exists():raise ValueError('Concurrent capture for '+dest.name)
        pending.with_suffix('.json').replace(dest.with_suffix('.json'))
        pending.replace(dest)
    print('Saved',dest,im.size,flush=True)
    return dest

_spending_pause = Event()


class SpendLimit(RuntimeError):
    """Pause one worker process, including any queued camera and map jobs."""


def available():
    if _spending_pause.is_set():
        raise SpendLimit('Nano Banana project spending limit reached. Captures are saved. '
                         'Wait for the provider limit to clear before resuming the same job.')


def post_image(dest, url, **kwargs):
    for i in range(4):
        available()
        r=requests.post(url, **kwargs)
        if r.status_code==429:
            message=r.text.lower()
            if any(k in message for k in ('spending cap','spend cap','spending limit','spend limit','monthly spend')):
                _spending_pause.set()
                available()
        if r.status_code not in (429,502,503,504) or i==3:
            return r
        # A long provider cooldown should return to the resumable job boundary.
        delay=r.headers.get('Retry-After','').strip()
        if delay and (not delay.isdigit() or int(delay)>120):
            return r
        print(f'Temporary {r.status_code} on {dest.name}, retry {i+1}/3',flush=True)
        _spending_pause.wait(max(8*2**i,int(delay or 0)))


def generate(dest, prompt, refs=(), ratio='1:1', size='2K', options=None):
    dest=Path(dest)
    if dest.exists():
        print('Cached',dest,flush=True)
        return dest
    if os.getenv('THRUM_OFFLINE')=='1':raise RuntimeError('Missing offline capture '+str(dest))
    available()
    key=secret('GEMINI_API_KEY')
    if not key: raise RuntimeError('Set GEMINI_API_KEY in .env')
    dest.parent.mkdir(parents=True,exist_ok=True)
    imgs=[]
    for p in refs:
        with Image.open(p) as im: mime=Image.MIME[im.format]
        imgs.append({'inlineData':{'mimeType':mime,'data':base64.b64encode(Path(p).read_bytes()).decode()}})
    config={'responseModalities':['IMAGE'],'imageConfig':{'aspectRatio':ratio,'imageSize':size}}
    if options: config['imageConfig'].update(options)
    body={'contents':[{'parts':imgs+[{'text':prompt}]}],'generationConfig':config}
    print('Requesting',dest,flush=True)
    r=post_image(dest,f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent',
                 headers={'x-goog-api-key':key},json=body,timeout=(20,420))
    if not r.ok: raise RuntimeError(str(r.status_code)+' '+r.text[:700].replace(key,'[redacted]'))
    data=r.json()
    parts=next(iter(data.get('candidates',[])),{}).get('content',{}).get('parts',[])
    raw=[x['inlineData'] for x in parts if 'inlineData' in x and not x.get('thought')]
    if not raw: raise RuntimeError('No image: '+str([x.get('finishReason') for x in data.get('candidates',[])]))
    im=Image.open(io.BytesIO(base64.b64decode(raw[-1]['data'])))
    return publish(dest,im,{'model':data.get('modelVersion',MODEL),'prompt':prompt,'config':config,
                            'inputs':{Path(p).name:sha(p) for p in refs},'usage':data.get('usageMetadata')})

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('character',choices=CAST)
    a.add_argument('--output',type=Path,help='Save the concept and receipt separately before thrum init')
    args=a.parse_args()
    generate(args.output or ROOT/'sources'/args.character/'concept.png',DIRECTION+CAST[args.character])

def perception(dest,prompt,ref):
    if dest.exists(): return dest
    if os.getenv('THRUM_OFFLINE')=='1':raise RuntimeError('Missing offline capture '+str(dest))
    available()
    key=secret('GEMINI_API_KEY')
    if not key: raise RuntimeError('Set GEMINI_API_KEY')
    body={'model':MODEL,'input':[{'type':'image','mime_type':'image/png','data':base64.b64encode(ref.read_bytes()).decode()},
                                {'type':'text','text':prompt}],
          'generation_config':{'thinking_level':'minimal' if 'mask' in dest.stem else 'high'},
          'response_format':{'type':'image','mime_type':'image/png','image_size':'2K'},'store':False}
    print('Map',dest,flush=True)
    r=post_image(dest,'https://generativelanguage.googleapis.com/v1beta/interactions',json=body,
                 headers={'x-goog-api-key':key,'Api-Revision':'2026-05-20'},timeout=(25,420))
    if not r.ok: raise RuntimeError(str(r.status_code)+' '+r.text[:700].replace(key,'[redacted]'))
    data=r.json()
    imgs=[p for s in data['steps'] if s['type']=='model_output' for p in s.get('content',[]) if p['type']=='image']
    if not imgs: raise RuntimeError('No map produced '+data.get('status',''))
    raw=base64.b64decode(imgs[0]['data'])
    im=Image.open(io.BytesIO(raw))
    if im.format!='PNG': raise ValueError('Expected lossless PNG')
    return publish(dest,im,{'model':MODEL,'prompt':prompt,'config':body['response_format'],
                            'inputs':{ref.name:sha(ref)},'usage':data.get('usage')},raw)
