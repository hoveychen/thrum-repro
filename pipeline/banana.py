"""Resumable Nano Banana 3 calls. Credentials are read locally and never serialized."""
import argparse, base64, hashlib, io, json, os, re
from pathlib import Path
import tempfile
from threading import Event
import numpy as np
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


# ---- Fleet bridge -------------------------------------------------------------
# Default provider. A missing image becomes a request file under .bridge/requests and the
# stage stops with BridgePending. An operator session renders it (fleet__image or a local
# perception model) and commits it with `python pipeline/banana.py fulfil DEST IMAGE ...`,
# which writes the same PNG + receipt as a provider call. Rerunning the stage is then a
# cache hit. THRUM_IMAGE_PROVIDER=gemini restores the direct Nano Banana calls below.
BRIDGE = ROOT/'.bridge'/'requests'
LONG = {'1K':1024,'2K':2048,'4K':4096}


class BridgePending(RuntimeError):
    """The image is queued for the operator. Captures already saved are kept."""


def provider():
    return os.getenv('THRUM_IMAGE_PROVIDER','fleet')


def _key(dest):
    rel=Path(dest).resolve().relative_to(ROOT)
    return '__'.join(rel.parts)


def _pixels(ratio,size):
    a,b=(float(x) for x in ratio.split(':'))
    edge=LONG.get(size,2048)
    w,h=(edge,round(edge*b/a)) if a>=b else (round(edge*a/b),edge)
    return [int(w),int(h)]


def request(dest,kind,prompt,refs,ratio='1:1',size='2K',options=None,role=None):
    dest=Path(dest)
    BRIDGE.mkdir(parents=True,exist_ok=True)
    body={'kind':kind,'role':role,'dest':str(dest.resolve().relative_to(ROOT)),'prompt':prompt,
          'refs':[{'path':str(Path(p).resolve()),'name':Path(p).name,'sha256':sha(p)} for p in refs],
          'ratio':ratio,'size':size,'pixels':_pixels(ratio,size),'options':options or {}}
    path=BRIDGE/(_key(dest)+'.json')
    path.write_text(json.dumps(body,indent=2))
    print('Queued',dest,'->',path,flush=True)
    raise BridgePending('Image queued for the operator: '+str(dest))


def pending():
    out=[]
    for f in sorted(BRIDGE.glob('*.json')) if BRIDGE.is_dir() else []:
        req=json.loads(f.read_text())
        if (ROOT/req['dest']).exists():f.unlink();continue
        req['request']=str(f)
        out.append(req)
    return out


# The pipeline projects with calibration(fit,key,size=2048) and similar fixed-size
# assumptions, i.e. it relies on the provider returning exactly the requested pixels.
# Other operators (e.g. the ChatGPT plan returns 1254x1254 for a 2K square) deliver
# other sizes, so fulfil resamples to req['pixels'] before committing.
ASPECT_TOLERANCE=.01   # relative aspect error stretched away; larger mismatches are padded
BACKGROUND={'normal':(0,0,0),'depth':(255,255,255)}   # fleet_perception encodings: invalid / infinity


def resample_method(kind,role,raw_png):
    """photo -> lanczos; normal/depth -> edge-aware linear; labels and other raw PNGs -> nearest."""
    if kind=='perception' and role in BACKGROUND:return role
    if kind=='perception' or raw_png:return 'nearest'
    return 'lanczos'


def _border(a):
    return np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])


def _fill(a,method):
    b=_border(a.reshape(a.shape[0],a.shape[1],-1))
    if method=='lanczos':return tuple(int(x) for x in np.median(b,0).round())
    if method in BACKGROUND:return BACKGROUND[method]
    colours,counts=np.unique(b,axis=0,return_counts=True)
    return tuple(int(x) for x in colours[counts.argmax()])


def _scale(a,size,method):
    """Resize an HxWxC uint8 array to size=(w,h)."""
    import cv2
    w,h=size
    if (a.shape[1],a.shape[0])==(w,h):return a
    if method=='lanczos':
        mode={3:'RGB',4:'RGBA',1:'L'}[a.shape[2]]
        im=Image.fromarray(a[...,0] if mode=='L' else a,mode)
        out=np.asarray(im.resize((w,h),Image.Resampling.LANCZOS))
        return out.reshape(h,w,-1)
    near=cv2.resize(a,(w,h),interpolation=cv2.INTER_NEAREST).reshape(h,w,-1)
    if method=='nearest':return near
    # Normals and depth: linear (area when shrinking) inside the subject, nearest at
    # the silhouette, so no pixel blends a surface value with the invalid background.
    smooth=cv2.INTER_AREA if w<a.shape[1] else cv2.INTER_LINEAR
    rgb=a[...,:3].astype(np.float32)
    valid=(np.abs(rgb-np.float32(BACKGROUND[method])).max(-1)>8).astype(np.float32)
    acc=cv2.resize(rgb*valid[...,None],(w,h),interpolation=smooth)
    weight=cv2.resize(valid,(w,h),interpolation=smooth)
    inner=weight>.999
    out=near.copy()
    lin=acc[inner]/weight[inner][:,None]
    if method=='normal':
        n=lin/127.5-1
        n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-6)
        lin=(n+1)*127.5
    out[inner,:3]=np.clip(np.rint(lin),0,255).astype(np.uint8)
    return out


def resample(im,target,method):
    """Return (image, record). Equal size is a no-op (record None)."""
    target=[int(target[0]),int(target[1])]
    if list(im.size)==target:return im,None
    mode=im.mode
    a=np.asarray(im).reshape(im.size[1],im.size[0],-1)
    w,h=im.size;tw,th=target
    error=abs((w/h)/(tw/th)-1)
    record={'method':method,'from':[w,h],'to':target,'aspectError':round(error,5)}
    if error<=ASPECT_TOLERANCE:
        out=_scale(a,(tw,th),method)
        record.update(fit='stretch',scale=[round(tw/w,6),round(th/h,6)])
    else:
        # Never crop provider pixels: scale uniformly to fit inside, centre, pad.
        s=min(tw/w,th/h)
        sw,sh=min(tw,round(w*s)),min(th,round(h*s))
        fill=_fill(a,method)
        out=np.empty((th,tw,a.shape[2]),np.uint8)
        out[...]=np.uint8(fill[:a.shape[2]] if len(fill)>=a.shape[2] else fill[0])
        x,y=(tw-sw)//2,(th-sh)//2
        out[y:y+sh,x:x+sw]=_scale(a,(sw,sh),method)
        record.update(fit='pad',scale=[round(sw/w,6),round(sh/h,6)],offset=[x,y],pad=[x,y,tw-sw-x,th-sh-y],fill=list(fill))
    out=out[...,0] if mode=='L' else out
    return Image.fromarray(out,mode),record


def fulfil(dest,image,source,model=None,note=None,raw_png=False):
    """Commit an operator-rendered image with a receipt. The request must still match its inputs."""
    dest=(ROOT/dest) if not Path(dest).is_absolute() else Path(dest)
    path=BRIDGE/(_key(dest)+'.json')
    if dest.exists():raise ValueError('Already captured '+str(dest))
    if not path.is_file():raise ValueError('No queued request for '+str(dest))
    req=json.loads(path.read_text())
    for r in req['refs']:
        if sha(r['path'])!=r['sha256']:raise ValueError('Reference changed since request: '+r['path'])
    im=Image.open(image)
    native=list(im.size)
    fmt=im.format
    if im.mode not in ('RGB','RGBA','L'):im=im.convert('RGB')
    im,resampled=resample(im,req['pixels'],resample_method(req['kind'],req['role'],raw_png))
    data=Path(image).read_bytes() if (raw_png and fmt=='PNG' and resampled is None) else None
    details={'model':model or source,'provider':source,'prompt':req['prompt'],
             'config':{'kind':req['kind'],'role':req['role'],'aspectRatio':req['ratio'],'imageSize':req['size'],
                       'requestedPixels':req['pixels'],'deliveredPixels':native,**req['options']},
             'inputs':{r['name']:r['sha256'] for r in req['refs']},'usage':None}
    if resampled:details['resample']=resampled
    if note:details['note']=note
    publish(dest,im,details,data)
    path.unlink()
    return dest


def generate(dest, prompt, refs=(), ratio='1:1', size='2K', options=None):
    dest=Path(dest)
    if dest.exists():
        print('Cached',dest,flush=True)
        return dest
    if os.getenv('THRUM_OFFLINE')=='1':raise RuntimeError('Missing offline capture '+str(dest))
    available()
    if provider()=='fleet':return request(dest,'generate',prompt,refs,ratio,size,options)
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

def perception_role(dest):
    stem=Path(dest).stem
    if stem.endswith('normal'):return 'normal'
    if stem.endswith('depth'):return 'depth'
    if 'mask' in stem:return 'mask'
    return 'map'


def perception_ratio(ref):
    """A 2K map keeps its reference's aspect (mouth-mask must match mouth-study, see enamel.measure)."""
    with Image.open(ref) as im:w,h=im.size
    return f'{w}:{h}'


def perception(dest,prompt,ref):
    dest=Path(dest)
    if dest.exists(): return dest
    if os.getenv('THRUM_OFFLINE')=='1':raise RuntimeError('Missing offline capture '+str(dest))
    available()
    if provider()=='fleet':return request(dest,'perception',prompt,[ref],perception_ratio(ref),'2K',role=perception_role(dest))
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


def main(argv=None):
    import sys
    argv=sys.argv[1:] if argv is None else argv
    if argv and argv[0] in CAST:
        a=argparse.ArgumentParser()
        a.add_argument('character',choices=CAST)
        a.add_argument('--output',type=Path,help='Save the concept and receipt separately before thrum init')
        args=a.parse_args(argv)
        return generate(args.output or ROOT/'sources'/args.character/'concept.png',DIRECTION+CAST[args.character])
    a=argparse.ArgumentParser(description='Fleet image bridge')
    sub=a.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('pending',help='List queued image requests as JSON')
    p.add_argument('--subject')
    f=sub.add_parser('fulfil',help='Commit a rendered image for a queued request')
    f.add_argument('dest',help='Destination path relative to the repository root')
    f.add_argument('image')
    f.add_argument('--source',required=True,help='e.g. fleet-agy, fleet-openai-plan, local-depth-anything')
    f.add_argument('--model')
    f.add_argument('--note')
    f.add_argument('--raw-png',action='store_true',help='Keep PNG bytes exactly (perception maps)')
    args=a.parse_args(argv)
    if args.cmd=='pending':
        items=[r for r in pending() if not args.subject or r['dest'].startswith(f'sources/{args.subject}/')]
        print(json.dumps(items,indent=2))
    else:
        fulfil(args.dest,args.image,args.source,args.model,args.note,args.raw_png)


if __name__=='__main__':
    main()
