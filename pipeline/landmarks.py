"""Measure reference landmarks once so rebuilding does not require the detector or API."""
import sys, hashlib, json, os
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from banana import ROOT,sha
from capture_set import save_points

def split(d):
    img=Image.open(d/'views.png').convert('RGB')
    w,h=img.size
    density=(np.array(img).min(-1)<228).sum(0)
    cuts=[0]
    for k in [1,2,3]:
        ix=np.arange(int((k-.15)*w/4),int((k+.15)*w/4))
        gap=ix[density[ix]<=3]
        if len(gap)==0: raise ValueError(f'No column gap near {k}/4 of {d}/views.png')
        cuts.append(int(np.median(gap)))
    cuts.append(w)
    for i,angle in enumerate(['face','west','back','east']):
        frame=img.crop((cuts[i],0,cuts[i+1],h))
        im=ImageOps.expand(frame,border=(60,0),fill='white')
        im.thumbnail((1800,2048),Image.Resampling.LANCZOS)
        im.save(d/(angle+'.jpg'),quality=98,subsampling=0)
        
def measure(paths,optional=False):
    paths=[p for p in paths if not p.with_suffix('.points.json').exists()
           or json.loads(p.with_suffix('.points.json').read_text()).get('sha256')!=sha(p)
           or (not optional and len(json.loads(p.with_suffix('.points.json').read_text()).get('points',[]))!=478)]
    if not paths:return
    import mediapipe as mp
    model=ROOT/'.cache/face_landmarker.task'
    if not model.exists():
        if os.getenv('THRUM_OFFLINE')=='1':raise RuntimeError('Missing cached landmark data and detector. Run the measurement stage first.')
        import requests
        model.parent.mkdir(exist_ok=True)
        r=requests.get('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',timeout=40)
        r.raise_for_status()
        model.write_bytes(r.content)
    if sha(model)!='64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff':
        raise ValueError('Unexpected face landmark model digest')
    vision=mp.tasks.vision
    opts=vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),num_faces=1)
    with vision.FaceLandmarker.create_from_options(opts) as detector:
        for path in paths:
            dst=path.with_suffix('.points.json')
            img=mp.Image.create_from_file(str(path))
            res=detector.detect(img)
            if not res.face_landmarks:
                if not optional:raise ValueError(f'No face in {path}')
                save_points(dst,{'sha256':sha(path),'points':[], 'status':'No reliable landmarks'})
                print('No automatic landmarks',path.name)
                continue
            points=np.array([[p.x*img.width,p.y*img.height,p.z*img.width] for p in res.face_landmarks[0]])
            save_points(dst,{'sha256':sha(path),'points':points.round(4).tolist()})
            print(path.name,points[[468,473,1,13,152],:2].round().tolist())
            
if __name__=='__main__':
    files=[]
    for name in sys.argv[1:]:
        d=ROOT/'sources'/name
        split(d)
        files+=[d/(key+'.png') for key in ('front','concept','compress','stretch','closed')]+[d/'face.jpg']
    measure(files)
