"""Compare live oral motion, including poses with no photograph.

Fix the camera on the actual neutral capture. Hold eye spacing, projection
and public controls constant across all candidate builds. There are no
stand-in reference photographs for inferred poses.
"""
import argparse,base64,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from playwright.sync_api import sync_playwright
from matched import subject,weights_for,ROOT,conform
from virtual_camera import setup
from plate import plate,selection
from capture_set import digest
from workflow import write
from served_mesh import observe


def capture(browser,o,name):
    page=browser.new_page(viewport=dict(width=o.width,height=o.height))
    errors=[]
    page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('console',lambda e:errors.append(e.text[:600]) if e.type=='error' else None)
    loaded=observe(page,name,0)
    subject(page,name,SimpleNamespace(**vars(o),views=[]))
    fit=conform(name)
    home=o.assets/name
    mesh=loaded()
    if mesh!=digest(home/'lod0.glb'):raise ValueError('Viewer loaded a different head for '+name)
    metadata=json.loads((home/'asset.json').read_text())
    inferred=metadata.get('motionPrior',{}).get('inferred',[])
    center=(np.mean([eye[0] for eye in fit.eyes],0)-[0,fit.eye_y,fit.eye_z])*100.
    if o.camera_from:
        before=json.loads((o.camera_from/(name+'.json')).read_text())
        if before['subject']!=name or [before['width'],before['height']]!=[o.width,o.height]:
            raise ValueError('Mismatched subject or output size')
        camera=before['camera']
    else:
        _,_,target,_,_=setup(fit,'neutral','mouth',o.width,o.height)
        aim=np.asarray(target)-center+[0.,o.raise_mm-2.8,0.]
        camera=dict(targetMm=aim.tolist(),pupilSpanMm=fit.cfg.get('pupilSpanMm',62.5),
                    heightMm=o.span_mm*o.height/o.width)
    controls=weights_for(o.poses,[o.mode])
    transitions=set(o.poses)-set(controls)
    if transitions:
        from occlusion import positions
        _,_,_,cases=positions(name,True)
        for key in transitions:
            if key not in cases:raise ValueError('Unknown pose '+key)
            controls[key]={o.mode:cases[key]}
    details={}
    for pose in o.poses:
        source='transition' if pose in transitions else 'prior' if pose in inferred else 'capture'
        entry=details[pose]=dict(controls=controls[pose][o.mode],source=source,frames=[])
        for angle in o.angles:
            args=[entry['controls'],camera['targetMm'],camera['pupilSpanMm'],camera['heightMm'],o.mode,o.lighting,
                  0.,1.,np.radians(angle),'#151c1e',True]
            shot=page.evaluate('q=>calibrationShot(q)',args)
            path=o.out/f'{name}-{pose}-{angle}.png'
            path.write_bytes(base64.b64decode(shot))
            entry['frames'].append(dict(yaw=angle,file=path.name,sha256=digest(path)))
    page.close()
    if errors:raise RuntimeError(errors)
    if mesh!=digest(home/'lod0.glb'):raise ValueError('Head changed during the camera sweep')
    write(o.out/(name+'.json'),dict(subject=name,mesh=mesh,lighting=o.lighting,mode=o.mode,
                                     width=o.width,height=o.height,camera=camera,poses=details))


def compare(folders,labels,name,out,angle=0,width=405):
    if len(folders)!=len(labels):raise ValueError('Specify one label per folder')
    records=[json.loads((f/(name+'.json')).read_text()) for f in folders]
    first=records[0]
    rows=[]
    for d in records:
        if any(d[k]!=first[k] for k in ('lighting','width','height','subject')):raise ValueError('Mismatched views')
        if d.get('camera')!=first.get('camera'):raise ValueError('Mismatched camera calibration')
        if d.get('mode','Beauty')!=first.get('mode','Beauty'):raise ValueError('Mismatched render passes')
    for pose,item in first['poses'].items():
        row=[]
        for folder,d in zip(folders,records):
            p=d['poses'][pose]
            if p['controls']!=item['controls']:raise ValueError('Mismatched controls')
            frame=next(f for f in p['frames'] if f['yaw']==angle)
            file=folder/frame['file']
            if digest(file)!=frame['sha256']:raise ValueError('Stale frame')
            row.append(file)
        rows.append(row)
    plate(out,rows,labels,first['width']/first['height'],width)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--out',required=True,type=Path)
    a.add_argument('--assets',type=Path,default=ROOT/'web/public/characters')
    a.add_argument('--poses',nargs='+',default='neutral closedSmile gentle full laugh stretch A E O U F M'.split())
    a.add_argument('--angles',nargs='+',type=int,default=[0,28])
    a.add_argument('--width',type=int,default=850)
    a.add_argument('--height',type=int,default=420)
    a.add_argument('--span-mm',type=float,default=90.,help='Horizontal width of the crop in model mm')
    a.add_argument('--raise-mm',type=float,default=0.,help='Move centre up for the nasal and cheek context')
    a.add_argument('--camera-from',type=Path,help='Reuse all camera settings from a previous run')
    a.add_argument('--lighting',default='Capture')
    a.add_argument('--mode',choices=('Beauty','Clay','Albedo','Tangent'),default='Beauty')
    a.add_argument('--compare',nargs='+',type=Path)
    a.add_argument('--labels',nargs='+')
    opt=a.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    names=selection(opt.names)
    if opt.compare:
        for name in names:
            for angle in opt.angles:
                compare(opt.compare,opt.labels,name,opt.out/f'{name}-{angle}.jpg',angle)
    else:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
            for name in names:
                capture(browser,opt,name)
                print(name,len(opt.poses),'poses',opt.angles,flush=True)
            browser.close()
