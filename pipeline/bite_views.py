"""Aligned oblique and profile crops for fitting the dental arch and lip returns."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from banana import ROOT,perception
from concurrent.futures import ThreadPoolExecutor
from extract import NORMAL,DEPTH
from oral_capture import SEGMENT
from fit_capture import calibration
from cameras import project
from conform import conform
import sys,json

from capture_set import local_plate_ready,save_plate
from capture_set import RIMS as VIEWS

def prepare(name):
    fit=conform(name,prior=True)
    d=fit.d;folder=d/'performance'
    for mode,cells in VIEWS.items():
        dest=folder/('rim-'+mode+'.png')
        if local_plate_ready(dest):continue
        side=mode=='profile'
        source='west' if side else 'obliqueLeft'
        sheet=Image.new('RGB',(2048,2048),'white')
        data={}
        for i,k in enumerate(cells):
            angle='east' if k=='opposite' else source
            file=d/'scan'/(angle+'.png') if k in ('neutral','opposite') else folder/(k+'-'+mode+'.png')
            camera=calibration(fit,angle)
            span=84. if side else 103.
            origin=fit.v[474]+[0,-.045,-.208 if side else -.056]
            center=project(origin[None],camera)[0,:2]
            width=camera[2]*.01*span
            p=np.rint(np.r_[center-[width/2,width/3],center+[width/2,width/3]]).astype(int)
            x,y=i%2*1024,i//2*2048//3
            cell=x,y,x+1024,(i//2+1)*2048//3
            with Image.open(file) as im:
                crop=Image.new('RGB',(p[2]-p[0],p[3]-p[1]),'white')
                crop.paste(im,(-p[0],-p[1]))
                if k=='opposite':crop=ImageOps.mirror(crop)
                sheet.paste(crop.resize((1024,cell[3]-y),Image.Resampling.LANCZOS),(x,y))
            data[k]=dict(cell=cell,box=p.tolist(),source=str(file.relative_to(d)),mirror=k=='opposite')
        save_plate(dest,sheet,data)

def run(names):
    tasks=[]
    for name in names:
        prepare(name)
        for k in ('mask','normal','depth'):
            for mode in VIEWS:
                file=ROOT/'sources'/name/'performance'/('rim-'+mode+'.png')
                prompt=SEGMENT if k=='mask' else NORMAL if k=='normal' else DEPTH
                prompt+=' Preserve all six views and their crop, angle and precise position. These are all '+('side profile views.' if mode=='profile' else 'three-quarter portraits.')
                target=file.with_name(file.stem+'-'+k+'.png')
                if not target.is_file():tasks.append((target,prompt,file))
    with ThreadPoolExecutor(3) as pool:list(pool.map(lambda p:perception(*p),tasks))

if __name__=='__main__':
    if '--prepare' in sys.argv:
        for actor in sys.argv[2:]:prepare(actor)
    else:run(sys.argv[1:])

