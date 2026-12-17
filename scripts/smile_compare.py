"""Center real-time renders on the open mouth in the supplied reference."""
from plate import plate,ROOT,Image
from pathlib import Path
import sys
import numpy as np
def compare(capture,dest,with_study):
    d=Path(capture);dest=Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    for c in ['ivar','mara']:
        p=ROOT/'sources'/c
        a=Image.open(d/(c+'-open.png'))
        w,h=a.size
        a.crop((.15*w,.28*h,.85*w,.87*h)).save(dest/(c+'-detail.png'))
        rows.append([p/'mouth-study-input.png']+([p/'mouth-study.png'] if with_study else [])+[dest/(c+'-detail.png')])
    plate(dest/'match.jpg',rows,['STRETCH REFERENCE']+(['MACRO STUDY'] if with_study else [])+['LIVE 3D'],width=603,aspect=1.79)
if __name__=='__main__':compare(sys.argv[1],sys.argv[2],len(sys.argv)>3)
