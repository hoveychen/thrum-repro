"""Audit the optional concept pigmentation transfer in frontal image space."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from plate import ROOT, selection
sys.path.insert(0,str(ROOT/'pipeline'))
from portrait_pigment import measurements, span, features, transfer
from raster import read


def review(d, out):
    out.mkdir(exist_ok=True, parents=True)
    concept=read(d/'concept.png')
    front=read(d/'front.png')
    result, alpha, stats=transfer(d,front)
    a,b=measurements(d,'front'),measurements(d,'concept')
    stats.update(concept=features(b),front=features(a))
    stats['changePercent']={k:round((v/stats['concept'][k]-1)*100,2)
                            for k,v in stats['front'].items()}
    stats['subject']=d.name
    stats['colourMode']='diagnostic only' if alpha is None else 'aligned pigment candidate'
    (out/(d.name+'.json')).write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print(d.name,stats['state'],stats['changePercent'],stats.get('contrast'),flush=True)
    if alpha is None:
        return
    size=540
    def crop(rgb,p):
        c=p[[468,473]].mean(0)
        q=p[473]-p[468]
        m=cv2.getRotationMatrix2D(tuple(c.astype(float)),float(np.degrees(np.arctan2(q[1],q[0]))),
                                  size*.73/span(p))
        m[:,2]+=[size*.5-c[0],size*.25-c[1]]
        return Image.fromarray(cv2.warpAffine(rgb,m,(size,size),flags=cv2.INTER_CUBIC))
    preview=Image.new('RGB',(size*3+32,size+46),'#151c1e')
    pen=ImageDraw.Draw(preview)
    for i,(label,rgb,p) in enumerate((('Casting photo',concept,b),('Neutral capture',front,a),
                                       ('Pigment candidate',np.rint(result).astype('uint8'),a))):
        x=8+i*(size+8)
        pen.text((x+3,10),label,font=ImageFont.load_default(size=17),fill='#f0f3f5')
        preview.paste(crop(rgb,p),(x,38))
    preview.save(out/(d.name+'.jpg'),quality=98,subsampling=0)
    Image.fromarray((alpha*255).astype('uint8')).save(out/(d.name+'-support.png'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--out',type=Path,default=ROOT/'.cache/portrait-study')
    args=p.parse_args()
    for name in selection(args.names):
        review(ROOT/'sources'/name, args.out)
