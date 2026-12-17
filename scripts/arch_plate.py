"""Visualize the final crown surfaces, including hidden contacts at rest."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from occlusion import ROOT
from exported import parse
from check_bite import proximal,contact_tree
from raster import raster,interp
from base import unit

def render(path,angle,px=21):
    v,t,d=dict(parse(path,('Teeth',)))['Teeth']
    a=np.deg2rad(angle)
    c,s=np.cos(a),np.sin(a)
    M=np.array([[c,0,s],[0,1,0],[-s,0,c]])
    cfg=json.loads((path.parent/'asset.json').read_text())['oralLight']
    mm=(v-cfg['originMeters'])*cfg['unit']
    q=(mm+[0,1.,19.*s])@M
    q[:,0]-=.5*(q[:,0].max()+q[:,0].min())
    q[:,1]-=.5*(q[:,1].max()+q[:,1].min())
    w,h=int(68*px),int(26*px)
    hit,b,z=raster(q*[px,-px,1]+[w/2,h/2,0],t,w,h)
    n=unit(np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]]))
    normal=np.zeros_like(q)
    for k in range(3):np.add.at(normal,t[:,k],n)
    normal=unit(normal)
    valid=hit>=0
    area=t[hit[valid]]
    n=unit(interp(normal,t,hit[valid],b[valid]))
    lower=np.linalg.norm(d['jawOpen'][area[:,0]],axis=1)>.0001
    color=np.where(lower[:,None],[134,191,200],[249,224,193])
    light=.49+.46*np.maximum(0.,n@unit(np.array([-.62,.73,1.])))+.23*np.maximum(0.,n@unit(np.array([.59,.23,.55])))
    panel=np.full((h,w,3),[29,37,42],dtype='B')
    panel[valid]=(color*light[:,None]).clip(0,255)
    img=Image.fromarray(panel)
    contacts=proximal((v,t,d))['intersections']
    if contacts:
        # X-ray points mark intersecting triangles even behind the surface.
        tree=contact_tree(v,t)
        overlap=np.array(tree.overlap(tree))
        centers=q[t[overlap]].mean((1,2))
        draw=ImageDraw.Draw(img,'RGBA')
        for x,y,z in centers:
            x=x*px+w/2;y=-y*px+h/2
            draw.ellipse((x-3,y-3,x+3,y+3),fill=(255,79,56,190))
    return img,sum(len(x) for x in contacts.values())

def plate(roots,actors,lod,out,angle):
    width=653;height=round(width*26/68)
    canvas=Image.new('RGB',(42+len(roots)*(width+12),20+len(actors)*(height+58)),'#13191d')
    draw=ImageDraw.Draw(canvas)
    try:font=ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',17)
    except OSError:font=ImageFont.load_default(size=17)
    for j,who in enumerate(actors):
        for i,path in enumerate(roots):
            image,n=render(path/'characters'/who/('lod'+str(lod)+'.glb'),angle)
            x=27+(width+12)*i;y=10+j*(height+58)
            stage=('EARLIER' if i==0 else 'REFIT') if len(roots)>1 else 'ARCH CONTACTS'
            draw.text((x+4,y+12),f'{who.upper()}  /  {stage}     {n:02d} INTERSECTING PAIRS',fill='#ffa98e' if n else '#a6e3d3',font=font)
            canvas.paste(image.resize((width,height),Image.Resampling.LANCZOS),(x,y+41))
    out.parent.mkdir(exist_ok=True,parents=True)
    canvas.save(out,quality=96,subsampling=0)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--before',type=Path)
    a.add_argument('--assets',type=Path,default=ROOT/'web/public')
    a.add_argument('--names',nargs='+')
    a.add_argument('--lod',type=int,default=0)
    a.add_argument('--angle',type=float,default=24.)
    opt=a.parse_args()
    from plate import selection
    opt.names=selection(opt.names)
    roots=[opt.before,opt.assets] if opt.before else [opt.assets]
    plate(roots,opt.names,opt.lod,opt.out,opt.angle)

