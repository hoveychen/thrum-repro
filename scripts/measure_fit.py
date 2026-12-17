"""Project final glTF triangles against measured wet lines and oral regions.
Uses camera-space depth and true vertex morphs, independent of material shading.
"""
from pathlib import Path
import numpy as np
import cv2,json,sys,argparse
from occlusion import ROOT,parse
from conform import conform
from articulation import pose_weights
from observations import SAMPLES,load
from oral_capture import SETS,reference
from raster import read,raster
from PIL import Image,ImageDraw,ImageFont

PX=9
WIDTH=810
HEIGHT=528
parts=['Face','Mouth','Teeth','Gingiva','Tongue']
def region(fit,name,case,meshes,center,scale,labels_only=False):
    mouth=case['mouth']
    shift=np.array([.5*(mouth['left']+mouth['right']),np.mean(np.array(mouth['lips'])[1:3,20])])
    zero=np.array([WIDTH/2,HEIGHT/2])-shift*[PX,-PX]
    weights=pose_weights()[name]
    layers=[]
    for part in parts:
        v,t,dsp=meshes[part]
        p=(v+sum(dsp[k]*amount for k,amount in weights.items() if k in dsp)-center)*100/scale
        xy=p.copy()
        xy[:,:2]=p[:,:2]*[PX,-PX]+zero
        good=(xy[t,2].max(1)>-60)&(xy[t,1].min(1)<HEIGHT)&(xy[t,1].max(1)>=0)
        q,b,depth=raster(xy,t[good],WIDTH,HEIGHT)
        if part=='Teeth':
            lo=np.linalg.norm(dsp['jawOpen'][t[good,0]],axis=-1)>1.e-6
            bottom=(q>=0)&lo[q]
        layers.append(depth)
    actual=np.argmax(layers,axis=0).astype('B')
    actual[(actual==2)&bottom]=5
    actual[layers[0]<-9999]=np.where(np.max(layers,axis=0)[layers[0]<-9999]<-9999,1,actual[layers[0]<-9999])
    # Restrict to mouth ROI, removing any uncovered pixels outside the head.
    aperture=(actual>0)
    aperture[:,:(WIDTH//2)-int(PX*39)]=False
    aperture[:,(WIDTH//2)+int(PX*39):]=False
    aperture[:30]=False
    aperture[-28:]=False
    _,labels,stats,centers=cv2.connectedComponentsWithStats(aperture.astype('uint8'))
    ok=np.where((abs(centers[:,0]-WIDTH/2)<20*PX)&(abs(centers[:,1]-HEIGHT/2)<17*PX)&(stats[:,4]>4))[0]
    aperture&=np.isin(labels,ok)
    actual[~aperture]=0
    if labels_only:return actual,zero
    xb=np.linspace(mouth['left'],mouth['right'],41)
    xx=np.rint(xb*PX+zero[0]).astype(int)
    strips=aperture[:,xx]
    top=(zero[1]-strips.argmax(0)+.5)/PX
    bot=(zero[1]-HEIGHT+strips[::-1].argmax(0)+.5)/PX
    up,low=np.array(mouth['lips'])[1:3]
    absent=~strips.any(0)
    top[absent]=bot[absent]=(up[absent]+low[absent])*.5
    inside=abs(SAMPLES)<.89
    gap=top[20]-bot[20]
    err=np.mean(np.abs(np.r_[top[inside]-up[inside],bot[inside]-low[inside]]))
    width=np.ptp(np.where(aperture.sum(0)>1)[0])/PX if (aperture.sum(0)>1).any() else 0
    area=max(1,aperture.sum())
    amount=lambda i:float((actual==i).sum()/area)
    tooth=(actual[:,xx]==2)
    cols=np.where(tooth.sum(0)>0)[0]
    tooth_h=float(np.median(tooth.sum(0)[17:24])/PX)
    def pair(observed,predicted):return [round(float(observed or 0),3),round(float(predicted),3)]
    result={'mouthWidth':pair(mouth['width'],width),'openMm':pair(mouth['aperture'],gap),'incisorHeight':pair(mouth.get('exposure'),tooth_h),
        'upperToothShare':pair(mouth.get('upperFraction'),amount(2)),'lowerToothShare':pair(mouth.get('lowerFraction'),amount(5)),
        'gumShare':pair(mouth.get('gumFraction'),amount(3)),'tongueShare':pair(mouth.get('tongueFraction'),amount(4)),
        'areaMm2':round(float(aperture.sum()/PX**2),3),'innerContourMm':round(float(err),3)}
    canvas=np.array([[45,48,54],[19,19,23],[241,229,199],[228,118,123],[165,70,91],[206,186,159]],'B')[actual]
    for i,curve in enumerate((up,low)):
        coords=np.rint(np.c_[xx,zero[1]-PX*curve]).astype('int32')
        cv2.polylines(canvas,[coords],False,(67,253,212),3,cv2.LINE_AA)
    return result,canvas

def measure(name,lod=0,dst=None):
    fit=conform(name)
    home=ROOT/'web/public/characters'/name
    info=json.loads((home/'asset.json').read_text())
    scale=info['ipd']/(fit.cfg.get('pupilSpanMm',62.5)/100)
    center=np.array(info['eye'])+([0,fit.eye_y,fit.eye_z]-np.mean([eye[0] for eye in fit.eyes],0))*scale
    meshes=dict(parse(home/f'lod{lod}.glb',parts))
    out={}
    if dst:dst.mkdir(exist_ok=True,parents=True)
    for k,case in fit.studies.items():
        out[k],img=region(fit,k,case,meshes,center,scale)
        if dst:Image.fromarray(img).save(dst/(k+'.jpg'),quality=94)
        m=out[k]
        print(k.ljust(12),'error',m['innerContourMm'],'gap',*m['openMm'],'upper',*m['incisorHeight'],'teeth',*m['upperToothShare'],'gum',*m['gumShare'],'lower',*m['lowerToothShare'])
    if dst:(dst/'oral.json').write_text(json.dumps(out,indent=2))
    return out

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('name')
    a.add_argument('--lod',type=int,default=0)
    a.add_argument('--out',type=Path)
    o=a.parse_args()
    measure(o.name,o.lod,o.out)
