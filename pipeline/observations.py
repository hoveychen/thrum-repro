"""Calibrated expression observations. Axes are model mm, +Y up, origin at pupil midpoint.
Pose rotation and camera scale come from the relatively stable orbital frame.
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from oral_capture import SETS,reference
from base import ramp

STABLE=[33,133,362,263,468,473,168,6,197,127,356]
UP=[61,78,191,80,81,82,13,312,311,310,415,308,291]
LO=[61,78,95,88,178,87,14,317,402,318,324,308,291]
LAB=[61,185,40,39,37,0,267,269,270,409,291]
BASE=[61,146,91,181,84,17,314,405,321,375,291]
BROW=[70,63,105,66,107,336,296,334,293,300]
CHEEK=[50,101,118,123,205,206,280,330,347,352,425,426]
SAMPLES=np.linspace(-1,1,41)
def points(file):
    p=file.with_suffix('.points.json')
    if not p.exists():return None
    data=np.asarray(json.loads(p.read_text())['points'],float)
    if len(data)!=478:return None
    return data[:,:2]

def similarity(source,dest,ids=STABLE):
    # IRLS downweights moving outer canthi, eyebrows, gaze and head drift.
    src=source[ids]
    dst=dest[ids]
    w=np.ones(len(src))
    for _ in range(5):
        a,b=[np.average(p,axis=0,weights=w) for p in (src,dst)]
        u,s,vt=np.linalg.svd((src-a).T@((dst-b)*w[:,None]))
        mat=(u@vt)*s.sum()/((src-a)**2*w[:,None]).sum()
        bias=b-a@mat
        error=np.linalg.norm(src@mat+bias-dst,axis=1)
        w=1/(1+(error/3.)**2)
    return mat,bias,float(np.median(error))

def profile_curve(mask,x,top):
    valid=mask.sum(0)>1
    if valid.sum()<6:return np.full_like(x,np.nan)
    y=mask.argmax(0) if top else len(mask)-1-mask[::-1].argmax(0)
    return np.interp(x,np.where(valid)[0],gaussian_filter1d(y[valid].astype(float),3.7))

def without_specks(mask,share=.002):
    """Drop isolated antialiasing pixels along a gum or enamel border.

    A blend of two other labels can threshold to a lip code. One such pixel
    below the lip would otherwise become the free margin of its column.
    """
    count,ids,stats,_=cv2.connectedComponentsWithStats(mask.astype('B'))
    if count<3:return mask
    keep=stats[:,4]>=share*stats[1:,4].max()
    keep[0]=False
    return keep[ids]

def measure_cell(mask,box,cell,transform,landmarks,photograph=None,fields=(None,None)):
    # 3-bit palette. Work at the returned mask resolution, including 4K.
    x,y,r,b=cell
    X,Y,W,H=box
    seg=mask[y:b,x:r]
    lab=(seg>128).astype('B')@np.array([1,2,4],'B')
    from oral_labels import front_enamel
    patch=None if photograph is None else photograph[y:b,x:r]
    lab,arch_split=front_enamel(lab,patch,fields,cell)
    up,lo=without_specks(lab==1),without_specks(lab==2)
    valid=up|lo
    repaired=False
    # Some contact sheets return red on *both* vermilions. Recover the
    # lower label only where the largest interior column separates them.
    if min(up.sum(),lo.sum())<.05*valid.sum() and (lab>2).sum()>4500:
        inner=cv2.morphologyEx(np.uint8(lab>2),cv2.MORPH_OPEN,np.ones((4,4),'B'))
        hi=profile_curve(inner,np.arange(inner.shape[1]),True)
        bot=profile_curve(inner,np.arange(inner.shape[1]),False)
        if np.isfinite(hi+bot).all():
            up=valid&(np.arange(len(valid))[:,None]<(hi+bot)*.5)
            lo=valid&~up
            repaired=True
    cols=np.where((valid.sum(axis=0)>6))[0]
    if len(cols)<100:return
    start,end=cols[0],cols[-1]
    A,bias=transform
    xx=start+(.5+.5*SAMPLES)*(end-start)
    def world(px,py):
        return (np.c_[px,py]*[(W-X)/(r-x),(H-Y)/(b-y)]+[X,Y])@A+bias
    lines=[world(xx,profile_curve(m,xx,top)) for m,top in [(up,True),(up,False),(lo,True),(lo,False)]]
    if not np.isfinite(lines).all():return
    outer,upper,lower,base=lines
    observed=np.ptp(upper[:,0])
    predicted=landmarks[291,0]-landmarks[61,0]
    if not .65<observed/predicted<1.38:return
    xlo,xhi=upper[0,0],upper[-1,0]
    middle=(upper[:,1]+lower[:,1])*.5
    error=np.mean(np.abs([xlo-landmarks[61,0],xhi-landmarks[291,0],upper[20,1]-landmarks[13,1],lower[20,1]-landmarks[14,1]]))
    # At the commissure, close the two margins on one point. Pure contact
    # pixels predict a hairline negative gap. Keep them exactly coincident.
    gap=np.maximum(0,upper[:,1]-lower[:,1]-.06)
    gap[[0,-1]]=0
    if np.max(gap)<.5:gap*=0
    upper[:,1]=middle+gap/2
    lower[:,1]=middle-gap/2
    inside=(lab>2)
    def amount(m):
        return round(float(m.sum()/inside.sum()),4) if inside.sum()>625 else 0.
    tooth=(lab==7)
    foot=profile_curve(tooth,xx,False)
    top=profile_curve(tooth,xx,True)
    at=abs(SAMPLES)<.22
    edge=None;tooth_h=0
    if tooth.sum()>600 and np.isfinite(foot).all():
        edge=round(float(np.median(world(xx,foot)[at,1])),3)
        tooth_h=round(float(np.median(world(xx,top)[at,1])-edge),3)
    bottom=profile_curve(lab==3,xx,True)
    lower_tip=None
    active=(lab==3).sum(0)
    if active.sum()>680 and np.median(np.interp(xx[at],np.arange(len(active)),active))>5:
        lower_tip=round(float(np.median(world(xx,bottom)[at,1])),3)
    # Ordered samples of each visible region. Missing columns stay missing,
    # including occluded posterior crowns and lower teeth in a closed pose.
    regions={}
    for k,j in [('maxilla',7),('mandible',3),('gingiva',5),('tongue',6),('cheek',4)]:
        area=lab==j
        if area.sum()<530:continue
        uu=world(xx,profile_curve(area,xx,True))[:,1]
        ll=world(xx,profile_curve(area,xx,False))[:,1]
        count=np.interp(xx,np.arange(len(active)),area.sum(0))
        data=np.c_[upper[:,0],uu,ll][(count>4)&np.isfinite(uu+ll)]
        if len(data):regions[k]=np.round(data,3).tolist()
    return {'regions':regions,'width':float(observed),'left':float(xlo),'right':float(xhi),
            'lips':np.round([a[:,1] for a in lines],4).tolist(),
            'aperture':round(float(gap[20]),3),'exposure':tooth_h,'upperEdge':edge,'lowerTip':lower_tip,
            'upperFraction':amount(tooth),'lowerFraction':amount(lab==3),'gumFraction':amount(lab==5),
            'tongueFraction':amount(lab==6),'maskLandmarkError':round(float(error),3),
            'splitMask':repaired,'archSplit':arch_split,'confidence':round(float((.87 if repaired else .96)*ramp(6.5,.7,error)),3)}

def contact_line(path,m,A,B):
    """Trace the shadow of a closed seam within the anatomical mask.

    The semantic mask has good outer boundaries but can erase a tubercle
    or a short contact notch. Recover only the local variation inside a
    narrow search band, leaving the global point of contact adjustable.
    """
    from raster import read,sample
    center=(m['right']+m['left'])*.5
    x=np.linspace(-.37,.37,161)*m['width']+center
    y=np.interp(x,np.linspace(m['left'],m['right'],41),np.mean(m['lips'][1:3],axis=0))
    offset=np.linspace(-3.1,3.1,75)
    grid=np.stack(np.broadcast_arrays(x,y+offset[:,None]),-1)
    gray=cv2.cvtColor(read(path),cv2.COLOR_RGB2GRAY).astype('f')
    luma=gaussian_filter1d(sample(gray,(grid-B)@np.linalg.inv(A)),1.9,axis=1)
    cost=luma+.93*offset[:,None]**2
    mode=offset[cost.argmin(0)]
    w=np.exp(-.5*((offset[:,None]-mode)/.39)**2-.116*(cost-cost.min(0)))
    shift=(offset@w)/np.maximum(.001,w.sum(0))
    line=gaussian_filter1d(y+shift,2.4)
    shadow=np.min(luma,axis=0)
    flank=np.median(luma[[1,4,8,-9,-5,-2]],axis=0)
    contrast=np.clip(1.-shadow/np.maximum(18.,flank),0.,1.)
    confidence=ramp(.1,.57,contrast)*ramp(2.64,1.53,abs(shift))
    hold=abs(x-center)<1.9
    sides=(abs(x-center)>3.3)&(abs(x-center)<5.4)
    prominence=(line[hold].mean()-line[sides].mean())*confidence[hold].mean()
    return dict(x=x.round(4).tolist(),y=line.round(4).tolist(),weight=confidence.round(4).tolist(),
                notch=round(float(prominence),4),contrast=contrast.round(4).tolist())


def sparse_opening(m,landmarks):
    """Use the inner commissures for an exposed opening, not the skin folds.

    All four curves still use the same material columns. Collapse the end
    of the slit onto one common point, preserving the measured central gap
    and the outer-lip shape. Leave a small, unobserved parting alone.
    """
    if m['aperture']<5.5 or m['confidence']>.4:return
    inner=landmarks[[78,308],0]
    outer=np.array([m['left'],m['right']])
    inset=(inner-outer)*[1.,-1.]
    if np.min(inset)<.36 or np.max(inset)>.092*m['width']:return
    span=inner[1]-inner[0]
    if not .85*m['width']<span<.983*m['width']:return
    grid=np.linspace(*inner,41)
    curves=[]
    for row in (LAB,UP[1:-1],LO[1:-1],BASE):
        x,y=landmarks[row,:2].T
        if np.any(np.diff(x)<-.45):return
        curves.append(np.interp(grid,x,y))
    a,b,c,e=curves
    center=.5*(b+c)
    gap=np.maximum(b-c,0.)
    gap[[0,-1]]=0.
    b,c=center+.5*gap,center-.5*gap
    # Fade the rolls into a shared corner. Never extend the outer colour
    # labels into skin at the end of the opening.
    end=ramp(1.,.876,abs(SAMPLES))
    a=b+end*np.maximum(0.,a-b)
    e=c-end*np.maximum(0.,c-e)
    m.update(width=float(span),left=float(inner[0]),right=float(inner[1]),
             cornerInsetMm=inset.round(4).tolist(),lips=np.array([a,b,c,e]).round(4).tolist())


def load(fit):
    d=fit.d;folder=d/'performance'
    ref=(fit.pts-fit.center)*[100/fit.scale,-100/fit.scale]
    out={}
    for n,labels in enumerate((*SETS,('blink',))):
        file=folder/f'lips-{n}-mask.png'
        masks=np.asarray(Image.open(file).convert('RGB').resize((2048,2048),Image.Resampling.NEAREST)) if file.exists() else None
        rects=json.loads((folder/f'lips-{n}.json').read_text()) if masks is not None else {}
        sheet=folder/f'lips-{n}.png'
        image=np.asarray(Image.open(sheet).convert('RGB').resize((2048,2048),Image.Resampling.LANCZOS)) if masks is not None and sheet.exists() else None
        from oral_labels import mouth_fields
        fields=mouth_fields(folder,f'lips-{n}') if masks is not None else (None,None)
        for k in labels:
            path=reference(d,k)
            pts=points(path)
            if pts is None:continue
            raw=(pts-fit.center)*[100/fit.scale,-100/fit.scale]
            M,bias,err=similarity(raw,ref)
            if k=='neutral':M=np.eye(2);bias=np.zeros(2)
            A=np.diag([100/fit.scale,-100/fit.scale])@M
            B=bias-fit.center@A
            lm=pts@A+B
            result={'source':str(path.relative_to(d)), 'alignmentMm':round(err,4),
                    'matrix':np.vstack([A,B]).round(8).tolist(),'landmarks':lm.round(4)}
            if k in rects:
                m=measure_cell(masks,**rects[k],transform=(A,B),landmarks=lm,photograph=image,fields=fields)
                if m:result['mouth']=m
            if k=='blink':
                # The closed-eye study has no oral segmentation. Preserve the
                # registered rest pose, do not infer an extra mouth shape.
                result['mouth']=dict(out['neutral']['mouth'],confidence=0.)
            if 'mouth' not in result:
                curves=[]
                for region in [LAB,UP,LO,BASE]:
                    p=lm[region];xs=np.linspace(*lm[[61,291],0],41)
                    curves.append(np.interp(xs,p[:,0],p[:,1]))
                result['mouth']={'width':float(np.ptp(xs)),'left':float(xs[0]),'right':float(xs[-1]),
                    'lips':np.round(curves,4).tolist(),'aperture':float(lm[13,1]-lm[14,1]),'confidence':.38}
                if k=='stretch':
                    from capture_set import compact
                    if compact(d):
                        sparse_opening(result['mouth'],lm)
                        from stretch_enamel import paired,lift_margin
                        enamel=paired(fit,result,pts)
                        if enamel:
                            lift_margin(result['mouth'],enamel)
                            result['mouth']['pairedEnamel']=enamel
            if k in ('neutral','closedSmile','anger','M','compress'):
                m=result['mouth']
                m['seam']=contact_line(path,m,A,B)
            ob=points(folder/(k+'-oblique.png'))
            if ob is not None:
                base=points(d/'scan/obliqueLeft.png')
                if base is not None:
                    from fit_capture import calibration
                    scale=100/calibration(fit,'obliqueLeft')[2]
                    u,v=[(p-1023.5)*[scale,-scale] for p in (ob,base)]
                    mat,b,err3=similarity(u,v)
                    result['obliqueMm']=round(err3,4)
                    result['obliqueDelta']=(u@mat+b-v).round(4)
                    result['obliqueMatrix']=np.vstack([np.diag([scale,-scale])@mat,b-np.array([1023.5*scale,-1023.5*scale])@mat]).round(8).tolist()
            out[k]=result
    from crown_study import register
    register(out)
    return out

if __name__=='__main__':
    from conform import conform
    import sys
    for name in sys.argv[1:]:
        data=load(conform(name))
        print('expression   | width   open    top    base    corner    tooth    edge   conf    lmerr    oblique')
        for k,d in data.items():
            m=d['mouth'];a,b,c,e=np.array(m['lips'])
            print(k.ljust(13),*('%6.2f'%v if v is not None else '    --' for v in [m['width'],m['aperture'],a[20]-b[20],c[20]-e[20],np.mean(b[[0,-1]])-b[20],m.get('exposure'),m.get('upperEdge'),m['confidence'],d['alignmentMm'],d.get('obliqueMm')]))
