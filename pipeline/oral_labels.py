"""Repair only unambiguous semantic collisions in registered mouth masks.

Always work on copies. The original source and its receipt remain the
record of what was returned. Colours are encoded as RGB bits 1, 2 and 4.
"""
import cv2
import numpy as np


def separate_rows(lab):
    """Split a shared enamel label across a continuous tongue/cavity gap.

    Opposed, disconnected enamel regions must overlap horizontally, each
    lying on the appropriate side of the opening. A closed bite, a space
    between neighbours, and an isolated patch of gum are not evidence for
    a second arch.
    """
    oral=lab>2
    if not oral.any():return lab,None
    area=int(oral.sum())
    counts={c:int((lab==c).sum()) for c in (3,7)}
    code=max(counts,key=counts.get)
    other=10-code
    if counts[code]<.075*area or counts[other]>.03*counts[code]:return lab,None
    h,w=lab.shape
    # Open a one-pixel bridge caused by antialiasing. Preserve the source
    # outline by using the eroded regions only as witnesses to the split.
    enamel=lab==code
    seed=cv2.morphologyEx(enamel.astype('B'),cv2.MORPH_OPEN,np.ones((3,3),'B'))
    count,idx,stats,_=cv2.connectedComponentsWithStats(seed)
    ids=np.flatnonzero(stats[1:,4]>max(32,area*.003))+1
    if len(ids)<2:return lab,None
    y=np.arange(h)[:,None]
    top=oral.argmax(0)
    bottom=h-1-oral[::-1].argmax(0)
    gap=np.where(oral.any(0),bottom-top,0)
    fraction=(y-top)/np.maximum(gap,1)
    groups=[[],[]]
    for k in ids:
        center=np.median(fraction[idx==k])
        if center<.35:groups[0].append(k)
        if center>.65:groups[1].append(k)
    if not all(groups):return lab,None
    upper,lower=[np.isin(idx,group) for group in groups]
    a=h-1-upper[::-1].argmax(0)
    b=lower.argmax(0)
    both=(upper.sum(0)>=3)&(lower.sum(0)>=3)&(b-a>np.maximum(5,gap*.14))
    link=((lab==4)|(lab==6))&(y>a)&(y<b)
    both&=link.sum(0)>.55*(b-a)
    width=int(np.count_nonzero(gap>6))
    if both.sum()<max(12,.11*width):return lab,None
    nearest=[cv2.distanceTransform((~m).astype('B'),cv2.DIST_L2,5) for m in (upper,lower)]
    invert=(nearest[1]<nearest[0]) if code==7 else (nearest[0]<nearest[1])
    move=enamel&invert&(nearest[int(code==7)]<3.6)
    if move.sum()<.014*area:return lab,None
    out=lab.copy()
    out[move]=other
    return out,dict(fromLabel=code,toLabel=other,pixels=int(move.sum()),
                    overlap=round(float(both.sum()/max(width,1)),4))


def separate_enamel(lab,photo=None):
    """Retain a dark upper incisal band when a gum label crosses the mouth.

    Visible upper gum with no enamel below it is ambiguous. A second
    witness from the source image is required. Compare relative yellow
    pigment against lower enamel and the adjacent lip, both in this crop.
    """
    fixed,record=separate_rows(lab)
    if record or photo is None:return fixed,record
    gum=lab==5
    if gum.sum()<120 or (lab==7).sum()>max(25,.03*gum.sum()):return lab,None
    lower=lab==3
    if lower.sum()<250 or (lab==6).sum()<320:return lab,None
    oral=cv2.morphologyEx((lab>2).astype('B'),cv2.MORPH_OPEN,np.ones((3,3),'B'))
    count,labels,stat,_=cv2.connectedComponentsWithStats(oral)
    if count<2:return lab,None
    oral=labels==(1+np.argmax(stat[1:,4]))
    h,w=oral.shape
    hi=oral.argmax(0)
    lo=h-1-oral[::-1].argmax(0)
    gap=np.where(oral.any(0),lo-hi,0)
    central=np.where(gap>max(12,.6*gap.max()))[0]
    if len(central)<.1*w:return lab,None
    mid=np.median(central)
    y,x=np.ogrid[:h,:w]
    band=gum&(y<hi+.34*gap)
    n,ids,stats,_=cv2.connectedComponentsWithStats(band.astype('B'))
    keep=np.flatnonzero(stats[1:,4]>.003*oral.sum())+1
    if not len(keep):return lab,None
    patch=np.isin(ids,keep)
    foot=h-1-patch[::-1].argmax(0)
    open_cols=(patch.sum(0)>4)&(lower.sum(0)>4)&(gap>11)
    open_cols&=(patch.argmax(0)-hi<4)&(lower.argmax(0)-foot>.25*gap)
    window=abs(x-mid)<.22*len(central)
    check=open_cols&window[0]
    overlap=np.count_nonzero(check)/max(1,window.sum())
    if overlap<.65:return lab,None
    def colour(mask):
        eroded=cv2.erode((window&mask).astype('B'),np.ones((3,3),'B'))>0
        if eroded.sum()<50:return np.nan,np.nan
        r,g,b=np.median(photo[eroded],axis=0)
        return (g-b)/max(8.,r-b),.213*r+.715*g+.072*b
    yellow,light=colour(patch)
    enamel,white=colour(lower)
    tissue,_=colour(lab==1)
    if not (.18<yellow<.76 and abs(yellow-enamel)<.17 and yellow>tissue+.075
            and .30*white<light<1.17*white):return lab,None
    out=lab.copy()
    out[patch]=7
    return out,dict(fromLabel=5,toLabel=7,pixels=int(patch.sum()),
                    overlap=round(float(overlap),4),yellow=round(yellow,3))


def foreground(photo):
    """Profile foreground against the neutral cutout background."""
    valid=(np.ptp(photo,axis=2)>14)&(photo.min(axis=2)<220)
    return cv2.morphologyEx(valid.astype('B'),cv2.MORPH_OPEN,np.ones((9,9),'B'))


def oblique_enamel(lab,photo):
    """Reject the white or grey cutout beyond an oblique cheek.

    Some sheets encode both background and enamel as pure white. Never
    threshold enamel colour itself. Require a large border component
    supported by the photo, and preserve highlights enclosed by skin.
    """
    white=(lab==7).astype('B')
    if not (white[:,:3].any() or white[:,-3:].any()):return lab
    n,labels,st,_=cv2.connectedComponentsWithStats(white)
    out=lab.copy()
    neutral=(np.ptp(photo,axis=2)<13)&(photo.min(axis=2)>156)
    for i in range(1,n):
        x,y,w,h,area=st[i]
        if x>=3 and x+w<lab.shape[1]-2:continue
        if area<.035*lab.size or h<.35*lab.shape[0]:continue
        patch=labels==i
        if neutral[patch].mean()<.72:continue
        tissue=cv2.morphologyEx((~neutral).astype('B'),cv2.MORPH_OPEN,np.ones((7,7),'B'))
        curves,_=cv2.findContours(tissue,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not curves:continue
        solid=np.zeros_like(white)
        cv2.drawContours(solid,[max(curves,key=cv2.contourArea)],-1,1,cv2.FILLED)
        # Discard thin halos where an anti-aliased skin edge overlaps the
        # segmented background. A connected tooth can survive in the interior.
        inside=cv2.erode(solid,np.ones((9,9),'B'))
        valid=cv2.morphologyEx(inside*patch,cv2.MORPH_OPEN,np.ones((7,7),'B'))
        out[patch&(valid==0)]=0
    return out


def profile_enamel(lab,photo):
    """Limit a border-connected white component to the visible upper edge.

    In a true side plate, ivory crowns may be merged into pure white
    outside the face. Only trust evidence immediately below the upper lip.
    """
    white=(lab==7).astype('B')
    if not white[:,:3].any():return lab
    _,labels,stats,_=cv2.connectedComponentsWithStats(white)
    ids=np.flatnonzero((stats[:,0]<3)&(stats[:,4]>.03*lab.size))
    ids=ids[ids!=0]
    if not len(ids):return lab
    on_border=np.isin(labels,ids)
    candidate=on_border&(foreground(photo)>0)
    if candidate.sum()<55:return lab
    # Reject thin colour halos along the lip silhouette and stray
    # fragments below the mandibular edge. Use proximity to the upper
    # vermilion and coherent ivory at the surface as independent evidence.
    distance=cv2.distanceTransform((lab!=1).astype('B'),cv2.DIST_L2,5)
    opened=cv2.morphologyEx(candidate.astype('B'),cv2.MORPH_OPEN,np.ones((5,5),'B'))
    count,idx,stats,_=cv2.connectedComponentsWithStats(opened)
    out=lab.copy()
    out[on_border]=0
    for i in range(1,count):
        x,y,w,h,area=stats[i]
        if w<7 or h<6 or x<3 or area<105 or area>.075*lab.size:continue
        region=idx==i
        if np.percentile(distance[region],3)>.067*lab.shape[0]:continue
        rgb=np.median(photo[region],0)
        if rgb.min()<43. or rgb[0]-rgb[1]>.28*rgb[0]:continue
        out[region]=7
    return out


def lower_rim(lab,rgb,normal,depth):
    """Look for a narrow incisal shelf in an unlabeled, dark opening.

    In a local mouth panel an upward-facing edge must cross both halves
    of the arch. Require the jump from far red depth into a nearer plane,
    a change in the photograph and a crest in camera-space normal Y.
    There must be a separate lower lip beyond the edge. A blue mask
    alone carries no information about the identity of a dark region.
    """
    from scipy.ndimage import gaussian_filter1d
    if any(v is None for v in (rgb,normal,depth)):return lab,None
    region=lab==4
    if region.sum()<1000 or ((lab>2)&~region).sum()>max(36,.025*region.sum()):return lab,None
    h,w=lab.shape
    x=np.arange(w)
    mask=region.sum(0)>6
    cols=np.flatnonzero(mask)
    if len(cols)<75 or len(cols)>w*.49:return lab,None
    center=np.median(cols)
    if abs(center-w/2)>w*.113:return lab,None
    left,right=cols[[0,-1]]
    span=right-left
    top=region.argmax(0)
    bottom=h-region[::-1].argmax(0)
    gap=bottom-top
    if not np.any(mask&(abs(x-center)<.064*span)):return lab,None
    if not 19.<np.median(gap[abs(x-center)<.064*span])<76.:return lab,None
    p=rgb.mean(-1)
    g=normal[:,:,1].astype(float)
    d=depth[:,:,0].astype(float)
    green=gaussian_filter1d(g,1.08,axis=0)
    y=np.arange(h)[:,None]
    candidate=region&(y>=top+np.maximum(4,.145*gap))&(y<=bottom-9)
    candidate&=(abs(x-center)<.39*span)&(gap>18)
    edge=np.where(candidate,green,-1).argmax(0)
    a=np.maximum(edge-6,0)
    b=np.minimum(edge+7,h-1)
    luma=p[b,x]-p[a,x]
    shade=d[a,x]-d[b,x]
    same=(green[edge,x]>184)&(green[edge,x]-green[a,x]>34)&(green[edge,x]-green[b,x]>19)
    usable=mask&candidate[edge,x]&same&(d[a,x]>=190)&(shade>11.)&(luma>=4.5)
    support=usable.sum()
    if support<max(.18*span,34):return lab,None
    mid=np.median(edge[usable])
    valid=usable&(abs(edge-mid)<4.8)
    if np.count_nonzero(valid)<.72*support:return lab,None
    if any((valid&(sign*(x-center)>4)).sum()<max(13,.084*span) for sign in (-1,1)):return lab,None
    first,last=np.flatnonzero(valid)[[0,-1]]
    if last-first<.275*span or last-first>.83*span:return lab,None
    border=gaussian_filter1d(np.interp(x,x[valid],edge[valid]),2.)
    keep=(x>=first)&(x<=last)&(bottom-border>5.)&(abs(x-center)<=.315*span)
    move=region&(y>=np.rint(border))&keep
    if not .071<move.sum()/region.sum()<.53:return lab,None
    out=lab.copy()
    out[move]=3
    return out,dict(fromLabel=4,toLabel=3,pixels=int(move.sum()),columns=int(valid.sum()),
                    height=float(np.median((bottom-edge)[valid])))

def mouth_fields(folder,stem):
    """Match the label geometry regardless of the returned image size."""
    from PIL import Image
    targets=tuple(folder/(stem+'-'+s+'.png') for s in ('normal','depth'))
    if not all(p.is_file() for p in targets):return None,None
    def load(p):
        with Image.open(p) as im:return np.asarray(im.convert('RGB').resize((2048,2048),Image.Resampling.LANCZOS))
    return tuple(load(q) for q in targets)


def front_enamel(cell,photo,fields,box):
    fixed,report=separate_enamel(cell,photo)
    if report or fields[0] is None:return fixed,report
    x,y,r,b=box
    return lower_rim(fixed,photo,*(v[y:b,x:r] for v in fields))


def audit(folder,dest):
    """Show every repaired cell alongside its untouched source and labels."""
    import json
    from PIL import Image,ImageDraw,ImageFont,ImageOps
    from capture_set import LIPS
    from raster import read
    panels=[]
    meta=[]
    for stem in [*(f'lips-{n}' for n in range(len(LIPS))),'rim-profile','rim-oblique']:
        info=folder/(stem+'.json')
        mask=folder/(stem+'-mask.png')
        source=folder/(stem+'.png')
        if not (info.is_file() and source.is_file() and mask.is_file()):continue
        rgb=cv2.resize(read(source),(2048,2048),interpolation=cv2.INTER_AREA)
        raw=cv2.resize(read(mask),(2048,2048),interpolation=cv2.INTER_NEAREST)
        fields=mouth_fields(folder,stem) if stem.startswith('lips-') else (None,None)
        labels=(raw>128).astype('B')@np.uint8([1,2,4])
        for pose,item in json.loads(info.read_text()).items():
            if item.get('mirror'):continue
            x,y,r,b=item['cell']
            cell=labels[y:b,x:r]
            photo=rgb[y:b,x:r]
            if stem=='rim-oblique':
                fixed=oblique_enamel(cell,photo)
                why='oblique background'
            elif stem=='rim-profile':
                fixed=profile_enamel(cell,photo)
                why='profile foreground'
            else:
                fixed,record=front_enamel(cell,photo,fields,item['cell'])
                why={5:'incisal band',4:'lower incisal shelf'}.get((record or {}).get('fromLabel'),'separate arches')
            if not np.any(fixed!=cell):continue
            meta.append(dict(path='performance/'+mask.name,pose=pose,repair=why,
                             changedPixels=int((fixed!=cell).sum()),upperPixels=int((fixed==7).sum()),
                             lowerPixels=int((fixed==3).sum())))
            def palette(values):
                return np.uint8((values[:,:,None]&np.uint8([1,2,4]))>0)*255
            panels.append((pose,stem,photo,palette(cell),palette(fixed)))
    if not panels:return []
    w,h=368,245
    out=Image.new('RGB',(3*(w+6)+6,(h+30)*len(panels)+5),'#161c20')
    pen=ImageDraw.Draw(out)
    font=ImageFont.load_default(size=14)
    for i,(pose,stem,*images) in enumerate(panels):
        top=(h+30)*i+5
        for j,(label,rgb) in enumerate(zip((pose+' / '+('Profile' if stem=='rim-profile' else 'Front'),'Source labels','Labels used for fitting'),images)):
            x=6+j*(w+6)
            pen.text((x+1,top+1),label,font=font,fill='#dce0e4')
            sheet=ImageOps.contain(Image.fromarray(rgb),(w,h),Image.Resampling.LANCZOS)
            out.paste(sheet,(x+(w-sheet.width)//2,top+21))
    out.save(dest,quality=96,subsampling=0)
    return meta
