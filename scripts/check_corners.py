"""Inspect both projected lip returns on exported meshes through true profile.

The far lip can disappear from the silhouette. Follow only the camera-side
wall, anchored to the shared upper/lower knot in the animated wet margin.
Report its shape separately from a missing patch of cheek.
"""
import argparse,json,sys
from pathlib import Path
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from raster import raster
from capture_set import digest
from corner_profile import INSET,section
from corner_check import ANGLES,POSES,TRANSITIONS,RIM_POINTS,TIP_MM,EXPRESSION_POSES
RATE=8


def trace(profile,w):
    n=profile['split']
    pair=np.array([0,n-1,n,-1])
    def ends(value):return np.asarray(value).reshape(-1,3)[pair]
    knots=ends(profile['rest'])
    for k,value in profile['deltas'].items():
        if w.get(k):knots=knots+ends(value)*w[k]
    return knots[:2],np.linalg.norm(knots[:2]-knots[2:],axis=1).max()


def interface(meshes,scale):
    """Find the entire material seam from glTF connectivity.

    The shader traces alone cannot prove that the *other* surface moves
    with them. Weld texture splits in the bind pose, then compare every
    exported delta on both sides, including duplicates at UV boundaries.
    """
    def boundary(mesh):
        v,tr,_=mesh
        _,idx=np.unique(v,axis=0,return_inverse=True)
        t=idx.ravel()[tr]
        pair=np.stack((t,np.roll(t,-1,1)),axis=-1).reshape(-1,2)
        a,n=np.unique(np.sort(pair,1),axis=0,return_counts=True)
        return np.flatnonzero(np.isin(idx.ravel(),a[n==1]))
    skin,mouth=meshes['Face'],meshes['Mouth']
    face=boundary(skin)
    lining=boundary(mouth)
    lookup={}
    for j in face:lookup.setdefault(tuple(skin[0][j]),[]).append(j)
    shared=[(i,j) for i in lining for j in lookup.get(tuple(mouth[0][i]),())]
    points=len({tuple(mouth[0][i]) for i,j in shared})
    if not shared or len({i for i,j in shared})!=len(lining):
        raise ValueError('Detached lip lining in bind pose')
    i,j=np.array(shared).T
    error=np.zeros((len(i),3))
    for k in set(skin[2])|set(mouth[2]):
        a=skin[2][k][j] if k in skin[2] else 0.
        b=mouth[2][k][i] if k in mouth[2] else 0.
        error+=abs(a-b)
    # A simultaneous upper bound for any combination of unit channels.
    bound=np.linalg.norm(error,axis=1).max()*1000./scale
    return dict(vertices=points,splitBoundMm=round(float(bound),7))


def backing(empty,void,rate):
    """Find the last clear line of sight to the background in profile.

    Search along the opening as well as inside closed holes. Measure a
    central band of rows at the turn. Eight mm is a lower bound when the
    sampled window contains only cheek, tongue or teeth.
    """
    def clean(mask):
        r=max(1,int(round(.13*rate)))
        return cv2.morphologyEx(mask.astype('B'),cv2.MORPH_OPEN,
                                np.ones((2*r+1,2*r+1),'B')).astype(bool)
    slit=clean(empty)
    if not slit.any():return dict(open=False)
    rows=np.flatnonzero(slit.any(1))
    end=slit.shape[1]-1-slit[rows,::-1].argmax(1)
    tip=int(end.max())
    center=np.median(rows[end>=tip-.25*rate])
    # Keep the whole terminal aperture, including the area directly
    # below the last visible tooth. Suppress sub-pixel seam noise.
    core=cv2.erode(slit.astype('B'),np.ones((3,3),'B'))>0
    zone=core&((tip-np.arange(slit.shape[1]))<TIP_MM*rate)
    near=abs(rows-center)<=1.5*rate
    sky=clean(void&slit)[rows]
    distance=(end[:,None]-np.arange(slit.shape[1]))/rate
    clear=np.min(np.where(sky,distance,8.),axis=1)
    if not near.any():near=end==tip
    # Measure a tab even when the background at its end is connected to
    # the main opening. Follow only the local turn, avoiding the incisors.
    height=(rows-center)/rate
    right=sky.shape[1]-1-sky[:,::-1].argmax(1)
    def notch(down,span):
        used=sky.any(1)&(height*down>0.)&(height*down<span)
        reach=(tip-right[used][::down])/rate
        return round(float(np.max(np.maximum.accumulate(reach)-reach,initial=0.)),4)
    return dict(open=True,centralMm=round(float(np.median(clear[near])),4),
                tipMm=TIP_MM,tipAreaMm2=round(float(zone.sum()/rate**2),4),
                tipSkyMm2=round(float((zone&void).sum()/rate**2),4),
                upperNotchMm=notch(-1,6.),lowerNotchMm=notch(1,11.5),
                nearestMm=round(float(np.min(np.where(sky,(tip-end[:,None])/rate+distance,8.))),4),
                skyMm2=round(float((sky&(distance<5.)).sum()/rate**2),4))


def defects(mask,rate):
    """Report a perforated corner or a pocket separated from the aperture.

    A throat visible through an open profile is legitimate. Unsupported
    holes closed on all sides and a sustained reversal near the terminus
    are distinct. Store the latter for review, since a smile can have a
    short curved closure before it opens.
    """
    work=cv2.morphologyEx(mask.astype('B'),cv2.MORPH_OPEN,np.ones((3,3),'B'))
    n,labels,st,_=cv2.connectedComponentsWithStats(work)
    if n==1:return dict(islandMm2=0.,reversalMm=0.)
    h,w=work.shape
    x,y,a,b,size=st[1:].T
    interior=(x>0)&(x+a<w)&(y>0)&(y+b<h)
    island=(size*interior).max()/rate**2
    # Look at the final five mm of the component connected to the
    # mouth. Ignore isolated fragments caught by the test above.
    main=labels==(1+np.argmax(size))
    used=np.flatnonzero(main.any(0))
    rev=0.
    if len(used)>rate:
        cols=used[-5*rate:]
        heights=main[:,cols].sum(0)/rate
        rev=float(np.max(heights-np.minimum.accumulate(heights)))
    return dict(islandMm2=round(float(island),4),reversalMm=round(rev,4))


def uncovered(meshes,w,anchor,scale,center,side,c,s,empty,*,profile=False):
    """Re-test a possible pinhole with every occluding surface.

    At the onset of a smile the lips often part at the sides first,
    exposing only lining. A side-on projection can also contain all
    of the jaw opening. Only a separate, unbacked patch inside the
    attached cheek is a missing wall. In profile, also trace how far a
    ray travels before finding a surface on this half of the head. The
    other cheek can screen a missing fold when viewed from the side.
    """
    void=empty.copy()
    if profile:across=empty.copy()
    for name in ('Mouth','Teeth','Gingiva','Tongue','Face'):
        v,tr,deltas=meshes[name]
        p=(v+sum(deltas[k]*val for k,val in w.items() if k in deltas)-anchor)*1000./scale
        x,y,z=(p-center).T
        q=np.c_[side*x*c-z*s,-y,side*x*s+z*c]
        view=(abs(q[:,0])<25.)&(abs(q[:,1])<26.)
        near=tr[view[tr].any(1)]
        if not len(near):continue
        hit,_,depth=raster((q+[14.,17.,0.])*[RATE,RATE,1.],near,void.shape[1],void.shape[0])
        void&=hit<0
        if profile:across&=(hit<0)|(depth+side*center[0]<0.)
        if not (across if profile else void).any():break
    if profile:return void,across
    return void


def background(meshes,w,anchor,scale,center,side,c,s,empty,void=None,*,silhouette=None):
    if void is None:void=uncovered(meshes,w,anchor,scale,center,side,c,s,empty)
    if not void.any():return 0.
    # Test connectivity *before* projecting teeth or trimming the aperture
    # to skin above and below it. A hollow between a pursed lip and the
    # chin can appear enclosed after that trim, even though its background
    # connects to the image boundary in the original silhouette.
    region=empty if silhouette is None else ~silhouette
    _,labels,st,_=cv2.connectedComponentsWithStats(region.astype('B'))
    x,y,a,b,size=st.T
    interior=(x>0)&(x+a<void.shape[1])&(y>0)&(y+b<void.shape[0])
    interior[0]=False
    return defects(void&interior[labels],RATE)['islandMm2']


def measure(meshes,anchor,scale,cases,profile):
    if not profile:return {}
    v,tri,d=meshes['Face']
    poses={}
    problems=[]
    highest=[]
    seam=interface(meshes,scale)
    worst=seam['splitBoundMm']
    if worst>.005 or seam['vertices']!=RIM_POINTS:problems.append(dict(seam=seam))
    for key,w in cases.items():
        if key not in POSES and not key.startswith(TRANSITIONS):continue
        p=(v+sum(d[k]*amount for k,amount in w.items() if k in d)-anchor)*1000./scale
        corners,error=trace(profile,w)
        worst=max(worst,float(error))
        if error>.005:problems.append(dict(pose=key,mismatchMm=round(float(error),5)))
        rows=poses[key]={}
        for side,center in zip((-1,1),corners):
            # Cull in model coordinates first. The view always includes
            # enough attached cheek beyond the shared endpoint.
            x,y,z=(p-center).T
            near=(side*p[:,0]>=0)&(abs(y)<29.)&(z>-35.)&(z<42.)
            t=tri[near[tri].any(1)]
            for angle in ANGLES:
                a=np.deg2rad(angle)
                c,s=np.cos(a),np.sin(a)
                q=np.c_[side*x*c-z*s,-y,side*x*s+z*c]
                hit,_,_=raster((q+[14.,17.,0.])*[RATE,RATE,1.],t,24*RATE,36*RATE)
                # Clip the height to skin-supported pixels to exclude
                # any sliver of empty background on the chin side.
                present=hit>=0
                empty=(~present)&np.maximum.accumulate(present,0)&np.maximum.accumulate(present[::-1],0)[::-1]
                data=defects(empty,RATE)
                yaw=side*angle
                void=None
                if angle==90:
                    if empty.any():
                        void,across=uncovered(meshes,w,anchor,scale,center,side,c,s,empty,profile=True)
                    else:void=across=empty
                    data['backing']=backing(empty,void,RATE)
                    data['nearSide']=backing(empty,across,RATE)
                if data['islandMm2']:
                    data['unbackedMm2']=background(meshes,w,anchor,scale,center,side,c,s,empty,void,
                                                   silhouette=present)
                    if data['unbackedMm2']:
                        problems.append(dict(pose=key,yaw=yaw,unbackedMm2=data['unbackedMm2']))
                if data['reversalMm']:
                    highest.append(dict(pose=key,yaw=yaw,reversalMm=data['reversalMm']))
                if key in EXPRESSION_POSES and (arc:=section(empty,1./RATE)):
                    data.update(gapMm=arc['gap'].round(4).tolist(),riseMm=arc['rise'].round(4).tolist())
                rows[str(yaw)]=data
    return dict(yawDegrees=sorted(int(s*a) for s in (-1,1) for a in ANGLES),
                samples=sum(map(len,poses.values())),insetsMm=INSET.tolist(),maxSplitMm=round(worst,6),
                largestReversals=sorted(highest,key=lambda x:-x['reversalMm'])[:6],
                seam=seam,failures=problems,byPose=poses)


if __name__=='__main__':
    import occlusion
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--lod',type=int,choices=(0,1,2),default=0)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--out',type=Path,default=ROOT/'.cache/returns.json')
    opt=parser.parse_args()
    occlusion.ROOT=opt.root.resolve()
    records={}
    for name in opt.names:
        here=occlusion.ROOT/'web/public/characters'/name
        data=json.loads((here/'asset.json').read_text())
        record=measure(*occlusion.positions(name,opt.all,opt.lod),data.get('oralLight'))
        records[name]=dict(glb=digest(here/f'lod{opt.lod}.glb'),lod=opt.lod,**record)
        print(name,opt.lod,record['samples'],'samples',len(record['failures']),'flags',record['failures'][:2],record['largestReversals'][:2],flush=True)
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    opt.out.write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    if any(v['failures'] for v in records.values()):raise SystemExit(1)
