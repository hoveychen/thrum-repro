"""Measure the bare crown silhouette directly on the exported face.

Report local turns over 10 mm of outline and both supporting locations.
The outline is independent of scalp hair, materials and illumination.
It diagnoses isolated corners and dips, not an ideal head proportion.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from chin_pad import sagittal
from exported import parse
from capture_set import digest

# Independent frontal, raised, overhead and posterior cameras.
ANGLES=((0,0),(0,26),(0,49),(-25,49),(25,49),(0,72),(0,90),
        (-90,0),(90,0),(180,0),(180,35))


def axes(yaw,pitch):
    a,b=np.radians([yaw,pitch])
    eye=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)])
    right=np.array([np.cos(a),0.,-np.sin(a)])
    return np.array([right,np.cross(eye,right),eye])


def outline(p,edges,yaw,pitch):
    """Sample triangle edge crossings. Require the whole probe above the ears."""
    v=p@axes(yaw,pitch).T
    # Retain low points during projection so a camera occlusion cannot be
    # mistaken for a notch in the crown. Remove only non-supporting edges.
    top=p[:,1].max()
    low=np.median(v[p[:,1]>.6*top,1])-.7*top
    e=edges[v[edges,1].max(1)>low]
    if not len(e):raise ValueError('Missing upper surface')
    x=np.arange(np.ceil(v[e,0].min())+1.,np.floor(v[e,0].max()),.5)
    chunks=[sagittal(v[:,[2,0,1]],e,row) for row in np.array_split(x,1+len(x)//32)]
    h,i,j,w=[np.concatenate(group) for group in zip(*chunks)]
    xyz=p[i]+w[:,None]*(p[j]-p[i])
    if pitch==90:
        # A true overhead contour is supported by the back of the head
        # around eye height. Exclude the lateral ears by breadth instead.
        upper=(np.abs(xyz[:,0])<.75*np.max(abs(p[:,0])))&(xyz[:,2]<.5*p[:,2].min())
    else:
        upper=xyz[:,1]>.24*top
    valid=(w>=0.)&(w<=1.)&upper
    # A missing extremum cuts the section. Never interpolate across ears
    # or measure a steep transverse edge as if it were a short arc.
    sections=np.split(np.arange(len(x)),np.flatnonzero(~valid)+1)
    runs=[]
    for ids in sections:
        ids=ids[valid[ids]]
        if len(ids)<25:continue
        contour=np.c_[x[ids],h[ids]]
        length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(contour,axis=0),axis=1))]
        t=np.arange(0.,length[-1],.5)
        if len(t)<35:continue
        uv=np.array([np.interp(t,length,row) for row in contour.T]).T
        pt=np.array([np.interp(t,length,row) for row in xyz[ids].T]).T
        curve=gaussian_filter1d(uv,2.7,axis=0)
        tangent=np.unwrap(np.arctan2(*np.gradient(curve,axis=0).T[::-1]))
        turns=np.degrees(tangent[6:-26]-tangent[26:-6])
        runs.append((turns,pt[16:-16]))
    if not runs:raise ValueError('Insufficient continuous vault outline')
    turn,site=[np.concatenate(group) for group in zip(*runs)]
    if not np.isfinite(turn).all():raise ValueError('Non-finite vault')
    def item(j):
        return dict(degrees=round(float(turn[j]),3),pointMm=site[j].round(2).tolist())
    return dict(crest=item(turn.argmax()),dip=item(turn.argmin()),
                samples=len(turn),medianDeg=round(float(np.median(turn)),3))


def measure(folder,level):
    info=json.loads((folder/'asset.json').read_text())
    path=folder/f'lod{level}.glb'
    v,tri,_=dict(parse(path,['Face'],neutral=True))['Face']
    p=(v-info['eye'])*(info.get('pupilSpanMm',62.5)/info['ipd'])
    if not np.isfinite(p).all():raise ValueError('Non-finite face')
    edges=np.unique(np.sort(np.c_[tri.ravel(),np.roll(tri,1,1).ravel()],axis=1),axis=0)
    views={f'{a}/{b}':outline(p,edges,a,b) for a,b in ANGLES}
    return dict(lod=level,mesh=digest(path),views=views)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--lod',type=int,choices=[0,1,2],default=0)
    a.add_argument('--folder',type=Path,default=ROOT/'web/public/characters')
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    reports={}
    for name in args.names:
        row=reports[name]=measure(args.folder/name,args.lod)
        views=row['views']
        for k,choose in [('crest',max),('dip',min)]:
            angle=choose(views,key=lambda a:views[a][k]['degrees'])
            peak=views[angle][k]
            print(name,args.lod,k,peak['degrees'],'deg per 10 mm at',angle,peak['pointMm'])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')
