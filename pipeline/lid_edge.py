"""Far-eye silhouette sampled from the skin and the surface of the eye.

Project the outward contour without the lashes. A geometric indentation
depends on both the shape of the lid and the placement of the globe. This
is a local curvature diagnostic, independent of the lighting and iris.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from raster import raster

def section(v,f,theta=47.,rate=14):
    # Local X points from the nose to the temple. The far eye looks
    # away from the camera, so the extreme is in the positive direction.
    a=np.deg2rad(theta)
    cs,sn=np.cos(a),np.sin(a)
    M=np.array([[cs,0.,sn],[0.,1.,0.],[-sn,0.,cs]])
    xx=v@M.T*[rate,-rate,1.]+[-6*rate,8*rate,0.]
    hit,_,z=raster(xx,f,18*rate+1,16*rate+1)
    return z

def contour(z,rate=14):
    return (z.shape[1]-1-np.argmax(z[:,::-1]>-999.,axis=1))/rate+6.

def lateral_width(skin,eye,rate=14):
    gap=max(1,round(1.48*rate))
    edge=gaussian_filter1d(contour(np.maximum(eye,skin),rate),.24*rate)
    zone=np.arange(round(4.*rate),round(12.25*rate))
    height=contour(eye,rate)
    d=.5*(edge[zone-gap]+edge[zone+gap])-edge[zone]
    diff=rate*np.gradient(edge)
    return np.array([d.max(),np.max(np.abs(diff[zone])),(edge-height)[zone].min(),np.max(edge[zone]-height[zone]),np.sum(eye>skin)/(rate**2)])

METRICS=('notchMm','slope','minOffsetMm','maxOffsetMm','visibleMm2')

def sweep(info,meshes,extra,angles=(43.,47.,51.),rate=14):
    """Include the physical meniscus and hold the authored gaze per pose."""
    from scipy.spatial.transform import Rotation
    scale=info.get('pupilSpanMm',62.5)/info['ipd']
    x0,y0=info.get('ocular',{}).get('gaze',[0.,.016])
    records={}
    for side,sign in [('Left',1),('Right',-1)]:
        origin=info['eyeCentres']['Eye'+side]
        sc=scale*np.array([sign,1.,1.])
        cap,faces,_=meshes['Eye'+side]
        poses={'neutral':{},**{k[5:]:v for k,v in extra.items()if k.startswith('hold.') and k!='hold.compress'}}
        records[side]={}
        for key,w in poses.items():
            angleset={}
            turn=Rotation.from_euler('XYZ',[-y0-w.get('_pitch',0.),x0-.022*sign,0.]).as_matrix()
            eye=((cap-origin)@turn.T)*sc
            layers=[]
            for obj in ('Face','Lid margin'):
                v,f,m=meshes[obj]
                p=(v-origin+sum((m[k]*v0 for k,v0 in w.items()if k in m),np.zeros_like(v)))*sc
                layers.append((p,f))
            for theta in angles:
                z=section(eye,faces,theta,rate)
                lid=np.maximum(*(section(v,f,theta,rate)for v,f in layers))
                sample=lateral_width(lid,z,rate).round(4).tolist()
                angleset[str(int(theta))]=dict(zip(METRICS,sample))
            records[side][key]=angleset
    return records
