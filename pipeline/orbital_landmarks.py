"""Track compact pigmentation that survives multiple expression captures.

Pigment is an attachment to the moving surface, not a fold. A point seen
only once is weak evidence: shadows, highlights and lashes all move. Fit
anchors from recurring local contrast and protect them in the wrinkle bake.
All positions and filter sizes use the fitted head's local millimetres.
"""
import numpy as np
import cv2
from base import triangles,ramp
from raster import read,raster,sample,interp


def detect(photo,matrix):
    """Dark points with a closed perimeter, a narrow core and local support."""
    M=np.asarray(matrix)
    pitch=9.
    y,x=np.mgrid[-1:31:1/pitch,-65:65:1/pitch]
    grid=np.stack((x,-y),axis=2)
    uv=(grid-M[2])@np.linalg.inv(M[:2])
    image=sample(cv2.cvtColor(photo,cv2.COLOR_RGB2GRAY),uv,cv2.INTER_CUBIC).astype('f')
    soft=cv2.GaussianBlur(image,(0,0),.145*pitch)
    local=cv2.GaussianBlur(image,(0,0),1.26*pitch)
    relief=local-soft
    threshold=15.+.031*local
    n,labels,stat,centres=cv2.connectedComponentsWithStats((relief>threshold).astype('B'))
    found=[]
    r=np.arange(20)*np.pi*.1
    circle=np.c_[np.cos(r),np.sin(r)]
    for i,(l,t,w,h,area) in enumerate(stat[1:],1):
        if not (.30<area/pitch**2<6.4 and .46<w/h<2.32 and area>.38*w*h):continue
        row,col=np.where(labels[t:t+h,l:l+w]==i)
        yy,xx=row+t,col+l
        contrast=np.percentile(relief[yy,xx],88)
        if contrast<30.:continue
        weights=np.maximum(1.,relief[yy,xx]-13.)
        points=np.c_[xx,yy]
        center=np.average(points,0,weights)
        xy=np.average(grid[yy,xx],0,weights)
        if not (12.<abs(xy[0])<57. and -27.<xy[1]<-6.):continue
        eig=np.linalg.eigvalsh(np.cov(points.T,aweights=weights))
        if eig[0]<.23*eig[1]:continue
        radius=np.sqrt(area/np.pi)
        # Reject the bright-edged side of a longer dark line.
        rim=sample(soft,center+circle*(radius*1.41+2.6))
        core=float(sample(soft,center[None])[0])
        if np.percentile(rim,15)-core<23.:continue
        found.append(dict(xy=xy.tolist(),radius=float(radius/pitch),contrast=float(contrast)))
    return sorted(found,key=lambda v:-v['contrast'])[:36]


def observations(fit,keys):
    if hasattr(fit,'pigment_features') and all(k in fit.pigment_features for k in keys):
        return fit.pigment_features
    features={}
    for k in keys:
        src=fit.studies[k]
        features[k]=detect(read(fit.d/src['source']),src['matrix'])
    fit.pigment_features=features
    return features


POSES=('neutral','closedSmile','gentle','full','laugh','stretch','compress','anger','surprise','blink')


def projected(v,f,xy):
    # A one-pixel orthographic raster recovers an exact subpixel barycentric
    # location, without snapping the pigment to a nearby cage vertex.
    hit,w,z=raster(v-[*xy,0.],f,1)
    if hit[0,0]<0 or z[0,0]<-32.:return None
    b=w[0,0]
    return f[hit[0,0]],np.array([1.-sum(b),*b])


def tracks(fit,mesh):
    from articulation import pose_weights,normalised
    from scipy.optimize import linear_sum_assignment
    bank=pose_weights()
    keys=[k for k in POSES if k in bank and k in fit.studies]
    data=observations(fit,keys)
    face=triangles(mesh.f)
    base=normalised(fit,mesh.v)
    marks=[]
    for seed in data.get('neutral',[]):
        if seed['xy'][1]>-8.:continue
        point=projected(base,face,seed['xy'])
        if point is None:continue
        i,b=point
        marks.append(dict(ids=i.tolist(),weights=b.tolist(),radius=seed['radius'],
                     contrast=seed['contrast'],positions={'neutral':seed['xy']},estimates={}))
    if not marks:return []
    for k in keys:
        if k=='neutral' or not data[k]:continue
        w=bank[k]
        v=base+sum(d*(100*w[j]) for j,d in mesh.shapes.items() if w.get(j))
        guess=np.array([p['weights']@v[p['ids'],:2] for p in marks])
        stage=np.array([p['xy'] for p in data[k]])
        actual=np.array([p['positions']['neutral'] for p in marks])
        dr=np.log(np.array([p['radius'] for p in data[k]])/
                  np.array([p['radius'] for p in marks])[:,None])
        dc=np.log(np.array([p['contrast'] for p in data[k]])/
                  np.array([p['contrast'] for p in marks])[:,None])
        delta=stage[None]-actual[:,None]
        err=stage[None]-guess[:,None]
        gap=np.linalg.norm(err,axis=2)
        score=gap**2+12*dr**2+8*dc**2+.23*delta[:,:,0]**2+.12*delta[:,:,1]**2
        for i,j in zip(*linear_sum_assignment(score)):
            if (score[i,j]>29. or abs(dr[i,j])>.48 or abs(dc[i,j])>.49 or
                abs(delta[i,j,0])>4.5 or abs(delta[i,j,1])>8.):continue
            # Repeated, nearly identical freckles are ambiguous.
            if (np.delete(score[i],j)<score[i,j]+1.25).any():continue
            marks[i]['positions'][k]=stage[j].tolist()
            marks[i]['estimates'][k]=guess[i].tolist()
    return [p for p in marks if len(p['positions'])>=min(len(keys),5)]


def pigment(fit,key,xy):
    """Exclude pigment from expression residuals, keeping the base untouched."""
    gate=np.zeros(len(xy))
    for p in getattr(fit,'pigment_tracks',()):
        t=p['positions'].get(key,p['positions']['neutral'])
        radius=p['radius']
        distance=np.linalg.norm(xy[:,:2]-t,axis=1)
        gate=np.maximum(gate,ramp(.79+radius*2.15,radius*1.04,distance))
    return gate

