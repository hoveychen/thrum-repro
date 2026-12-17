"""Calibrate normal-field axes independently of physical camera extrinsics.

A conditioned image may be pixel-aligned yet encode a slightly different
axis convention. Estimate a single yaw from the initial upper vault, test
on separate facial patches and then freeze it. Never steer a withheld camera.
"""
import numpy as np


def rotate(v, degrees):
    if not degrees:
        return v
    t=np.deg2rad(degrees)
    c,s=np.cos(t),np.sin(t)
    return v@np.array([[c,0,-s],[0,1,0],[s,0,c]],dtype=v.dtype)


def calibrated(fit,key,field):
    """Apply the sign test and frozen vault correction in camera space."""
    if not fit.identity:
        return field
    report=fit.identity['registration']
    sign=report['final'].get(key,{}).get('normalSign',[1,1,1])
    degrees=report['initial'].get(key,{}).get('normalCalibration',{}).get('degrees',0.)
    return rotate(field*np.asarray(sign,dtype=field.dtype),degrees)


def angular(a,b):
    return np.rad2deg(np.arccos(np.clip((a*b).sum(-1),-1.,1.)))


def estimate(raw,reference,position):
    x,y,z=position.T
    valid=(reference[:,2]>.54)&(raw[:,2]>.34)
    # Restrict to broad cranial surfaces, far from ears and the orbital rim.
    top=valid&(y>32)&(y<80)&(abs(x)<66)
    if top.sum()<64:
        return {'degrees':0.,'samples':int(top.sum())}
    def yaw(v):
        return np.arctan2(v[top,0],v[top,2])
    error=np.rad2deg(yaw(reference)-yaw(raw))
    median=float(np.median(error))
    drift=float(np.median(abs(error-median)))
    trial=float(np.clip(median,-10.,10.))
    before=angular(raw,reference)
    after=angular(rotate(raw,trial),reference)
    # Repeated samples within one area should not dominate the vote.
    scope=valid&(abs(x)<65)&(z>-74.)
    tests={'brow':(y>=2)&(y<27),'midface':(y>=-48)&(y<2),
           'jaw':(y>=-100)&(y<-48)}
    metrics={}
    for key,mask in tests.items():
        use=scope&mask
        if use.sum()<36:continue
        metrics[key]=[round(float(np.median(v[use])),4) for v in (before,after)]
    gains=np.array([a-b for a,b in metrics.values()])
    accept=(len(gains)>=2 and drift<12 and (gains>.15).sum()>=2
            and np.mean(np.clip(gains,-6.,6.))>.35 and min(gains)>-2.8)
    return dict(degrees=round(trial,5) if accept else 0.,estimate=round(median,5),
                mad=round(drift,4),samples=int(len(error)),testDegrees=metrics)

