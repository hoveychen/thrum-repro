"""Calibrated orthographic guides in physical coordinates relative to the eyes."""
import json
import numpy as np
from capture_set import BASE_ANGLES as ANGLES, CAMERAS, digest


def bounds(fit):
    raw=np.fromfile(fit.cache/'v.bin','f').reshape(-1,3)
    v=(raw[:,[2,1,0]]*[-1.,1.,1.]-[(fit.s0[0]-1024)/1860,(1954-fit.s0[1])/1860,fit.zs])*1860/fit.ss
    return np.array([v.min(0),v.max(0)])


def framing(fit):
    """Infer earlier guides from their silhouettes, fit new views from the sculpt.

    Use a single world scale for the orbit. Capture may predate the sidecar,
    in which case projected extrema in front and both profile guides recover
    its scale and centre. A change to an artist recipe cannot rescale images.
    """
    if hasattr(fit,'guideFrame'):return fit.guideFrame
    folder=fit.d/'scan'
    path=folder/'cameras.json'
    if path.exists():
        rec=json.loads(path.read_text())
        if rec.get('version')!=1:raise ValueError('Unknown camera file '+str(path))
        scale=fit.cfg.get('pupilSpanMm',62.5)/rec['pupilSpanMm']
        # Origins are relative to the corneal plane in use at calibration.
        origin=np.asarray(rec['originMm'])-[0.,0.,(fit.cfg.get('eyeDepthMm',0.)-rec.get('eyeDepthMm',0.))/scale]
        return float(rec['widthMm']*.01*scale),origin*(.01*scale)
    lo,hi=bounds(fit)
    span=hi-lo
    # Keep the crown inside the guide and allow a visible slice of neck.
    # An unusually long bust should not make the face smaller.
    center=np.array([0.,-.201,.5*(lo[2]+hi[2])])
    width=np.ceil(100*max(2.12,2*(hi[1]-center[1])/.924,1.17*max(span[0],span[2])))/100
    guides=[folder/f'target-{key}.jpg' for key in ('face','west','east')]
    if all(p.is_file() for p in guides):
        import cv2
        scales=[];middle=[];tops=[]
        for i,p in enumerate(guides):
            im=cv2.imread(str(p))
            h,w=im.shape[:2]
            mask=(im.min(2)<194).astype('uint8')
            _,_,stat,_=cv2.connectedComponentsWithStats(mask)
            if len(stat)<2:continue
            u,v,s,t,_=stat[1+np.argmax(stat[1:,4])]
            if s<w*.22 or u<1 or u+s>=w-1:continue
            axis=0 if i==0 else 2
            scales.append(w*span[axis]/s)
            if v>1:tops.append(.5-v/h)
            if i:middle.append((1 if i==1 else -1)*((u+.5*s)/w-.5))
        if not scales or np.ptp(scales)>.045:
            raise ValueError(f'Cannot recover a consistent camera from {folder}. Supply the original cameras.json.')
        width=round(float(np.median(scales)),2)
        if tops:center[1]=round(float(hi[1]-np.median(tops)*width),3)
        if middle:center[2]=round(float(.5*(lo[2]+hi[2])+np.mean(middle)*width),4)
    fit.guideFrame=(width,center)
    return fit.guideFrame


def camera_matrix(fit,angle,size=2048):
    a=np.deg2rad(angle)
    r=np.array([[np.cos(a),0,-np.sin(a)],[0,1,0],[np.sin(a),0,np.cos(a)]])
    width,offset=framing(fit)
    origin=offset+[0.,fit.eye_y,fit.eye_z]
    return r,origin,size/width


def save_cameras(fit,method):
    """Record the guide camera in mm so a new template can replay the capture."""
    width,offset=framing(fit)
    folder=fit.d/'scan'
    records={}
    for key,(yaw,pitch) in CAMERAS.items():
        path=folder/f'target-{key}.jpg'
        if not path.is_file():continue
        R,_,scale=camera_matrix(fit,yaw)
        a=np.deg2rad(pitch)
        R=np.array([[1.,0.,0.],[0.,np.cos(a),-np.sin(a)],[0.,np.sin(a),np.cos(a)]])@R
        records[key]=dict(guide=path.name,sha256=digest(path),yaw=yaw,pitch=pitch,
                          rotation=R.round(12).tolist(),pxPerMm=scale/100.)
    file=folder/'cameras.json'
    record=dict(version=1,method=method,originMm=np.round(offset*100,6).tolist(),widthMm=round(width*100.,6),
                pupilSpanMm=fit.cfg.get('pupilSpanMm',62.5),size=2048,views=records)
    if fit.cfg.get('eyeDepthMm'):record['eyeDepthMm']=fit.cfg['eyeDepthMm']
    file.with_suffix('.tmp').write_text(json.dumps(record,indent=2)+'\n')
    file.with_suffix('.tmp').replace(file)
    return record


def project(v,camera,size=2048):
    r,origin,scale=camera
    return (v-origin)@r.T*[scale,-scale,1]+[size*.5-.5,size*.5-.5,0]
