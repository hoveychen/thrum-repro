"""Calibrate the corneal position and temporal aperture from profile studies.

The lash line is also blue in some masks. Reject the unsupported upper
stroke by requiring a contiguous band inside the frontal eyelid interval.
Registration error and the thickness of the wet rim limit precision.
"""
import numpy as np
from base import ramp,triangles
from raster import read,raster

def measure(fit,side):
    from virtual_camera import registration
    cam='west' if side=='Left' else 'east'
    path=fit.d/'scan'/(cam+'-mask.png')
    if not path.is_file():return
    file,R,M=registration(fit,'neutral',cam)
    mask=read(path)
    y,x=np.where((mask[:,:,2]>129)&(mask[:,:,0]<110))
    if len(x)<100:return
    q=np.c_[x,y]@M[:2]+M[2]
    z=q[:,0]*R[0,2];v=q[:,1]
    accept=(v>-6.7)&(v<4.2)&(abs(z)<16)
    z=z[accept];v=v[accept]
    if len(z)<180:return
    rows=[]
    for level in np.arange(-6.,4.1,.5):
        row=z[abs(v-level)<.28]
        if len(row)<5:continue
        far,near=np.percentile(row,[1.5,98.5])
        rows.append((level,near,far))
    if len(rows)<8:return
    y,near,far=np.array(rows).T
    middle=(y> -2.8)&(y<.66)
    if middle.sum()<4:return
    apex=np.median(near[middle]+y[middle]**2/16.)
    length=np.clip(np.minimum(near,apex+.12)-far,0.,10.4)
    area=.5*length.sum()
    if not 8.<area<85 or abs(apex)>6.:return
    return dict(camera=cam,mm2=float(area),apex=float(apex),
                width=float(np.quantile(length,.88)),samples=len(rows))

def sweep(v,travel):
    # Slide the temporal pad diagonally, preserving the order of its
    # folds. A radial clamp creates a second fold on the tarsal plate.
    x,y,z=v.T
    where=ramp(5.58,11.4,x)*ramp(24.6,15.92,x)*ramp(-5.,5.2,z)*ramp(12.4,3.8,abs(y))
    delta=travel*where
    roll=.403+.284*ramp(12.4,6.65,x)
    return np.c_[x+roll*delta,y,z-delta]

def exposure(v,t,r,angle=90):
    # Project the final head surface against the same polar cap used
    # for the cornea. Near and far lid margins can both occlude it.
    a=np.deg2rad(angle)
    cs,sn=np.cos(a),np.sin(a)
    M=np.array([[cs,0.,-sn],[0.,1.,0.],[sn,0.,cs]])
    size=366
    px=10.
    def project(p):
        return p@M.T*[px,-px,1.]+[size/2,size/2,0.]
    x=np.arange(size)/px-size/(2*px)
    y=x[::-1]+1./px
    depth=np.sqrt(np.clip(r**2-x[None,:]**2-y[:,None]**2,0.,r*r))
    if abs(angle)==90:
        # Project the corneal cap in cross-section. Its forward bulge
        # at a given lateral angle is the same at each inclination.
        z=np.linspace(-r,r,450)
        z0=np.interp(-x,z+1.25*ramp(.842,1.,z/r),z)
        depth=np.sqrt(np.maximum(0.,r*r-z0[None,:]**2-y[:,None]**2))
    q,_,face=raster(project(v),t,size)
    use=(face<depth)&(depth>0.)
    return np.sum(use)/(px*px)



def profile_fit(fit):
    samples=[measure(fit,k) for k in ('Right','Left')]
    apex=[];area=[]
    for i,(center,r,_) in enumerate(fit.eyes[::-1]):
        row=samples[i]
        if not row:
            area.append(0.)
            apex.append(0.)
            continue
        eye=(center[2]-fit.eye_z+r[0])*100.+1.25
        # The anterior edge of the segmented wedge is a lower bound
        # on the position of the apex, which is optically transparent.
        apex.append(np.clip((row['apex']+.21-eye)*.76,-1.62,.49))
        area.append(row['mm2'])
    if min(area)>0:
        apex=.58*np.asarray(apex)+.42*np.mean(apex)
    return apex,area

def move_socket(fit,center,shift):
    if abs(shift)<.00001:return
    # Carry the orbital pad with the eye. The reference-camera origin
    # remains unchanged for measured lip, ear and chin coordinates.
    for v in (fit.v,fit.camera_cage):
        x,y,z=((v-center)*100.).T
        w=ramp(31.,14.5,abs(x))*ramp(23.,10.,abs(y))*ramp(-12.,3.,z)
        v[:,2]+=w*shift*.01

def adapt(fit,mesh):
    """Fit the exposed area in each lateral camera, preserving the blink."""
    from character_fit import value
    import json
    areas=value(fit,'eyes.profileOpening')
    if areas is None:return
    report={}
    for i,(c,r,_) in enumerate(fit.eyes):
        sign=np.sign(c[0])
        side='Left' if sign>0 else 'Right'
        scale=np.array([100.*sign,100.,100.])
        v=(mesh.v-c)*scale
        t=triangles(mesh.f)
        t=t[(np.abs(v[t])<[32.,25.,44.]).all(2).all(1)]
        radius=r[0]*100.
        initial=exposure(v,t,radius)
        if not areas[1-i]:continue
        # Use the thin outer part of the mask as a soft goal. A binary
        # region cannot separate every lash from the wet margin.
        target=float(areas[1-i])*.82
        travel=0.
        for _ in range(3):
            visible=exposure(sweep(v,travel),t,radius)
            dx=.52
            step=(exposure(sweep(v,travel+dx),t,radius)-visible)/dx
            if step<=.28:break
            # Keep the displacement below the temporal thickness reserve.
            # Older, narrower apertures need less lateral travel.
            limit=np.clip(.115*radius+.038*target,2.,3.27)
            travel=float(np.clip(travel+(target-visible)/step,-.67,limit))
        posed=sweep(v,travel)
        off=(posed-v)/scale
        mesh.v+=off
        mesh.shapes['eyeBlink'+side]-=off
        report[side]=dict(guideAreaMm2=areas[1-i],beforeAreaMm2=initial,
                          finalAreaMm2=exposure(posed,t,radius),travelMm=travel)
    if report:
        (fit.cache/'socket-profile.json').write_text(json.dumps(report,indent=2))

