"""One calibrated projection for the reference crop and the real-time camera."""
from pathlib import Path
import cv2,numpy as np
from fit_capture import calibration
from cameras import project
from raster import read

def registration(fit,key,camera='front'):
    """Orthographic basis in the viewer's unposed, eye-centred frame.
    M converts reference pixel positions to horizontal/vertical model mm.
    """
    pose=fit.studies[key]
    if pose.get('prior'):return None
    base=np.array([0,fit.eye_y,fit.eye_z])
    if camera=='front':
        return fit.d/pose['source'],np.eye(3),np.array(pose['matrix'])
    if camera=='oblique':camera='obliqueLeft'
    if camera=='profile':camera='west'
    R,origin,scale=calibration(fit,camera)
    mm=100/scale
    A=np.diag([mm,-mm])
    B=-np.array([1023.5,1023.5])@A
    if key=='neutral':
        file=fit.d/'scan'/(camera+'.png')
        from multifit import Observation
        basis=Observation(fit,camera)
        B-=basis.shift*[1.,-1.]/basis.px
    elif camera=='obliqueLeft':
        file=fit.d/'performance'/(key+'-oblique.png')
        if not file.exists() or 'obliqueMatrix' not in pose:return
        M=np.array(pose['obliqueMatrix'])
        A=M[:2];B=M[2]
    elif camera=='west':
        file=fit.d/'performance'/(key+'-profile.png')
        if not file.exists():return
        explicit=fit.identity['profiles'].get(key,{})
        B[1]-=explicit.get('shiftYmm',0.)
        B[0]+=explicit.get('shiftZmm',0.)
    else:return
    B-=((base-origin)@R.T)[:2]*100.
    return file,R,np.vstack((A,B))

def setup(fit,k,view,width,height,camera='front'):
    cal=registration(fit,k,camera)
    if cal is None:return
    file,R,M=cal
    if view=='mouth' and camera=='front':
        M=np.array(fit.studies[k].get('mouthMatrix',M))
    if view=='mouth' and camera=='profile':
        # The local crop is registered to the lips. For the whole-face
        # comparison retain registration against the forehead and bridge.
        from returns import features,contour_y
        data=features(fit,k)
        if data:
            M=M.copy()
            prior=fit.identity['profiles'].get(k,{}).get('shiftYmm',0.)
            M[2,1]+=prior-contour_y(fit,k,data)
    mouth=fit.studies[k]['mouth']
    ax=.5*(mouth['left']+mouth['right'])
    ay=np.mean(np.array(mouth['lips'])[1:3,20])+.8
    centers={'mouth':[ax,ay,6.-16.*abs(R[2,0])],'face':[0,-12,-12.-43.*abs(R[2,0])],
             'eyes':[0,-5,2.],'head':[0,-13,-57],'chin':[ax,ay,-22.],'neck':[0,-106.,-58.],
             'forehead':[0,49,-18.]}
    target=centers[view]
    span={'face':193.+35.*abs(R[2,0]),'mouth':90.,'eyes':140.,'head':256.,'chin':150.,'neck':193.,'forehead':112.}[view]
    s=width/span
    matrix=M.T*np.array([[s],[-s]])
    matrix[:,2]+=[width/2,height/2]-(R@target)[:2]*[s,-s]
    return file,matrix,target,R,s

def crop(fit,k,view,width,height,camera='front'):
    params=setup(fit,k,view,width,height,camera)
    if params is None:return
    file,matrix,target,R,s=params
    # The portrait can end above the sternum. Extending an edge pixel to
    # the bottom creates fake vertical fold evidence in the comparison.
    photo=read(file)
    im=cv2.warpAffine(photo,matrix,(width,height),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    bounds=cv2.warpAffine(np.ones(photo.shape[:2],'B'),matrix,(width,height),flags=cv2.INTER_NEAREST)
    if np.any(bounds==0):
        y,x=np.where(bounds==0)
        im[y,x]=np.array([49,55,59])+(((x+y)%11)<2)[:,None]*11
    return im,target,s,R

