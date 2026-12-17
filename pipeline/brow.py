"""Track the brow against each registered action and preserve its lower edge.

The master aperture constraints attenuate deformation near the mobile lid.
Solve the remaining actor-specific lift on the final skin, using the whole
strip of brow hairs as the feature rather than just the upper landmarks.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import ramp
from raster import read
from observations import BROW

LOW=[46,53,52,65,55,285,295,282,283,276]
PITCH=6.
ORIGIN=[420,270]
SCALE=np.array([PITCH,-PITCH])

def photograph(fit,key):
    s=fit.studies[key]
    p=s['landmarks']
    src=cv2.cvtColor(read(fit.d/s['source']),cv2.COLOR_RGB2GRAY)
    M=np.asarray(s['matrix']).T*SCALE[:,None]
    M[:,2]+=ORIGIN
    img=cv2.warpAffine(src,M,(840,368),flags=cv2.INTER_CUBIC)
    img=np.log(img.astype('f')+32.)
    # Contrast normalisation keeps the pose lighting out of the match.
    return cv2.GaussianBlur(img,(0,0),1.69)-cv2.GaussianBlur(img,(0,0),22.),.5*(p[BROW]+p[LOW])


def track(rest,current):
    img,p=rest
    action,q=current
    delta=q-p
    shifted=[]
    for basis,estimate in zip(p,delta):
        x,y=np.rint(ORIGIN+basis*SCALE).astype(int)
        rx,ry=np.rint(estimate*SCALE).astype(int)
        w,h=37,28
        m=25
        patch=img[y-h:y+h,x-w:x+w]
        j=y+ry
        i=x+rx
        box=action[j-h-m:j+h+m,i-w-m:i+w+m]
        if box.shape!=(2*(h+m),2*(w+m)) or patch.shape!=(2*h,2*w):
            shifted.append([*estimate,0.])
            continue
        score=cv2.matchTemplate(box,patch,cv2.TM_CCOEFF_NORMED)
        gy,gx=np.mgrid[-m:m+1,-m:m+1]
        a,b=np.unravel_index((score-.000056*(gx*gx+gy*gy)).argmax(),score.shape)
        weight=ramp(.31,.82,score[a,b])
        shift=(np.array([rx,ry])+[b-m,a-m])/SCALE
        shifted.append([*(estimate+(shift-estimate)*weight*[.69,.86]),score[a,b]])
    return np.array(shifted)


def fit_brow(fit,mesh):
    import json
    from articulation import pose_weights
    source=photograph(fit,'neutral')
    x,y,z=((mesh.v-[0,fit.eye_y,fit.eye_z])*100).T
    # The moving upper eyelid may overlap the lower brow in projection.
    # Preserve the contact constraint on the entire tarsal rim in every
    # expression, including a one-sided blink combined with brow lift.
    from palpebral import chart
    clearance=np.ones(len(x))
    for center,_,ring in fit.eyes:
        rows=chart(mesh,ring,center,0)
        clearance[rows]=ramp(6.,16.,np.arange(len(rows)))[:,None]
    p=source[1]
    result={}
    for key in ('surprise','stretch','anger','compress','laugh','full','gentle','closedSmile'):
        channel='__'+key
        if key not in fit.studies or channel not in mesh.shapes:continue
        w=pose_weights()[key]
        if w.get(channel,0.)<.6:continue
        action=track(source,photograph(fit,key))
        present=sum(a*mesh.shapes[k] for k,a in w.items() if k in mesh.shapes)*100.
        correction=np.zeros_like(present)
        for sign,ix in ((-1,np.arange(4,-1,-1)),(1,np.arange(5,10))):
            t=x*sign
            samples=p[ix,0]*sign
            goals=gaussian_filter1d(action[ix,:2],.59,axis=0)
            dx,dy=(np.interp(t,samples,k) for k in goals.T)
            ay=np.interp(t,samples,p[ix,1])
            # Move the inferior fibres with the crest. Stop before the
            # tarsal margin and release gradually above the frontal ridge.
            hood=ramp(5.5,np.maximum(10.6,ay-3.1),y)
            band=clearance*hood*ramp(18.,4.,y-ay)*ramp(-30.,-9.,z)
            band*=ramp(2.,12.,t)*ramp(62.,49.,t)
            correction[:,1]+=.91*band*np.clip(dy-present[:,1],-2.34,4.26)
            correction[:,0]+=.56*band*np.clip(dx-present[:,0],-2.12,2.12)
        mesh.shapes[channel]+=correction*(.01/w[channel])
        result[key]=dict(target=np.round(action,3).tolist(),
                         peakMm=round(float(abs(correction[:,1]).max()),4))
    (fit.cache/'brow-motion.json').write_text(json.dumps(result,indent=2))

