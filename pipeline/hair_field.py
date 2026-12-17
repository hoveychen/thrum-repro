"""Transfer measured strand direction and local relief from independent hair observations."""
import numpy as np
import cv2
from raster import read, raster
from hair_volume import rotate
from multifit import depth_axis, depth_scale

SIZE=1024


def gaussian(x, s):
    return cv2.GaussianBlur(x,(0,0),s)


def sheet_view(path,i):
    """Take colour directly from the turnaround, even on a map-free run."""
    sheet=read(path/'views.png')
    h,w=np.array(sheet.shape[:2])//2
    y,x=divmod(i,2)
    return cv2.resize(sheet[y*h:(y+1)*h,x*w:(x+1)*w],(SIZE,SIZE),interpolation=cv2.INTER_AREA)


def tensor(normal, image, mask):
    """Dominant unoriented tangent as a doubled-angle field with confidence."""
    channels = np.dstack((normal/255.,image/205.)).astype('f')
    channels = gaussian(channels,.79)
    gx = cv2.Sobel(channels,cv2.CV_32F,1,0,ksize=3)
    gy = cv2.Sobel(channels,cv2.CV_32F,0,1,ksize=3)
    xx,xy,yy = [gaussian((a*b).sum(2)*mask,2.4) for a,b in [(gx,gx),(gx,gy),(gy,gy)]]
    return np.stack((yy-xx, -2*xy),axis=-1)/(xx+yy+.003)[...,None]


def bounds(mask):
    y,x = np.where(mask)
    return np.percentile(np.c_[x,y],[.38,99.62],axis=0)


def register_silhouette(exposed,target,pivot,scale,offset,k):
    """Fit a fixed view with translation and two scales, without reflection.

    An isolated tip can change a bounding box substantially. Optimize the
    overlap of the visible areas at two blur radii. Keep a weak preference
    for square pixels and a camera close to the initial frontal width.
    """
    from scipy.optimize import minimize
    size=260
    q=size/exposed.shape[1]
    def reduce(x):
        return cv2.resize(x.astype('f'),(size,size),interpolation=cv2.INTER_AREA)
    a,b=reduce(exposed),reduce(target)
    center=np.full(2,(size-1)/2)
    initial=(offset+pivot[:2]*scale*[1.,-1.])*q-.5
    total=a.sum(dtype=float)
    fixed=b.sum(dtype=float)
    def unpack(x):
        return scale*np.exp(x[:2]),initial+x[2:]*(size*.1)
    def objective(x):
        s,p=unpack(x)
        ratio=s/k
        mat=np.c_[np.diag(ratio),p-center*ratio]
        transformed=cv2.warpAffine(source,mat,(size,size),flags=cv2.INTER_LINEAR)
        hit=(transformed*mask).sum(dtype=float)
        dice=2.*hit/(total*ratio.prod()+fixed)
        return (1.-dice+.70*np.log(s[0]/s[1])**2+
                .32*(x[0]**2+x[1]**2)+.012*x[2:]@x[2:])
    x=np.zeros(4)
    limits=[(-.20,.20),(-.24,.24),(-.82,.82),(-1.3,1.3)]
    for sigma in (4.8,1.3):
        source=gaussian(a,sigma)
        mask=gaussian(b,sigma)
        fit=minimize(objective,x,method='Powell',bounds=limits,
                     options=dict(xtol=.002,ftol=.00005,maxiter=13))
        if np.isfinite(fit.x).all() and objective(fit.x)<objective(x):x=fit.x
    new,p=unpack(x)
    updated=(p+.5)/q-pivot[:2]*[1.,-1.]*new
    def iou(x):
        s,p=unpack(x)
        mapped=cv2.warpAffine(a,np.c_[np.diag(s/k),p-center*(s/k)],(size,size))
        return round(float(np.minimum(mapped,b).sum()/np.maximum(mapped,b).sum()),4)
    return new,updated,[iou(np.zeros(4)),iou(x)]


class View:
    def __init__(self, path, key, i, v, f, origin, perception=True,head=None):
        self.i = i
        self.origin = origin
        def tile(suffix):
            return cv2.resize(read(path/(key+suffix+'.png')),(SIZE,SIZE),interpolation=cv2.INTER_AREA)
        # Use the same RGB-only registration in both arms of an ablation.
        # The compressed Studio inputs can suppress the narrowest flyaways.
        rgb = tile('') if perception else sheet_view(path,i)
        mask = rgb.mean(-1)<194
        if not .015<mask.mean()<.78:
            raise ValueError('Check the hair map coverage for '+key)
        target = bounds(mask)
        local = rotate(v-origin,i)
        pivot = (local.max(0)+local.min(0))*.5
        raw = (local-pivot)*[2.62,-2.62,1]+[SIZE/2,SIZE/2,0]
        hit,_,z = raster(raw,f,SIZE)
        exposed=hit>=0
        if head is not None:
            face=rotate(head.v-origin,i)
            skin=(face-pivot)*[2.62,-2.62,1]+[SIZE/2,SIZE/2,0]
            depth=raster(skin,head.tri,SIZE)[2]
            # The nape is visible through the hole in an isolated scan.
            # Restore the actual head before fitting the camera scale.
            exposed&=z>depth-.1
            if i==0:exposed&=z+pivot[2]>-.70*head.ipd
        if exposed.sum()<1200:raise ValueError('Insufficient exposed hair in '+key)
        base = (bounds(exposed)-SIZE/2)/2.62
        self.scale = np.ptp(target,axis=0)/np.ptp(base,axis=0)
        if head is not None:
            # A clipped tip or an invented bottom lock should not stretch
            # the entire field. Prefer isotropic calibration when in doubt.
            self.scale[1]=np.clip(self.scale[1],.92*self.scale[0],1.09*self.scale[0])
        self.offset = target.mean(0)-(base.mean(0)+pivot[:2]*[1,-1])*self.scale
        scores=None
        if head is not None:
            self.scale,self.offset,scores=register_silhouette(exposed,mask,pivot,self.scale,self.offset,2.62)
        xy = local[:,:2]*[1,-1]*self.scale+self.offset
        hit,_,z = raster(np.c_[xy,local[:,2]],f,SIZE)
        # Compare only the hair visible in both views. The back of the
        # coiffure can show through the empty face in the geometry pass.
        visible=mask & (hit>=0) & (z > -25)
        if head is not None:
            face_xy=face[:,:2]*[1,-1]*self.scale+self.offset
            skin_z=raster(np.c_[face_xy,face[:,2]],head.tri,SIZE)[2]
            visible&=z>skin_z-.1
        if visible.sum()<500:raise ValueError('Insufficient common hair area in '+key)
        self.mask=mask
        self.z=z
        self.color=rgb
        self.reliable=gaussian(visible.astype('f'),2.1)
        self.stats=dict(projectionScale=self.scale.round(5).tolist(),offsetPx=self.offset.round(3).tolist(),
                        commonPixels=int(visible.sum()))
        if scores is not None:self.stats['calibrationIoU']=scores
        from hair_orientation import maps_field
        normal=depth=None
        if perception:
            normal=tile('-normal')
            depth=tile('-depth')
            shared=visible&(normal.max(-1)>105)&(depth.min(-1)<210)
            sub=np.zeros_like(shared)
            sub[::4,::4]=True
            train,test=shared&sub,shared&~sub
            estimate=depth_axis(depth)
            confidence=0.
            error=None
            if train.sum()>=100 and test.sum():
                a,b,confidence=depth_scale(estimate[train],z[train])
                if a>0:error=round(float(np.median(abs(estimate[test]*a+b-z[test]))),3)
            self.stats.update(medianDepthResidualMm=error,depthWeight=round(float(confidence),4),
                              mapCoverage=round(float(shared.sum()/visible.sum()),4))
        self.orientation=maps_field(rgb,mask,normal,depth)

    def xy(self,p):
        local = rotate(p-self.origin,self.i)
        coords = local[...,:2]*[1,-1]*self.scale+self.offset
        return coords,local[...,2]
