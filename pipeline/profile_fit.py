"""Constrain the lower lip with a paired, seam-relative profile measurement."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from cameras import camera_matrix,project
from base import ramp,subset,catmull
from PIL import Image

def lip_reference(fit,distance):
    # A side study can place the mouth a few mm above/below the front.
    # Measure changes *from the lip contact*, leaving the actual contact fixed.
    cam=camera_matrix(fit,90)
    scale=cam[2]/100
    y0=project(fit.v[[474]],cam)[0,1]
    result=[]
    for view in ('west','east'):
        file=fit.d/'scan'/(view+'.png')
        if not file.exists():return
        with Image.open(file) as im:
            if im.size!=(2048,2048):return
            top=int(y0-10*scale)
            band=np.asarray(im.crop((0,top,2048,int(y0+28*scale))).convert('RGB')).astype('int16')
        if view=='east':band=band[:,::-1]
        ok=(np.ptp(band,axis=2)>17)&(band.min(axis=2)<209)
        ok=ok[:,:-4]&ok[:,2:-2]&ok[:,4:]
        contour=(1023.5-ok.argmax(axis=1))/scale
        q=np.arange(-7.,24.01,.125)
        z=np.interp(q*scale+y0-top,np.arange(len(contour)),gaussian_filter1d(contour,.27*scale))
        dips=np.where((abs(q)<5.4)&(z<np.roll(z,1))&(z<=np.roll(z,-1)))[0]
        if not len(dips):return
        i=dips[np.argmin(z[dips])]
        shape=np.interp(distance+q[i],q,z)-z[i]
        # An open mouth, a beard silhouette, or a clipped reference should
        # leave the original sculpt in control.
        if not .6<shape[distance<10].max()<6 or np.max(abs(np.diff(shape)))>2.65:return
        result.append(shape)
    if np.max(abs(result[0]-result[1]))>2.75:return
    return np.mean(result,axis=0)

def lip_contour(fit,islands):
    """Solve a small, bounded change of the HM08 lip rings in millimetres."""
    rows=np.arange(0.,18.1,.5)
    guide=lip_reference(fit,rows)
    if guide is None:return
    f,ft,tag=islands
    ids,_,quad,_=subset(f,ft,tag==0)
    S,faces=catmull(len(ids),quad)
    p=(fit.v[ids]-fit.v[474])*[100,-100,100]
    x,y,z=p.T
    # Taper before the corners, inner oral wall, teeth and chin. Ring heights
    # come from the fitted subject, independent of the image frame.
    axis=np.array([0,1.35,3.55,6.8,11.,15.2,21.])
    controls=np.array([np.interp(y,axis,d) for d in np.eye(7)[1:-1]]).T
    skin=ramp(24.,4.,abs(x))*ramp(-6.,-1.,z+np.maximum(0,y-6)*.49)
    controls*=skin[:,None]
    # Also slide the two rings either side of the border. This can round
    # a full lip under the chin without changing the upper lip or the bite.
    under=skin*ramp(6.6,11.3,y)*ramp(20.,15.4,y)
    basis=np.c_[under*ramp(15.8,11.,y),under*ramp(11,15.8,y)]
    surface=S@np.column_stack((p,controls,basis))
    # Every screen-space extremum of a triangle at fixed height lies on an
    # edge. Evaluate these bounds exactly, including the subdivided lip seal.
    a,b=faces.ravel(),np.roll(faces,-1,1).ravel()
    mask=(surface[a,1]<surface[b,1])&(surface[a,1]<22)&(surface[b,1]>-2)&(surface[a,2]>-25)
    # Candidate segments include both the seal and the chin-side fold.
    a,b=np.unique(np.sort(np.stack((a[mask],b[mask]),1),axis=1),axis=0).T
    l,r=surface[a],surface[b]
    def outline(controls,levels):
        yl=l[:,1]+l[:,8:]@controls[5:]
        yr=r[:,1]+r[:,8:]@controls[5:]
        zl=l[:,2]+l[:,3:8]@controls[:5]
        zr=r[:,2]+r[:,3:8]@controls[:5]
        dy=yr-yl
        t=(levels[:,None]-yl)/np.where(abs(dy)>1e-8,dy,1e-8)
        return np.max(np.where((t>=0)&(t<=1),zl+t*(zr-zl),-1e4),axis=1)
    start=np.zeros(7)
    h=np.arange(-.64,1.15,.05)
    seam=h[np.argmin(outline(start,h))]
    initial=outline(start,rows+seam)
    if initial.min()<-70:return
    target=guide+initial[0]
    w=ramp(0,2.,rows)*ramp(18.5,10.,rows)+.15
    smooth=np.diff(np.eye(7),2,axis=0)[:,1:-1]
    def residual(x):
        return np.r_[(outline(x,rows+seam)-target)*w,x*.19,smooth@x[:5]*.217,x[5:]*.21]
    move=least_squares(residual,start,bounds=([-.10,-.27,-.32,-1.7,-1.4,-.79,-2.36],
                                             [.64,2.,3.9,5.25,.84,1.31,.96]),max_nfev=24).x
    final=outline(move,rows+seam)
    if np.linalg.norm((final-target)*w)>=np.linalg.norm((initial-target)*w):return
    fit.v[ids,2]+=controls@move[:5]*.01
    fit.v[ids,1]-=basis@move[5:]*.01
    def stats(height):
        thickness=height-height[0]
        return dict(projectionMm=round(float(thickness[rows<=9].max()),3),
                    meanAbsoluteMm=round(float(abs(thickness-guide).mean()),3))
    return dict(reference=stats(guide),sculpt=stats(initial),fitted=stats(final),
                controlsMm=move.round(3).tolist())
