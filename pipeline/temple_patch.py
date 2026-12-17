"""Cross-check low-frequency pigmentation where the portrait turns away.

A direct UV generation can repeat an edge from the stretched frontal guide.
The angular cameras provide independent measurements of this part of the skin.
Replace only the disputed band. Pores and coherent pigmentation stay in place.
"""
import numpy as np
import cv2
from base import ramp,unit
from raster import raster,interp
from bake import blur


def agreement(chart,views,weight,scale):
    """Estimate unsupported local colour shifts at several skin patch sizes."""
    fine=blur(chart-views,3.8*scale)
    # Estimate the offset of the two sources over a larger neighbourhood.
    # A constant exposure disagreement carries no spatial information.
    mass=blur(weight,89.*scale)
    dc=blur(fine*weight[:,:,None],89.*scale)/np.maximum(.02,mass[:,:,None])
    residual=fine-dc
    y=np.float32([.299,.587,.114])
    # Detect persistent deviations above local colour noise. Pool the
    # confidence, rather than the correction, across an edge.
    power=blur((residual@y)**2,33.*scale)
    unsupported=ramp(1.7,6.1,np.sqrt(np.maximum(0.,power)))
    # A stretched contour has a stable direction. Random freckles,
    # pores and short wrinkles rarely agree across a patch this large.
    smooth=blur(residual@y,11.*scale)
    gx=cv2.Sobel(smooth,cv2.CV_32F,1,0)*scale/8.
    gy=cv2.Sobel(smooth,cv2.CV_32F,0,1)*scale/8.
    a,b,c=(blur(w,39.*scale) for w in (gx*gx,gy*gy,gx*gy))
    coherence=np.hypot(a-b,2*c)/(np.maximum(0.,a+b)+.001)
    mask=weight*ramp(.025,.25,mass)*unsupported*ramp(.15,.55,coherence)
    return np.clip(residual,-19.,19.)*mask[:,:,None]


def support(points,view):
    x,y,z=points.T
    # Blend away from the brow and helix. The front plate is the colour
    # anchor for the face. The overhead camera takes over beyond the crown.
    cap=ramp(17.,31.,y)*ramp(99.,66.,y)*ramp(-112.,-66.,z)
    cap*=ramp(25.,45.,abs(x))*ramp(.93,.60,view[:,2])
    return cap


def stabilise(chart,views,confidence,points,normal,uv,tri,bands,tangent,orm):
    n=len(chart)
    pts=points[tri]
    region=tri[(pts[:,:,1].max(1)>15.)&(pts[:,:,2].max(1)>-113.)]
    if not len(region):return
    xy=uv*[n,-n]+[-.5,n-.5]
    scale=n/3072.
    lo,hi=np.floor(xy[region].min((0,1))),np.ceil(xy[region].max((0,1)))
    x,y=np.maximum(0,lo-22*scale).astype(int)
    u,v=np.minimum(n,hi+22*scale).astype(int)
    if x>=u or y>=v:return
    q,b,_=raster(np.c_[xy-[x,y],np.ones(len(xy))],region,u-x,v-y)
    weight=np.zeros_like(q,'f')
    for start in range(0,len(q),96):
        sl=slice(start,start+96)
        ok=q[sl]>=0
        if not ok.any():continue
        pos=interp(points,region,q[sl][ok],b[sl][ok])
        ns=unit(interp(normal,region,q[sl][ok],b[sl][ok]))
        weight[sl][ok]=support(pos,ns)
    tile=chart[y:v,x:u]
    free,seen,head=confidence[y:v,x:u].transpose(2,0,1)
    strength=ramp(.31,.82,free)*ramp(.04,.48,seen)*ramp(.08,.52,head)
    weight*=ramp(.38,.91,blur(strength,10.*scale))
    delta=agreement(tile,views[y:v,x:u],weight,scale)
    tile-=delta
    if bands is None:return
    from scalp import coherence
    luma=cv2.cvtColor(tile,cv2.COLOR_RGB2GRAY)
    raw=luma-blur(luma,3.8*scale)
    angular=(bands[y:v,x:u].astype('f')-128.)@np.float32([.935,.695,0.])
    angular-=blur(angular,3.8*scale)
    ux,uy=coherence(luma,.66*scale)
    vx,vy=coherence(angular,.66*scale)
    direct=np.hypot(ux,uy)
    agree=np.maximum(0,(ux*vx+uy*vy)/np.maximum(.05,direct))
    weak=ramp(.07,.38,direct-.79*agree)
    spread=blur(np.abs(delta[:,:,1]),31.*scale)
    # Cover the pore streak itself and the gaps between consecutive
    # streaks, avoiding an abrupt change along the disputed contour.
    reach=round(26.*scale)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*reach+1,2*reach+1))
    extent=blur(cv2.dilate(weak,kernel),10.4*scale)
    repair=ramp(.82,3.8,spread)*ramp(.06,.77,weight)*(.11+.89*extent)
    # Mixing independent high bands can leave a soft seam. Equalise only
    # the reduction in energy implied by the blend, with a bounded gain.
    g=np.minimum(1.34,1./np.hypot(1.-repair,repair))
    target=(raw+repair*(angular*1.12-raw))*g
    change=np.clip(target-raw,-25.,25.).astype('f')
    tile+=change[:,:,None]
    # The normal and roughness bakes also used this high band. Update
    # their derived component only, keeping measured camera slopes.
    high=change-blur(change,2.1*scale)
    patch=tangent[y:v,x:u]
    for i in [0,1]:
        g=cv2.Sobel(high,cv2.CV_32F,1-i,i,ksize=3)/8.
        patch[:,:,i]-=np.clip(g,-11.,11.)*.012
    patch[:]=unit(patch)
    rough=orm[y:v,x:u,1]
    affected=abs(high)>.15
    rough[affected]=np.rint(rough[affected]-1.65*high[affected]).clip(102,192).astype('B')


