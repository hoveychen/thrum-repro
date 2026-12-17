"""Preserve registered facial-hair colour where a skin-colour test is invalid.

The scan and the frontal reference have different effective texel sizes.
Trust projected pigment only on visible surfaces with repeated fibres.
The ordinary base and roughness textures carry the result at every LOD.
"""
import cv2
import numpy as np
from base import unit,ramp
from raster import read,raster,interp
from bake import blur
from beard_surface import Growth


def capture(fit,mesh,size):
    from beard import study
    photo=study(fit.d)
    if not photo['report']['active']:return
    pos,uv,normals,_,_,tri,_=mesh.frame()
    uv=uv*[1.,-1.]+[0.,1.]
    growth=Growth(photo,pos,tri,fit.pixels(pos),fit,texcoords=uv)
    # This map encodes coverage at the same pitch as the roughness atlas.
    # Detailed high frequencies still come from the full-size source maps.
    n=min(size,1536)
    points=growth.p
    use=growth.region(points)[tri].any(1)
    faces=np.flatnonzero(use)
    hit,b,_=raster(np.c_[uv*n-.5,np.ones(len(uv))],tri[faces],n)
    chart=np.zeros((n,n,5),'f')
    for start in range(0,n,80):
        r=slice(start,start+80)
        ok=hit[r]>=0
        if not ok.any():continue
        i=faces[hit[r][ok]]
        bc=b[r][ok]
        xyz=interp(points,tri,i,bc)
        direction=unit(interp(normals,tri,i,bc))
        strength,length,rgb,camera,*_=growth.observe(i,bc,xyz,direction,surface=True)
        # Sparse stubble retains its existing signed contrast and skin lobe.
        # Large changes to diffuse colour need a continuous dense patch.
        weight=strength*ramp(.0,1.,length)*growth.region(xyz)
        chart[r][ok]=np.c_[rgb*weight[:,None],weight,weight*(camera==2)]
    if not chart[:,:,3].any():return
    return chart


class Material:
    def __init__(self,chart,size):
        # Work only in a local UV window. Normalize by supported area to
        # avoid borrowing lip, bare skin or background colour at the fringe.
        y,x=np.where(chart[:,:,3]>0.)
        scale=size/len(chart)
        r=slice(max(0,y.min()-9),min(len(chart),y.max()+10))
        c=slice(max(0,x.min()-9),min(len(chart),x.max()+10))
        self.roi=np.s_[round(r.start*scale):round(r.stop*scale),round(c.start*scale):round(c.stop*scale)]
        a,b=self.roi
        self.size=(b.stop-b.start,a.stop-a.start)
        def resize(field):
            return cv2.resize(field,self.size,interpolation=cv2.INTER_LINEAR)
        local=chart[r,c]
        # Smooth confidence over the footprint of a few neighbouring hair
        # roots. A single projected hole is not a gap in a beard.
        w=local[:,:,3]
        soft=blur(w,2.)
        self.weight=resize(np.sqrt(w*soft))
        self.photo=resize(blur(local[:,:,:3],1.)/np.maximum(.0001,blur(w,1.))[:,:,None])
        self.bottom=resize(blur(local[:,:,4],2.)/np.maximum(.0001,soft))

    def allow(self,guide,confidence):
        """Let a measured angular sample survive the background colour filter."""
        old=guide[self.roi]
        np.maximum(old,self.weight*confidence[self.roi],out=old)

    def pack(self,orm):
        """Unused ORM alpha carries the fraction of skin still exposed.

        All standard glTF channels keep their meaning. RGB-only/older
        assets sample as alpha 1. No extra texture unit on the viewer.
        """
        surface=np.full(orm.shape[:2],255,'B')
        surface[self.roi]=np.rint((1.-self.weight.clip(0.,1.))*255.).astype('B')
        if surface.min()==255:return orm
        return np.dstack((orm,surface))

    def transfer(self,skin,orm,src):
        area=self.roi
        current=skin[area]
        colour=self.photo
        weight=self.weight
        # Only the native ray projection sees the underside. A fitted
        # retexture has finer sampling than the low-frequency control map.
        if (src/'retexture.jpg').is_file() and (src/'retexture-confidence.png').is_file():
            native=read(src/'retexture.jpg')[area].astype('f')
            valid=read(src/'retexture-confidence.png')[area][:,:,0].astype('f')/255.
            alpha=self.bottom*ramp(.15,.83,valid)
            colour=colour+alpha[:,:,None]*(native-colour)
        # Keep the existing high band from aligned views above the jaw.
        high=current-blur(current,2.)
        colour=colour+(1.-self.bottom)[:,:,None]*high
        current+=weight[:,:,None]*(colour-current)
        # A dense mat of fibres does not carry the continuous oil highlight
        # of the surrounding skin. Store the wider lobe in standard PBR.
        rough=orm[area][:,:,1]
        rough[:]=np.rint(rough+weight*np.maximum(0.,.9*255.-rough)).clip(0,255)
        return dict(texels=int((weight>0.).sum()),dense=int((weight>.5).sum()),
                    exposedSkin='orm.a',
                    underside=int(((self.bottom>.5)&(weight>.5)).sum()))


def measure(fit,mesh,size):
    chart=capture(fit,mesh,size)
    if chart is not None:return Material(chart,size)
