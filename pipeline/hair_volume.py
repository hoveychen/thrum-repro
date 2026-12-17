"""Orthographic multi-view registration of a standalone Tripo hair study.

The mesh supplies a measured outer boundary. It is never skinned to the head
or displayed as the groom. Units in this module are millimetres, relative to
the interocular midpoint in the fitted GLB.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import cv2
import numpy as np
from base import ROOT, unit, ramp
from hair_fit import eyes
from raster import raster, interp, sample

VIEWS = ('face', 'west', 'back', 'east')


def load(path):
    with TemporaryDirectory() as tmp:
        subprocess.run(['node', str(ROOT/'scripts/unpack.mjs'), str(path), tmp], check=True)
        v = np.fromfile(Path(tmp)/'v.bin','<f4').reshape(-1,3)
        f = np.fromfile(Path(tmp)/'f.bin','<i4').reshape(-1,3)
        uv = np.fromfile(Path(tmp)/'uv.bin','<f4').reshape(-1,2)
        texture = cv2.imread(str(Path(tmp)/'color.jpg'))
    if len(f) < 1000 or not np.isfinite(v).all() or len(v) != len(uv) or np.any(np.ptp(v,axis=0) < .02):
        raise ValueError('Unexpected Tripo volume. Check orientation and scale.')
    return v[:, [2,1,0]]*[-1,1,1], f, uv, texture


def rotate(v, i):
    return [v, v[..., [2,1,0]]*[-1,1,1], v*[-1,1,-1], v[..., [2,1,0]]*[1,1,-1]][i]


def mask_bounds(d, ipd):
    if not (d/'hairmask.png').is_file():
        return None
    origin, span = eyes(d/'concept.points.json')
    b,g,r = cv2.split(cv2.imread(str(d/'hairmask.png')))
    y,x = np.nonzero((r>155)&(b>155)&(g<105))
    if len(x)<1000:
        return None
    return np.percentile((np.c_[x,y]-origin)*[ipd/span,-ipd/span], [.25,99.75], axis=0)


def camera_pass(p, f, u, rgb, size, width):
    """Render colour, signed metric depth and camera-space normals with one visibility pass."""
    pixels = p*[size/width,-size/width,1]+[size*.5,size*.5,0]
    hit,bary,z = raster(pixels,f,size)
    valid = hit>=0
    im = np.full((size,size,3),246,'uint8')
    im[valid] = sample(rgb, interp(u,f,hit[valid],bary[valid])*np.array(rgb.shape[1::-1]))
    a,b,c = p[f].transpose(1,0,2)
    raw = np.cross(b-a,c-a)
    vertex = np.zeros_like(p)
    for i in range(3):
        np.add.at(vertex,f[:,i],raw)
    n = np.zeros_like(im, dtype='f')
    n[valid] = unit(interp(unit(vertex),f,hit[valid],bary[valid]))
    n[n[...,2]<0]*=-1
    return im, z, n, valid


def maps(v,f,uv,tex,dest,size=1024,width=338.):
    dest.mkdir(exist_ok=True,parents=True)
    plates = []
    for i,view in enumerate(VIEWS):
        im,z,n,mask = camera_pass(rotate(v,i),f,uv,tex,size,width)
        normal = np.clip((n[:,:,::-1]+1)*127.5,0,255).astype('uint8')
        normal[~mask] = 0
        # 0 = uncovered. Bias signed camera Z by 32768, 0.01 mm per step.
        depth = np.where(mask,(z*100+32768).round().clip(1,65535),0).astype('uint16')
        cv2.imwrite(str(dest/(view+'-depth.png')), depth)
        cv2.imwrite(str(dest/(view+'-normal.png')), normal)
        cv2.imwrite(str(dest/(view+'-color.jpg')), im, [cv2.IMWRITE_JPEG_QUALITY,96])
        shade = np.clip((z+width*.5)*(255/width),0,255).astype('uint8')
        plate = np.vstack((im,cv2.cvtColor(shade,cv2.COLOR_GRAY2BGR),normal))
        plates.append(cv2.resize(plate,(384,1152),interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(dest/'projections.jpg'),np.hstack(plates),[cv2.IMWRITE_JPEG_QUALITY,93])
    (dest/'camera.json').write_text(json.dumps(dict(widthMm=width,resolution=size,
        centerPixel=[size//2]*2,order=VIEWS,normal='RGB camera right, up, toward camera',
        depthMm='(value - 32768) / 100, zero is background', origin='centre of registered volume frame'),indent=2))


def registration(s, d, v, f, u, rgb):
    """Match the visible hair area to the concept in the calibrated interocular frame."""
    v = v.copy()
    # Studio can hallucinate a mannequin in the white region. Segment in
    # texture space before collecting depth. A pale surface behind a dark
    # wig otherwise reads as a continuous curtain across the eyes.
    color = sample(rgb, u*np.array(rgb.shape[1::-1])).astype(float)
    intensity = color.mean(axis=1)
    keep = intensity < (102 if s.cfg['silver'] < .1 else 160)
    f = f[keep[f].all(1)]
    if not len(f) or keep.mean() < .25:
        raise ValueError('Insufficient hair after filtering the mannequin')
    bounds = mask_bounds(d, s.ipd)
    if bounds is None:
        # Contrast is useful in a clean portrait. A missing or ambiguous
        # mask falls back to a compact envelope around the actual skull.
        from hair_reconstruction import portrait
        _,region,origin,pixels,_=portrait(s,d)
        w=s.axes[0]*1.10
        high=s.center[1]+s.axes[1]+s.ipd*.19
        bounds=np.array([[-w,-1.7*s.ipd],[w,high]])
        if region is not None:
            y,x=np.nonzero(region)
            measured=np.percentile((np.c_[x,y]-origin)*[1/pixels,-1/pixels],[.25,99.75],axis=0)
            if np.ptp(measured[:,0])>2.65*s.axes[0]:
                bounds=measured
    # Work in image area, not vertex count. Thin locks tend to be
    # disproportionately tessellated by the source reconstruction.
    pivot = (v.max(0)+v.min(0))*.5
    scale = 900./np.ptp(v,axis=0).max()
    hit,_,_ = raster((v-pivot)*[scale,-scale,1]+[512,512,0],f,1024)
    y,x = np.nonzero(hit>=0)
    box = np.percentile((np.c_[x,y]-512)*[1/scale,-1/scale]+pivot[:2],[.25,99.75],axis=0)
    mm = np.ptp(bounds,axis=0)/np.ptp(box,axis=0)
    spread = ramp(1.29,1.66,np.ptp(bounds[:,0])/(2*s.axes[0]))
    # A long style can expose only a short fringe in the frontal image.
    # Trust vertical extent only if it agrees with the lateral scale.
    height_confidence=ramp(.43,.18,abs(np.log(mm[0]/mm[1])))
    scale=mm[0]+.55*spread*height_confidence*(mm[1]-mm[0])
    shift = np.array([np.mean(bounds[:,0])-np.mean(box[:,0])*scale,
                      bounds[1,1]-box[1,1]*scale,0.])
    # Locate the brow-side surface in the scanner, then align it to
    # the final forehead. Do not use the nose or the knot as a landmark.
    v = v*scale+shift
    front = keep & (abs(v[:,0])<s.ipd*.55) & (v[:,1]>s.ipd*.81)
    if front.sum()<100 or not 1.75*s.ipd < np.ptp(v[keep,0]) < 6.5*s.ipd:
        raise ValueError('Check the hair scan orientation or the portrait mask')
    top = s.surface(np.array([[0.,.675,np.sqrt(1-.675**2)]]))[0]
    shift[2] = top[2]+(.08+.05*spread)*s.ipd - np.percentile(v[front,2],99)
    v[:,2] += shift[2]
    stats = dict(hairTriangles=len(f),
                 millimetersPerUnit=float(scale), translationMm=shift.tolist(),
                 referenceBoundsMm=bounds.round(2).tolist())
    return v, f, stats


class Volume:
    """Registered observations for a style-independent guide solve."""
    def __init__(self, d, s, dest=None):
        v,f,u,rgb = load(d/'hair/volume.glb')
        count = len(f)
        v,f,self.stats = registration(s,d,v,f,u,rgb)
        from hair_reconstruction import register
        v,f,self.stats['registration']=register(s,d,v,f,u,rgb)
        self.stats['sourceTriangles'] = count
        self.stats['originMm']=s.center.tolist()
        self.source=d
        self.geometry=v,f,u,rgb
        # A registered side view of the same filtered mesh used for tracing.
        # The walkthrough serves this projection and keeps the scan private.
        profile=rotate(v-s.center,1)
        size=900
        width=max(280.,2.15*np.max(np.abs(profile[f.ravel(),:2])))
        pixels=profile*[size/width,-size/width,1]+[size*.5,size*.5,0]
        hit,bary,_=raster(pixels,f,size)
        valid=hit>=0
        self.preview=np.full((size,size,3),246,'uint8')
        self.preview[valid]=sample(rgb,interp(u,f,hit[valid],bary[valid])*np.array(rgb.shape[1::-1]))
        from hair_field import View
        self.views = [View(d/'hair',key,i,v,f,s.center,s.cfg['maps'],head=s) for i,key in enumerate(VIEWS)]
        self.stats['maps'] = {k:view.stats for k,view in zip(VIEWS,self.views)}
        if dest:
            maps(v-s.center,f,u,rgb,dest)
            (dest/'registration.json').write_text(json.dumps(self.stats,indent=2))

    def reconstruct(self,s,perception=None):
        from hair_streams import field,groom
        maps=s.cfg['maps'] if perception is None else perception
        data=field(s,self.source,*self.geometry,self.views,maps)
        self.stats['perception']=maps
        return groom(s,data,self.stats,views=self.views)


if __name__ == '__main__':
    import sys
    from hair import config
    from hair_fit import Scalp
    from capture_set import roster
    for name in roster(sys.argv[1:]):
        d = ROOT/'sources'/name
        s = Scalp(d, ROOT/'exports'/name/'face.glb',config(d),load_volume=False)
        volume = Volume(d,s,ROOT/'proof/58-hair/reference'/name)
        print(name,volume.stats,flush=True)
