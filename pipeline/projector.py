"""Resample Tripo's two native 4K atlases onto the same fitted head by ray casting.

No display transforms, relighting, colour normalization or intermediate views.
Correspondences are determined by the two meshes, never a separate camera image.
"""
import ctypes as C
from skincam import prep,conform,tripo,raster,interp,unit,sample,np,ROOT
from bake import pad
from PIL import Image
import argparse,json

def binding():
    src=ROOT/'pipeline/projector.cpp'
    out=ROOT/'.cache/libprojector.so'
    if not out.is_file() or out.stat().st_mtime<src.stat().st_mtime:
        from native_build import shared_object
        shared_object(src,out,['-std=c++17','-O3','-fPIC','-pthread','-shared'],stdlib=True)
    lib=C.CDLL(str(out))
    p=C.c_void_p
    lib.prepare.argtypes=[C.c_int,p,p]
    lib.prepare.restype=p
    lib.release.argtypes=[p]
    lib.release.restype=None
    lib.cast.argtypes=[p,C.c_int,p,p,C.c_float,p,p]
    lib.cast.restype=None
    return lib

class Surface:
    def __init__(self,pos,tri):
        self.lib=binding()
        pos=np.ascontiguousarray(pos,'f')
        tri=np.ascontiguousarray(tri,'i')
        if pos.shape[1]!=3 or tri.shape[1]!=3 or tri.max()>=len(pos) or tri.min()<0:
            raise ValueError('Invalid scan geometry')
        self.obj=self.lib.prepare(len(tri),pos.ctypes.data,tri.ctypes.data)
    def __enter__(self):return self
    def __exit__(self,*args):self.lib.release(self.obj)
    def rays(self,p,n,d=.21):
        p,n=(np.ascontiguousarray(a,'f') for a in (p,n))
        if p.shape!=n.shape or p.shape[1]!=3:raise ValueError('Expected paired points and directions')
        hit=np.empty(len(p),'i')
        data=np.zeros((len(p),4),'f')
        self.lib.cast(self.obj,len(p),p.ctypes.data,n.ctypes.data,d,hit.ctypes.data,data.ctypes.data)
        return hit,data

def transfer_atlas(fit,head,key,size=3072,neck=False):
    out=fit.d/'scan'
    out.mkdir(exist_ok=True)
    v,u,tri,color=tripo(fit,key)
    pos,uv,normals,_,_,f,_=head.frame()
    pos,normals=pos.astype('f'),normals.astype('f')
    q,b,_=raster(np.c_[uv*[size,-size]+[-.5,size-.5],np.ones(len(uv))],f,size)
    valid=q>=0
    direct=np.zeros_like(valid)
    confidence=np.zeros_like(q,dtype='B')
    rgb=np.zeros((size,size,3),'B')
    with Surface(v,tri) as scan:
        for i in range(0,size,88):
            r=slice(i,i+88)
            ok=valid[r]
            if not ok.any():continue
            hit=q[r][ok]
            bar=b[r][ok]
            xyz=interp(pos,f,hit,bar)
            n=unit(interp(normals,f,hit,bar))
            face,w=scan.rays(xyz,n)
            good=face>=0
            direct[r][ok]=good
            confidence[r][ok]=np.clip((w[:,3]-.05)*2.65,0,1)*np.clip((.19-abs(w[:,2]))/.113,0,1)*255
            texel=interp(u,tri,face[good],w[good,:2])*[color.shape[1],color.shape[0]]-.5
            if len(texel):rgb[r][direct[r]]=sample(color,texel)
    fraction=float(direct.sum()/valid.sum())
    print(fit.d.name,key,'raw atlas',color.shape[:2],'direct hits',round(fraction,5),flush=True)
    if not neck and fraction<.74:raise ValueError('Poor mesh alignment. Check the scale and axis of the Tripo export.')
    # Fill invisible interior faces, eye rims, and small ray misses by nearest propagation.
    label='tripo-first' if key=='target' else 'retexture'
    if neck:label+='-neck'
    if key=='retexture':
        Image.fromarray(pad(confidence,valid)).save(out/(label+'-confidence.png'),compress_level=2)
    data=pad(rgb,direct)
    Image.fromarray(data).save(out/(label+'.jpg'),quality=98,subsampling=0)
    return dict(source=list(color.shape[:2]),size=size,hitFraction=fraction)

def project_studies(fit,size=3072):
    head,neck=prep(fit)
    info={key:transfer_atlas(fit,head,key,size) for key in ('target','retexture') if (fit.d/(key+'.glb')).is_file()}
    if 'retexture' in info:
        info['neck']=transfer_atlas(fit,neck,'retexture',size//2,True)
    (fit.d/'scan/tripo-projection.json').write_text(json.dumps(info,indent=2)+'\n')

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--size',type=int,default=3072)
    opts=a.parse_args()
    for name in opts.names:project_studies(conform(name),opts.size)
