from base import *
import subprocess, ctypes, cv2
lib=ROOT/'.cache/libraster.so'
src=ROOT/'pipeline/raster.cpp'
from native_build import shared_object
shared_object(src,lib,['-std=c++17','-O3','-shared','-fPIC'])
project=ctypes.CDLL(str(lib)).project
project.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*5
project.restype=None

def raster(v,t,w,h=None):
    if h is None:h=w
    v=np.ascontiguousarray(v,np.float32)
    t=np.ascontiguousarray(t,np.int32)
    assert v.ndim==2 and v.shape[1]==3 and t.ndim==2 and t.shape[1]==3 and t.min()>=0 and t.max()<len(v)
    depth=np.full((h,w),-10000.,np.float32)
    hit=np.full((h,w),-1,np.int32)
    bary=np.zeros((h,w,2),np.float32)
    project(w,h,len(t),*(a.ctypes.data for a in [v,t,depth,hit,bary]))
    return hit,bary,depth

def interp(values,tri,hit,bar):
    weights=np.concatenate([1-bar.sum(-1,keepdims=True),bar],-1)
    return sum(values[tri[hit,i]]*weights[...,i:i+1] for i in range(3))

def sample(img,p,interpolation=cv2.INTER_LINEAR):
    sh=p.shape[:-1]
    a=np.ascontiguousarray(p.reshape(-1,2),np.float32)
    # OpenCV limits either remap dimension to 32766.
    b=np.pad(a,((0,-len(a)%1024),(0,0)),mode='edge').reshape(-1,1024,2)
    return cv2.remap(img,b,None,interpolation,borderMode=cv2.BORDER_REPLICATE).reshape((-1,)+img.shape[2:])[:len(a)].reshape(sh+img.shape[2:])

def read(path):
    return cv2.imread(str(path))[:,:,::-1].copy()

def save(path,img):
    cv2.imwrite(str(path),np.clip(img,0,255).astype('uint8')[:,:,::-1])

def sculpt(d):
    cache=ROOT/'.cache'/d.name
    if not (cache/'color.jpg').exists() or (cache/'color.jpg').stat().st_mtime < (d/'target.glb').stat().st_mtime:
        subprocess.run(['node',str(ROOT/'scripts/unpack.mjs'),str(d/'target.glb'),str(cache)],check=True)
    v=np.fromfile(cache/'v.bin','f').reshape(-1,3)
    uv=np.fromfile(cache/'uv.bin','f').reshape(-1,2)
    f=np.fromfile(cache/'f.bin','i').reshape(-1,3)
    return v,uv,f,read(cache/'color.jpg')

if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        v,u,t,color=sculpt(ROOT/'sources'/name)
        print(name,v.shape,t.shape,color.shape)
        frames=[]
        for i in range(4):
            q,b,z=raster(v*[550,-550,1]+[300,575,0],t,600)
            mask=q>=0
            im=np.full((600,600,3),54,np.uint8)
            im[mask]=sample(color,interp(u,t,q[mask],b[mask])*color.shape[0])
            frames.append(im)
            v=v[:,[2,1,0]]*[-1,1,1]
        save(ROOT/'.cache'/f'{name}-sculpt.jpg',np.hstack(frames))
