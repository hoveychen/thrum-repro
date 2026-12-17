"""Orthographic material cameras shared between capture, projection and QA."""
from anatomy import *
import sys
import argparse
from banana import generate
from portrait_capture import camera_prompt
from PIL import Image
import concurrent.futures

from cameras import ANGLES,camera_matrix,project

def tripo(fit,src='target'):
    if src=='target':
        raw,uv,f,rgb=sculpt(fit.d)
    else:
        folder=fit.cache/src
        path=fit.d/(src+'.glb')
        if not (folder/'color.jpg').exists() or (folder/'color.jpg').stat().st_mtime<path.stat().st_mtime:
            subprocess.run(['node',str(ROOT/'scripts/unpack.mjs'),str(path),str(folder)],check=True)
        raw=np.fromfile(folder/'v.bin','f').reshape(-1,3)
        f=np.fromfile(folder/'f.bin','i').reshape(-1,3)
        uv=np.fromfile(folder/'uv.bin','f').reshape(-1,2)
        rgb=read(folder/'color.jpg')
    v=(raw[:,[2,1,0]]*[-1,1,1]-[(fit.s0[0]-1024)/1860,(1954-fit.s0[1])/1860,fit.zs])*1860/fit.ss+[0,fit.eye_y,fit.eye_z]
    return v,uv,f,rgb

def guides(name,src='target'):
    fit=conform(name)
    v,uv,f,rgb=tripo(fit,src)
    out=fit.d/'scan'
    out.mkdir(exist_ok=True,parents=True)
    from cameras import framing,save_cameras
    old=(out/'target-face.jpg').exists()
    framing(fit)
    for k,ang in ANGLES.items():
        dest=out/(src+'-'+k+'.jpg')
        if dest.exists() and (out/(k+'.png')).is_file() and src=='target':continue
        cam=camera_matrix(fit,ang)
        coords=project(v,cam)
        q,b,z=raster(coords,f,2048)
        valid=q>=0
        frame=np.full((2048,2048,3),255,'uint8')
        frame[valid]=sample(rgb,interp(uv,f,q[valid],b[valid])*[rgb.shape[1],rgb.shape[0]]-.5)
        Image.fromarray(frame).save(dest,quality=97,subsampling=0)
        print(name,k,flush=True)
    if src=='target':save_cameras(fit,'guide calibration' if old else 'sculpt bounds')

CAPTURE="""Produce ONE full photographic orthographic scan of the same bald digital double, in the PRECISE pose of the first image. Restore a high-frequency, flat diffuse skin albedo photograph on a pure white background. Use the FIRST image as the exact pixel registration guide, preserving the silhouette, frame, scale and position of nose, mouth, eyes, ears, skull, and neck down to the last pixel. The second image is the authoritative photographic identity and surface detail reference. The result should look like the second image rotated to match the first. Keep distinctive freckles, scars, age spots, eyebrows, skin tone and any facial hair. Preserve existing sideburns below the top of the ears. Leave bare areas bare. Sharp natural fine pores everywhere including the temples and ears, individual fine vellus hairs, realistic subtle capillaries. Neutral expression, mouth closed, bare scalp. Flat, very soft, cross-polarized light from all directions evenly, no highlights or specular, no cast shadows, zero dramatic gradient. No extra content, overlays, letters or diagrams. """
POSE={'west':'Pure profile looking to the LEFT edge.','east':'Pure profile looking to the RIGHT edge.', 'back':'Fully back facing, showing only back of skull and nape, do not show face.','face':'Exactly frontal.', 'obliqueLeft':'Three-quarter view, nose to the LEFT side.', 'obliqueRight':'Three-quarter view, nose to the RIGHT side.'}
def capture(name,k):
    folder=ROOT/'sources'/name
    path=folder/'scan'
    guide=path/('target-'+k+'.jpg')
    png=generate(path/(k+'.png'),camera_prompt(folder,CAPTURE)+POSE[k],[guide,folder/'front.png'],size='2K')
    Image.open(png).convert('RGB').save(path/(k+'.jpg'),quality=97,subsampling=0)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--generate',action='store_true')
    a.add_argument('--angles',nargs='+',choices=list(ANGLES),default=list(ANGLES))
    a.add_argument('--src',default='target')
    o=a.parse_args()
    if o.generate:
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            jobs=[pool.submit(capture,n,k) for n in o.names for k in o.angles]
            for j in jobs:j.result()
    else:
        for c in o.names:guides(c,o.src)
