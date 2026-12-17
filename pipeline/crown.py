"""One registered view down onto the crown, outside the facial pose solve."""
import argparse,re
from concurrent.futures import ThreadPoolExecutor
from banana import ROOT,generate,perception
from extract import NORMAL
from fit_capture import calibration

OVERHEAD="""Create a single professional photographic scalp scan of this adult digital double. Replace the untextured grey surface of the first image with realistic skin. Keep exactly its camera, scale, silhouette, position, and white background. The camera looks vertically DOWN at the top of the bald head. The nose is at the BOTTOM edge of the silhouette, the back of the head at the TOP. The other photos show this same person from the front, back and side. Preserve their complexion, pattern of pigmented areas, age, follicles, and density of shaved roots. Keep exposed forehead skin clear where the subject has a receding hairline. Resolve individual tiny irregular follicle dots in sharp focus, with pores, subtle mottling and slight natural variation across the whole scalp. Matte shadowless cross-polarised albedo capture, soft even light from all directions. Seamless skin surface. No new hair, no streaks, no central stripe, no broad highlight, no glare, no text, no frame."""

def guide(name):
    """Use the Tripo geometry without any guide texture at the camera pole."""
    import numpy as np
    from PIL import Image
    from bake import blur
    from views import tripo,conform
    from cameras import project
    from base import unit,normals
    from raster import raster,interp
    if not re.fullmatch('[a-z][a-z0-9_-]*',name):raise ValueError(name)
    path=ROOT/'sources'/name/'scan'/'clay-crown.jpg'
    if path.exists() and (path.parent/'crown.png').exists():return path
    fit=conform(name)
    vertices,_,faces,_=tripo(fit)
    cam=calibration(fit,'crown')
    coords=project(vertices,cam)
    q,b,_=raster(coords,faces,2048)
    valid=q>=0
    n=unit(interp(normals(vertices,faces)@cam[0].T,faces,q[valid],b[valid]))
    if np.median(n[:,2])<0:n=-n
    value=92.+113.*np.clip(n@unit(np.array([-.27,.24,1.])),0.,1.)
    # Reconstruction often engraves stretched colour into the geometry
    # too. Keep only the broad form and the exact outer contour.
    field=np.zeros(valid.shape,'f')
    field[valid]=value
    sigma=cam[2]*.038
    soft=blur(field,sigma)/np.maximum(.001,blur(valid.astype('f'),sigma))
    frame=np.full((2048,2048,3),255,'uint8')
    frame[valid]=np.rint(soft[valid,None]).clip(0,255)
    Image.fromarray(frame).save(path,quality=97,subsampling=0)
    return path


def capture(name,guide_only=False):
    if not re.fullmatch('[a-z][a-z0-9_-]*',name):raise ValueError(name)
    src=ROOT/'sources'/name/'scan'
    photo=src/'crown.png'
    if guide_only:return guide(name)
    if not photo.is_file():
        generate(photo,OVERHEAD,[guide(name),src.parent/'front.png',src/'back.png',src/'west.png'])
    perception(src/'crown-normal.png',NORMAL,photo)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--guide-only',action='store_true',help='Render the clay camera locally')
    o=a.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lambda n:capture(n,o.guide_only),o.names))
