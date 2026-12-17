"""Align Tripo's sculpt and material to the same camera as the clean head pass."""
from raster import *
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

def landmarks(d,k='front'):
    return np.array(json.loads((d/(k+'.points.json')).read_text())['points'])[:,:2]

def register(d):
    cache=ROOT/'.cache'/d.name
    v,u,t,color=sculpt(d)
    # Tripo Studio's default forward axis is +X.
    p=v[:,[2,1,0]]*[-1,1,1]
    img=p*[1860,-1860,1]+[1024,1954,0]
    for label,sign in [('sculpt',1),('rear',-1)]:
        q,b,z=raster(img*[1,1,sign],t,2048)
        m=q>=0
        frame=np.full((2048,2048,3),195,np.uint8)
        frame[m]=sample(color,interp(u,t,q[m],b[m])*color.shape[0])
        save(cache/(label+'.png'),frame)
        np.save(cache/(label+'.npy'),z*sign)
    from banana import sha
    points=d/'sculpt.points.json'
    if points.exists() and json.loads(points.read_text()).get('sha256')==sha(cache/'sculpt.png'):return
    from landmarks import measure
    measure([cache/'sculpt.png'])
    (d/'sculpt.points.json').write_bytes((cache/'sculpt.points.json').read_bytes())

def get_sculpt(d):
    cache=ROOT/'.cache'/d.name
    if not (cache/'sculpt.npy').exists() or (d/'target.glb').stat().st_mtime>(cache/'sculpt.npy').stat().st_mtime:
        register(d)
    return cache

if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        register(ROOT/'sources'/name)

def side_projections(fit):
    """Project PBR colour along both lateral axes, avoiding frontal ear duplication."""
    files=[fit.cache/('side'+str(i)+'.png') for i in [1,-1]]
    if any(not f.exists() or f.stat().st_mtime<(fit.d/'target.glb').stat().st_mtime for f in files):
        raw,u,t,color=sculpt(fit.d)
        v=(raw[:,[2,1,0]]*[-1,1,1]-[(fit.s0[0]-1024)/1860,(1954-fit.s0[1])/1860,fit.zs])*1860/fit.ss+[0,0,fit.eye_z]
        for sign,dest in zip([1,-1],files):
            pos=v[:,[2,1,0]]*[702,-702,sign]+[580,820,0]
            q,b,z=raster(pos,t,2048)
            m=q>=0
            im=np.zeros((2048,2048,3),np.uint8)
            im[m]=sample(color,interp(u,t,q[m],b[m])*color.shape[0])
            save(dest,im)
    return [read(i) for i in files]
