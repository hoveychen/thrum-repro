"""Fuse registered skin photos, camera normals and an optional full-head UV interpretation."""
from skincam import *
from bake import pad,blur
from pigment import Pigment
import time

def texture(path,a,valid,quality=97):
    data=pad(a.clip(0,255).astype('B'),valid)
    Image.fromarray(data).save(path,quality=quality,subsampling=0)
    return data

def tone(fit):
    img=read(fit.d/'front.png')
    t=fit.pts[[50,280,123,352,101,330,117,346,10,151,108,337]]
    return np.median(sample(img,t),0)

def chart(fit,mesh,cameras,scale,stitch,colors):
    n=scale
    src=fit.d/'scan'
    is_face=mesh.name=='Face'
    from jaw_visibility import neutral
    jaw=neutral(fit) if is_face else None
    from follicles import support
    fibre=support(fit)
    pos,uv,normals,t,signs,f,vi=mesh.frame()
    pos,normals,t=map(lambda a:a.astype('f'),(pos,normals,t))
    q,b,_=raster(np.c_[uv*[n,-n]+[-.5,n-.5],np.ones(len(uv))],f,n)
    valid=q>=0
    color=np.zeros((n,n,3),'B')
    detail=np.zeros_like(color);geo=np.zeros_like(color)
    config=np.zeros_like(color)
    bands=np.full_like(color,128)
    chroma=np.zeros_like(color)
    pigment=Pigment(fit)
    roots=np.zeros_like(color)
    density=np.zeros((n,n),'B')
    vault=np.zeros_like(density)
    whiskers=np.zeros((n,n,3),'B')
    # Interpolate distance to the material boundary, not the UV chart edges.
    d=stitch.query(pos)[0].astype('f')
    fallback=np.zeros_like(valid)
    for start in range(0,n,72):
        r=slice(start,start+72)
        ok=valid[r]
        hit=q[r][ok]
        if not len(hit):continue
        bar=b[r][ok]
        p=interp(pos,f,hit,bar)
        normal=unit(interp(normals,f,hit,bar))
        tangent=unit(interp(t,f,hit,bar))
        bit=-np.cross(normal,tangent)*signs[f[hit,0],None]
        # Five oblique/rear sources plus the frontal. Maximize detail at grazing angles
        # without an abrupt cut in color between neighboring cameras.
        total=np.zeros((len(p),1),'f'); acc=np.zeros_like(p)
        nsum=np.zeros_like(p)
        signal=np.zeros_like(p)
        energy=np.zeros_like(total)
        dye=np.zeros_like(p)
        top=np.zeros(len(p),'f')
        for cam in cameras:
            w,c,rn,values,ink=cam.evaluate(p,normal,chroma=True)
            if cam.key=='crown':top=w
            confidence=ink[:,2:]*w[:,None]
            dye[:,:2]+=confidence*ink[:,:2]
            dye[:,2:]+=confidence
            w=w[:,None]
            # Colour is additive. Independent pores and stubble require
            # constant energy where the two most visible views overlap.
            focus=w*np.sqrt(w)
            signal+=values*focus
            energy+=focus*focus
            acc+=w*c
            total+=w
            nsum+=w*rn
        good=total[:,0]>.00025
        scale=1/np.maximum(total,.000001)
        acc*=scale
        nsum*=scale
        signal/=np.maximum(1.e-9,np.sqrt(energy))
        bands[r][ok]=(128.+2.0*signal).round().clip(0,255).astype('B')
        dye[:,:2]/=np.maximum(.00001,dye[:,2:])
        dye[:,:2]=128+2.5*dye[:,:2]
        dye[:,2]=255.*ramp(.028,.56,dye[:,2])
        chroma[r][ok]=np.rint(dye).clip(0,255).astype('B')
        x,y,z=p.T
        x=abs(x);y=y-fit.eye_y
        fallback[r][ok]=~good
        val=normal+nsum
        out=unit(np.stack([(val*a).sum(1) for a in (tangent,bit,normal)],1))
        detail[r][ok]=np.clip(127.5*out+128,0,255).astype('B')
        # Fade out the frontal plate before reaching the turning surfaces of the cheek.
        central=ramp(.634,.369,x)*ramp(fit.eye_z-.45,fit.eye_z-.139,z)
        central*=ramp(.75,.49,y)*ramp(-1.25,-.973,y)
        around_eyes=ramp(.59,.461,x)*ramp(.25,.135,abs(y))*ramp(fit.eye_z-.42,fit.eye_z-.21,z)
        central=np.maximum(central,around_eyes)
        mouth=ramp(.407,.287,x)*ramp(.21,.10,abs(p[:,1]-fit.v[474,1]))*ramp(fit.eye_z-.25,fit.eye_z-.05,z)
        central=np.maximum(central,mouth)
        # Avoid pulling individual whiskers sideways around the muzzle.
        # Near the lips and eyes, identity and animation alignment take priority.
        side=ramp(.34,.545,-y)*ramp(.143,.35,x)*ramp(-1.33,-1.13,y)
        lipkeep=ramp(.305,.245,x)*ramp(.155,.069,abs(p[:,1]-fit.v[474,1]))
        side*=1-lipkeep
        slant=ramp(.71,.18,normal[:,2])*ramp(.155,.285,x)*ramp(.248,.62,-y)
        central*=1-(.46+.5*fibre)*np.maximum(side,slant*(1-lipkeep))
        if is_face:
            # Let the calibrated overhead view take precedence over a flat
            # atlas and the reconstructed scan wherever the rays reach.
            cap=ramp(.36,.79,y)*ramp(.3,.72,normal[:,1])
            cap*=ramp(.0004,.051,top)
            vault[r][ok]=np.rint(cap*255).astype('B')
            # At the alar rim the frontal image sees almost no width. Where
            # its texels streak across the cheek, switch to cameras with a
            # view of the wing. Retain the identity plate on the nose tip.
            wing=fit.v[7086]
            lateral=x/max(abs(wing[0]),.079)
            h=p[:,1]-wing[1]
            depth=z-wing[2]
            alar=ramp(.31,.67,lateral)*ramp(1.86,1.27,lateral)
            alar*=ramp(-.103,-.012,h)*ramp(.269,.114,h)
            alar*=ramp(-.172,-.06,depth)*ramp(.232,.105,depth)
            alar*=ramp(-.81,-.15,normal[:,1])*ramp(.003,.084,total[:,0])
            central*=1-alar
        ear=ramp(.50,.615,x)*ramp(.925,.568,z)*ramp(-.72,-.486,y)*ramp(.33,.145,y)
        head=ramp(-1.003,-.761,y)
        uvok=0*head
        distance=interp(d[:,None],f,hit,bar).ravel()
        free=ramp(.015,.178,distance)
        config[r][ok]=(np.stack([free,np.log1p(8*total[:,0])/1.78,ramp(-1.6,-.84,y)],-1)*255).clip(0,255).astype('B')
        if is_face:
            if fibre>0.:
                # Pick the most frontal camera on each patch of the beard.
                # Protect lips, nostrils, neck seam and the corner of the eye.
                h=fit.v[474,1]-p[:,1]
                bound=ramp(.72,.975,z)*ramp(-.38,-.16,h)*ramp(-1.32,-1.02,y)
                cheek=ramp(.203,.387,x)*ramp(.42,.655,-y)*ramp(.611,.459,x)*ramp(.575,.804,z)
                upper=ramp(-.177,-.108,h)*ramp(.26,.185,x)*ramp(-.053,-.099,h)
                upper*=ramp(fit.eye_z+.182,fit.eye_z+.091,z)
                zone=np.maximum.reduce([bound,cheek,upper])
                exclude=ramp(.302,.225,x)*ramp(.127,.058,abs(h))
                zone*=1-exclude
                zone*=ramp(.009,.17,distance)*ramp(-.45,.055,normal[:,2])
                zone*=ramp(-.83,-.47,normal[:,1])*ramp(.685,.54,x)
                whiskers[r][ok]=np.stack([zone*255,ramp(.33,.096,x)*ramp(.14,.81,normal[:,2])*255,upper*255],axis=1).clip(0,255).astype('B')
            shade=pigment.scalp(p,p*0,colors)
            alpha=pigment.scalp(p,p*0+255,colors)-shade
            density[r][ok]=(255-alpha[:,0]).clip(0,255).astype('B')
            roots[r][ok]=shade.clip(0,255).astype('B')
            central=central*ramp(.686,.424,y)*ramp(.698,.477,x)
            # Retire the frontal projection at the observed silhouette,
            # before mixing either its colour or its tangent field.
            central*=jaw.transfer((p-[0.,fit.eye_y,fit.eye_z])*100.,normal)
            uvok=ramp(.36,.6,np.maximum(x,.815*(y+.17)))*(1-ear)
            head=ramp(-1.212,-.795,y)*ramp(-.235,.06,z)
        geo[r][ok]=(np.stack([central,uvok,head],-1)*255).clip(0,255).astype('B')
        color[r][ok]=acc.clip(0,255).astype('B')
    label='' if is_face else '-neck'
    usable=valid&~fallback
    print(fit.d.name,mesh.name,'camera coverage',round(usable.sum()/valid.sum(),4),flush=True)
    # Precise padding is especially important around nostrils, ears, and UV seams.
    projection=texture(src/('projection'+label+'.jpg'),color,usable)
    texture(src/('normal'+label+'.jpg'),detail,usable)
    Image.fromarray(config).save(src/('confidence'+label+'.png'),compress_level=2)
    if is_face:
        Image.fromarray(vault).save(src/'vault.png',compress_level=2)
        Image.fromarray(bands).save(src/'angular-bands.png',compress_level=2)
        Image.fromarray(chroma).save(src/'angular-lab.png',compress_level=2)
        Image.fromarray(whiskers).save(src/'whiskers.png',compress_level=2)
        Image.fromarray(roots).save(src/'roots.png',compress_level=2)
        Image.fromarray(density).save(src/'roots-weight.png',compress_level=2)
        Image.fromarray(geo).save(src/'zones.png',compress_level=2)
    Image.fromarray(valid.astype('B')*255).save(src/('valid'+label+'.png'))
    return projection

def sources(fit):
    keys=list(ANGLES)
    scan=fit.d/'scan'
    if all((scan/f'above{s}.png').is_file() for s in ('','-normal','-mask')):
        keys.append('above')
    if all((scan/f'crown{s}.png').is_file() for s in ('','-normal')):
        keys.append('crown')
    return keys


def transfer(name,size=3072):
    started=time.monotonic()
    fit=conform(name)
    meshes=prep(fit)
    colors=tone(fit)
    print(name,'target tone',colors,flush=True)
    cameras=[Camera(fit,k,meshes,'scan',colors) for k in sources(fit)]
    print('cameras ready',name,round(time.monotonic()-started,1),flush=True)
    from skin_views import capture
    capture(fit,meshes[0],cameras)
    seam=cKDTree(meshes[0].v).query(meshes[1].v)[0]<1e-6
    stitch=cKDTree(meshes[1].v[seam])
    for m in meshes:
        chart(fit,m,cameras,size if m.name=='Face' else 1536,stitch,colors)
    print('projected',name,'seconds',round(time.monotonic()-started,1),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--size',type=int,default=3072)
    o=a.parse_args()
    for c in o.names:transfer(c,o.size)
