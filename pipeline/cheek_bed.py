"""Couple the moving lower eyelid to the bulk of the cheek.

An incision through the mesh at an arbitrary row of lid quads is not an
anatomical boundary. Integrate the measured surface gradients across both
regions and constrain tangential travel by recurring skin features. Keep
the eyeball, wet edge, lashes, nostril and mouth attachments fixed.
"""
from pathlib import Path
import cv2,json
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from base import unit,ramp,normals,triangles
from raster import read,sample
from articulation import normalised,pose_weights
from orbital_landmarks import tracks,POSES
from expression_fields import image_normal


def region(fit,mesh,p):
    from palpebral import chart
    x,y,z=p.T
    x=abs(x)
    w=ramp(9.,19.,x)*ramp(63.,50.,x)
    w*=ramp(-41.,-16.,z)*ramp(-43.,-28.,y)
    w*=ramp(-4.2,-11.8,y)
    # Protect the alar crease and upper lip even on short, wide faces.
    w*=ramp(12.,27.,x)*ramp(-33.,-19.,y)+(1.-ramp(-33.,-19.,y))*ramp(23.,37.,x)
    for center,radius,ring in fit.eyes:
        grid=chart(mesh,ring,center,0)
        if len(grid)>=8:w[grid[:8]]=0.
    return w


def anchors(markers,key,base,q,weight):
    active=[m for m in markers if key in m['positions']]
    if not active:return np.zeros_like(base)
    def bound(values):
        return np.array([m['weights']@values[m['ids']] for m in active])
    origin=bound(base)
    error=np.array([m['positions'][key] for m in active])-bound(q)[:,:2]
    # The compact low-frequency field is anchored in neutral coordinates,
    # decoupling the movement of the feature from the expression camera.
    delta=(base[:,None]-origin[None])/[11.,10.4,15.]
    kernel=weight[:,None]*np.exp(-.5*(delta**2).sum(2))
    basis=bound(kernel)
    trust=np.array([ramp(4.,9.,len(m['positions']))*ramp(.24,.89,m['radius']) for m in active])
    penalty=.025+.132*(1.-trust)
    support=np.linalg.solve(basis.T@basis+np.diag(penalty),basis.T@error)
    displacement=kernel@support
    length=np.linalg.norm(displacement,axis=1)
    displacement*=np.minimum(1.,4.16/np.maximum(length,.01))[:,None]
    return np.c_[displacement,np.zeros(len(base))]


def gradient_target(fit,key,q,n):
    """Infer an integrable gradient on the actual visible skin patch."""
    source=fit.d/'performance'/(key+'-normal.png')
    if not source.exists():source=fit.d/('normal.png' if key=='neutral' else key+'-normal.png')
    if not source.is_file():return None
    M=np.array(fit.studies[key]['matrix'])
    width=800
    # Calibrated captures are square, including the neutral. Field cameras
    # follow the photo crop, irrespective of the resolution of the map.
    field=image_normal(source,width)
    from PIL import Image
    with Image.open(fit.d/fit.studies[key]['source']) as photo:
        ratio=width/np.array(photo.size)
    A=np.linalg.inv(M[:2])
    image=(q[:,:2]-M[2])@A*ratio
    obs=sample(field,image)
    x,y,z=q.T
    patch=(abs(x)<58.)&(abs(y)<58.)&(z>-25)&(n[:,2]>.53)
    if patch.sum()<200:return None
    def score(s):return np.median((obs[patch]*s*n[patch]).sum(1))
    signs=max([(1,1,1),(-1,1,1),(1,-1,1),(-1,-1,1)],key=score)
    if score(signs)-score((1,1,1))<.02:signs=(1,1,1)
    quality=ramp(.72,.955,score(signs))
    obs*=signs
    # Rotate camera-space slopes into the registered face tangent axes.
    R=M[:2]/np.linalg.norm(M[0])
    obs[:,:2]=obs[:,:2]@(R*[1.,-1.])
    return obs,quality


def integrate(p,ids,edges,weight,quality,n,obs,neutral):
    """Screened Poisson solve in model mm, softly pinned at both margins."""
    i,j=edges.T
    local=p[ids]
    chord=local[j]-local[i]
    gap=np.maximum(.39,np.linalg.norm(chord,axis=1))
    avg=unit(obs[ids[i]]+obs[ids[j]])
    ref=-(avg[:,:2]*chord[:,:2]).sum(1)/np.maximum(.46,avg[:,2])
    trust=quality*ramp(.28,.65,avg[:,2])*ramp(.08,.58,(n[ids[i],2]+n[ids[j],2])*.5)
    difference=ref-chord[:,2]
    # A disagreement the size of the edge usually indicates an occlusion.
    trust*=ramp(1.48,.67,abs(difference)/gap)
    strength=np.maximum(weight[ids],0.)
    field=gap**-.87
    E=sparse.csr_matrix((np.r_[-field,field],(np.tile(np.arange(len(i)),2),
                        np.r_[i,j])),shape=(len(i),len(ids)))
    G=(E.T@E).tocsc()
    stiffness=np.maximum(1.e-4,G.diagonal())
    smooth=G@sparse.diags(1./stiffness)@G
    hold=(.029 if neutral else .012)+.23*(1.-strength)**2
    hold+=3.8*ramp(.23,.00,strength)
    hold[strength==0]=100.
    # Match the directional gradients at visible edges while retaining the
    # measured cheek volume, smoothly reconnecting the untouched region.
    z=spsolve(G+.5*smooth+sparse.diags(hold),E.T@(field*trust*difference))
    z*=ramp(0.,.26,strength)
    shift=np.zeros(len(p))
    cap=1.05 if neutral else 2.25
    shift[ids]=cap*np.tanh(z/cap)*(.67 if neutral else .86)
    return shift


def condition(fit,mesh):
    if not fit.identity or not fit.studies or 'neutral' not in fit.studies:return
    poses=pose_weights()
    base=normalised(fit,mesh.v)
    gate=region(fit,mesh,base)
    tri=triangles(mesh.f)
    links=np.sort(np.stack((tri.ravel(),np.roll(tri,-1,axis=1).ravel()),1),axis=1)
    edges=np.unique(links[(gate[links]>0).any(1)],axis=0)
    if not len(edges):return
    ids,inv=np.unique(edges,return_inverse=True)
    links=inv.reshape(-1,2)
    markers=fit.pigment_tracks=tracks(fit,mesh)
    report={'tracks':markers,'stages':{}}
    for key in POSES:
        if key not in poses or key not in fit.studies:continue
        w=poses[key]
        neutral=key=='neutral'
        channel='__'+key
        if not neutral and (channel not in mesh.shapes or w.get(channel,0.)<.56):continue
        q=normalised(fit,mesh.v+sum(d*w[k] for k,d in mesh.shapes.items() if w.get(k)))
        shift=np.zeros_like(base) if neutral else anchors(markers,key,base,q,gate)
        q+=shift
        n=normals(q,mesh.f)
        target=gradient_target(fit,key,q,n)
        metrics={}
        if target is not None:
            obs,quality=target
            dz=integrate(q,ids,links,gate,quality,n,obs,neutral)
            shift[:,2]=dz
            def error(normal):
                angle=np.rad2deg(np.arccos(np.clip((normal*obs).sum(1),-1.,1.)))
                return round(float(np.average(angle,weights=gate)),3)
            metrics=dict(normalErrorDeg=[error(n),error(normals(q+np.c_[dz*0,dz*0,dz],mesh.f))])
        if neutral:mesh.v+=shift*.01
        else:mesh.shapes[channel]+=shift*(.01/w[channel])
        final=q.copy()
        final[:,2]+=shift[:,2]
        for m in markers:
            if key not in m['positions']:continue
            xy=m['weights']@final[m['ids'],:2]
            m.setdefault('fitted',{})[key]=xy.tolist()
        metrics['peakMm']=abs(shift).max(0).round(3).tolist()
        report['stages'][key]=metrics
    (fit.cache/'cheek-fit.json').write_text(json.dumps(report,indent=2))
    return report

