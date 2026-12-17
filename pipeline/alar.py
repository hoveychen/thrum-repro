"""Project the nostril rim without dragging the edge of the opening across the wing."""
from base import unit,ramp
from cameras import ANGLES,camera_matrix,project
from raster import read,raster,interp,sample
from bake import blur
import cv2,numpy as np

def capture(fit,mesh,n,ratio,tone):
    # At the rim a tiny normal-flow error can duplicate the opening. The
    # native Tripo correspondence is a useful colour anchor. High-frequency
    # detail comes from an unwarped camera on the correct side of the nose.
    s=fit.d/'scan'
    x0,x1=round(.394*n),round(.606*n)
    y0,y1=round(.471*n),round(.667*n)
    box=np.s_[y0:y1,x0:x1]
    pos,uv,norm,_,_,tri,vertices=mesh.frame()
    hit,b,_=raster(np.c_[uv*[n,-n]+[-.5-x0,n-.5-y0],np.ones(len(uv))],tri,x1-x0,y1-y0)
    ok=hit>=0
    p=interp(pos,tri,hit[ok],b[ok])
    normal=unit(interp(norm,tri,hit[ok],b[ok]))
    wing=fit.v[7086]
    h=p[:,1]-wing[1]
    side=abs(p[:,0])/max(.077,abs(wing[0]))
    dz=p[:,2]-wing[2]
    region=ramp(.22,.563,side)*ramp(1.87,1.3,side)
    region*=ramp(-.094,.005,h)*ramp(.254,.128,h)*ramp(-.157,-.051,dz)*ramp(.258,.153,dz)
    region*=ramp(-.92,-.27,normal[:,1])
    active=region>.001
    slots=np.zeros(ok.shape,bool)
    slots[ok]=active
    P=p[active]
    N=normal[active]
    if not len(N):return
    total=np.zeros(len(P),'f')
    rgb=np.zeros_like(P)
    band=np.zeros_like(total)
    for k in ('west','east','obliqueLeft','obliqueRight'):
        mat=camera_matrix(fit,ANGLES[k])
        uvz=project(P,mat)
        _,_,depth=raster(project(pos,mat),tri,2048)
        xy=uvz[:,:2]
        dz=sample(depth,xy)-uvz[:,2]
        weight=np.maximum(N@mat[0][2],0)**5*ramp(.014,.001,dz)
        source=read(s/(k+'.png')).astype('f')
        lum=cv2.cvtColor(source,cv2.COLOR_RGB2GRAY)
        local=sample(lum-blur(lum,3.8),xy)
        photo=sample(source,xy).astype('f')
        weight*=ramp(3,27,photo[:,0]-photo[:,2])
        weight*=ramp(51.,95.,photo[:,0])
        total+=weight
        rgb+=photo*weight[:,None]
        band+=local*weight
    rgb/=np.maximum(1e-6,total[:,None])
    band/=np.maximum(1e-6,total)
    solid=(total>.31)&(region[active]>.8)
    if solid.sum()<32:return
    # Use the surrounding flesh to match the pose. Never bake a second
    # photographic shadow into the rim or the cavity behind it.
    rescale=np.clip(tone/np.median(rgb[solid],axis=0),.63,1.31)
    rgb*=rescale
    scale=ramp(.016,.35,total)
    intensity=np.dot(rgb,[.299,.587,.114])
    grain=np.clip(band,-12,12)*ramp(42,104,intensity)
    if ratio is not None:
        native=read(s/'retexture.jpg')[box][slots]*ratio
        conf=cv2.imread(str(s/'retexture-confidence.png'),cv2.IMREAD_GRAYSCALE)[box][slots].astype('f')/255.
        agree=ramp(42,11,np.max(abs(rgb-native),axis=1))
        strength=ramp(.03,.51,conf)*ramp(45,99,native[:,0])
        rgb+=(native-rgb)*(strength*(1.-.39*agree))[:,None]
        scale=np.maximum(scale,strength)
    else:
        rgb+=.28*(tone-rgb)
    rgb+=np.clip(grain,-7,8)[:,None]*.64
    alpha=np.zeros(ok.shape,'f')
    alpha[slots]=region[active]*scale
    color=np.zeros((*ok.shape,3),'f')
    color[slots]=rgb
    interior=None
    if fit.identity:
        from nasal import cavity,RIM,WALL,CUP,pair,outer
        from conform import islands
        from base import catmull,subset
        # The same control-cage weights are shared by all LODs through UVs.
        f,ft,tag=islands()
        ids,_,quad,_=subset(f,ft,tag==0)
        M=catmull(len(ids),quad)[0]
        depth=cavity(len(fit.v))
        coverage=np.zeros_like(depth)
        for side in (-1,1):
            coverage[pair(outer,side)]=.73
            coverage[pair(RIM+WALL+CUP,side)]=1.
        t=M@np.c_[depth,coverage][ids]
        distance=rim_distance(mesh,t[:,1])
        d,wall,dist=interp(np.c_[t,distance][vertices],tri,hit[ok],b[ok]).T
        interior=(ok,d,wall,dist,tone,fit,pos,tri,p,normal)
        a=ramp(.17,.95,wall)*.96
        # In the visible vestibule retain warm scatter and soft colour.
        # Rotate only the source lighting with the viewer.
        inner=tone*np.array([.84,.69,.65])
        mucosa=inner[None,:]*(1.-.52*ramp(.28,.92,d)[:,None])
        flesh=colour_tone(tone,p[:,1],wing[1])
        target=flesh+(mucosa-flesh)*ramp(.11,.59,d)[:,None]
        C=alpha[ok]
        gain=a+C*(1.-a)
        color[ok]=(color[ok]*(C*(1.-a))[:,None]+target*a[:,None])/np.maximum(gain[:,None],1.e-6)
        alpha[ok]=gain
    return box,alpha,color,interior

def colour_tone(tone,y,origin):
    return tone[None,:]*(.88+.09*ramp(-.07,.05,y-origin)[:,None])

def apply(layer,field,kind):
    if layer is None:return
    box,weight,colour,_=layer
    data=field[box]
    if kind=='albedo':
        data+=weight[:,:,None]*(colour-data)
    if kind=='normal':
        # The pore normals are reconstructed later from the registered colour.
        data[:,:,:2]*=(1.-.84*weight[:,:,None])
    if kind=='orm':
        data[:,:,0]=data[:,:,0]+weight*.88*(247.-data[:,:,0])
        data[:,:,1]=data[:,:,1]+weight*.56*(135.-data[:,:,1])

def rim_distance(mesh,wall):
    """Distance in model mm over the surface, even on a folded alar wing."""
    from scipy import sparse
    from scipy.sparse.csgraph import dijkstra
    edges=np.c_[mesh.f.ravel(),np.roll(mesh.f,-1,1).ravel()]
    a,b=np.unique(np.sort(edges,axis=1),axis=0).T
    length=np.linalg.norm(mesh.v[a]-mesh.v[b],axis=1)*100.
    g=sparse.csr_matrix((length,(a,b)),shape=(len(mesh.v),len(mesh.v)))
    dist=dijkstra(g,indices=np.flatnonzero(wall>.49),directed=False,min_only=True)
    return np.minimum(dist,20.)


def exposure(fit):
    """Meter both visible openings at the scale of the fitted front view."""
    from nostril_fit import COORD,response
    front=read(fit.d/'front.png')
    measurements=[]
    for keys in ([75,97],[305,326]):
        center=fit.pts[keys].mean(0)
        grid=(center+COORD*[1.,-1.]*(fit.scale/100.)).astype('f')
        measurements.append(response(cv2.remap(front,grid,None,cv2.INTER_LINEAR)))
    return measurements


def wall_return(samples):
    """Bound the diffuse return using the darker of two supported estimates.

    The opening is shaded a second time when fitted geometry screens the
    panel. Avoid compensating a real deep shadow or a one-sided highlight.
    """
    if len(samples)!=2 or not all(samples):return 0.
    if any(v['trust']<.18 or not 5.<v['area']<45. or v['surround']<45. for v in samples):return 0.
    a,b=sorted(x['contrast'] for x in samples)
    if not .27<a<=b<.81 or b-a>.16:return 0.
    return float(np.clip(2.2*(.81-(.25*a+.75*b)),0.,.45))


def vestibule(layer,skin,normal):
    """Remove a duplicate photographic aperture from the skin beside the rim."""
    if layer is None or layer[3] is None:return
    box,_,_,(ok,d,wall,dist,tone,fit,pos,tri,p,norm)=layer
    patch=skin[box]
    rgb=patch[ok]
    # Profile images establish the cavity shape. Use its depth on the
    # actual mesh to place the self-shadow inside the opening.
    depth=.86*ramp(.092,.86,d)+.14*ramp(.09,.45,d)
    inner=tone*np.float32([.98,.914,.896])
    lift=wall_return(exposure(fit))
    mucosa=inner*(1.-np.float32([.682,.768,.807])*depth[:,None]*(1.-lift))
    if lift:print(fit.d.name,'nasal wall diffuse return',round(lift,4))
    deep=ramp(.073,.64,wall)
    # The reflected shadow can project several mm beyond the opening.
    # Lift only the broad excess, retaining the tip's pores and pigment.
    coarse=blur(patch,2.1*len(skin)/3072.)[ok]
    low=tone[None,:]*[.914,.841,.801]
    excess=np.maximum(0.,low-coarse)
    forced=ramp(5.6,.38,dist)
    plane=rgb+.915*excess*forced[:,None]
    patch[ok]=plane+(mucosa-plane)*deep[:,None]
    slope=normal[box]
    n=slope[ok]
    n[:,:2]*=1.-(.88*forced*ramp(11,54,excess[:,1]))[:,None]
    slope[ok]=unit(n)
    from alar_detail import restore
    restore(fit,pos,tri,p,norm,box,ok,d,dist,skin,normal)
