"""Conform licensed garment patterns and bind the exposed anatomy to the deformation rig."""
from bake import *
from PIL import Image

def cloth_maps(fit):
    maps=fit.d/'maps'
    atlas=read(fit.d/'weave.png')
    atlas=cv2.resize(atlas,(3072,3072),interpolation=cv2.INTER_AREA)
    mask=atlas.max(2)>11
    mask[:96,-712:]=False
    a=pull(atlas,mask)
    a=np.clip(a.astype('f')*[1.14,1.10,1.05],0,255)
    Image.fromarray(a.astype('uint8')).save(maps/'cloth.jpg',quality=95,subsampling=0)
    # Retain broad folds from the pattern's normal map. Combine textile microstructure.
    n=read(T/'clothes/male_casualsuit05/male_casualsuit05_normal.png')
    n=cv2.resize(n,(3072,3072),interpolation=cv2.INTER_AREA).astype('f')/127.5-1
    lum=cv2.cvtColor(a.astype('f'),cv2.COLOR_RGB2GRAY)
    fiber=lum-blur(lum,3.)
    n[:,:,0]-=np.clip(cv2.Sobel(fiber,cv2.CV_32F,1,0)*.00165,-.23,.23)
    n[:,:,1]+=np.clip(cv2.Sobel(fiber,cv2.CV_32F,0,1)*.00165,-.23,.23)
    n=unit(n)
    Image.fromarray((127.5*n+127.5).astype('uint8')).save(maps/'cloth-n.jpg',quality=94,subsampling=0)
    ao=read(T/'clothes/male_casualsuit05/male_casualsuit05_ao.png')[:,:,0]
    ao=cv2.resize(ao,(1024,1024),interpolation=cv2.INTER_AREA)
    rough=cv2.resize(np.clip(194.-fiber*1.25,143,232).astype('uint8'),(1024,1024))
    save(maps/'cloth-orm.png',np.stack([ao*.66+86,rough,rough*0],-1))
    # Rib knit insert for the high collar.
    y,x=np.mgrid[:512,:1024]
    r=np.random.default_rng(515)
    s=np.sin(x*np.pi/8+.16*np.sin(y*.16))
    loops=np.sin(y*.54+np.cos(x*np.pi/8)*2)
    knit=(.96+.21*s+.11*loops+.08*r.normal(size=x.shape))
    save(maps/'knit.jpg',knit[:,:,None]*([62,59,57] if fit.cfg['style']=='swept' else [28,32,36]))
    save(maps/'knit-n.jpg',unit(np.stack([np.cos(x*np.pi/8)*.55,np.sin(y*.54)*.27,knit],-1))*127.5+127.5)

def wardrobe(fit,joints,w,lod,doc):
    v=fit.v
    maps=fit.d/'maps'
    if not (maps/'knit.jpg').exists():cloth_maps(fit)
    doc.material('Canvas',[1]*3,1,{'base':maps/'cloth.jpg','normal':maps/'cloth-n.jpg','orm':maps/'cloth-orm.png'},double=True)
    doc.material('Boot',[1.24,1.09,.95],.56,{'base':T/'clothes/shoes04/shoes04_diffuse.png','normal':T/'clothes/shoes04/shoes04_normal.png'})
    doc.material('Rib knit',[1]*3,.82,{'base':maps/'knit.jpg','normal':maps/'knit-n.jpg'},double=True)
    light=fit.cfg['style']=='swept'
    doc.material('Hands',[.55,.47,.42] if light else [1.,1.,1.],.61,{'base':T/'hands'/('light.png' if light else 'dark.png')})

    for name,key in [('clothes/male_casualsuit05','Canvas'),('clothes/shoes04','Boot')]:
        p=attached(name,v)
        _,uv,f,ft,g=obj(T/name/(name.split('/')[1]+'.obj'))
        i,ww,_,_=binding(name)
        W=(w[i]*np.maximum(ww,0)[...,None]).sum(1)
        W/=np.maximum(W.sum(1,keepdims=True),.0001)
        A=neighbor(len(p),f)
        for _ in range(3): W=.52*W+.48*(A@W)
        if key=='Canvas' and not light:
            _,group=connected_components(A,directed=False)
            # Cropped blouson and slightly roomier work trousers.
            p[:,1]+=(group!=3)*ramp(3.43,.85,p[:,1])*.64*ramp(2.6,1.57,abs(p[:,0]))
            on_leg=group==3
            p[on_leg,2]+=(p[on_leg,2]-.16)*.096
            p[on_leg,0]+=(p[on_leg,0]-np.sign(p[on_leg,0])*1.39)*.126
        mesh=Mesh(key,p,f,uv,ft,key,W)
        if lod==0:mesh=mesh.subd()
        yield mesh
    f,ft,tag=islands()
    uv=obj(T/'base.obj')[1]
    center=v[f].mean(1)
    seam=np.unique(f[tag==0])
    handmask=(tag==4)|(tag==7)|((tag==2)&(abs(center[:,0])>3.97)&(center[:,1]<3.56)&(center[:,1]>1.65))
    i,j,q,t=subset(f,ft,handmask)
    handUV=(uv[j]-[.34,0])/[.44,.2]
    handUV=np.clip(handUV,.005,.995)
    hand=Mesh('Hands',v[i],q,handUV,t,'Hands',w[i])
    if lod==0:hand=hand.subd()
    yield hand
    neck=neck_mesh(fit,joints,w,lod)
    if not (maps/'neck.jpg').exists():neck_material(neck,fit,maps)
    advanced=(maps/'neck-n.jpg').exists()
    doc.material('Neck',[1.]*3,.585,dict(base=maps/'neck.jpg',normal=maps/'neck-n.jpg') if advanced else dict(base=maps/'neck.jpg'))
    yield neck
    yield from tailoring(fit,joints,lod,doc)
    # Roll the neck edge of a ribbed insert back onto itself.
    n=96 if lod==0 else 40
    profile=np.array([[1.08,-2.20,1.03],[1.04,-2.01,.993],[.93,-1.89,.94],[.78,-1.66,.814],
                      [.69,-1.53,.737],[.648,-1.38,.713],[.66,-1.31,.722],[.68,-1.26,.727],
                      [.673,-1.216,.719],[.635,-1.186,.694],[.59,-1.19,.66],[.553,-1.236,.62],[.49,-1.36,.56]])
    if not light:
        profile[:,0]*=.937;profile[:,1]+=.036;profile[:,2]*=.985
    profile[:,1]+=.076
    theta=np.linspace(-np.pi,np.pi,n+1)
    rr,h,z=profile.T
    a=theta[None,:]
    x=rr[:,None]*np.sin(a)
    y=h[:,None]+fit.eye_y-.166*np.cos(a)+.012*np.sin(5*a+.1)
    z=z[:,None]*np.cos(a)+.265+.025*np.cos(4*a)
    pts=np.stack([x,y,z],-1).reshape(-1,3)
    uv=np.stack(np.meshgrid(np.linspace(0,2,n+1),np.linspace(0,1,len(h))),-1).reshape(-1,2)
    i=(np.arange(len(h)-1)[:,None]*(n+1)+np.arange(n)).ravel()
    f=np.c_[i,i+1,i+n+2,i+n+1]
    w=bone_weight(joints,len(pts),'Spine2')
    yield Mesh('Collar',pts,f,uv,f,'Rib knit',w)

def neck_material(mesh,fit,maps):
    pos,uv,n,t,hand,f,vi=mesh.frame()
    size=1024
    q,b,_=raster(np.c_[uv*[size,-size]+[-.5,size-.5],np.ones(len(uv))],f,size)
    valid=q>=0
    p=interp(pos,f,q[valid],b[valid])
    x,y,z=p.T;y=y-fit.eye_y
    source=read(fit.d/'front.png')
    origin=fit.center; scale=fit.scale
    light=fit.cfg['style']=='swept'
    point=fit.pixels(p)
    # Use the scan's neck only, outside the lower lip and jaw.
    point[:,0]=origin[0]+np.clip(x,-.34,.34)*scale*.97
    point[:,1]=origin[1]+scale*((1.17 if light else 1.07)+np.clip((-y-1.11)*.41,.03,.20))
    color=sample(source,point)
    tone=np.array([173,123,101] if light else [170,111,81])
    low=sample(blur(source.astype('f'),31),point)
    color=tone*.75+color*.25+(color-low)*.75
    color*=.72+.28*ramp(-1.48,-.80,y[:,None])
    color+=np.random.default_rng(42).normal(0,2,(len(color),1))
    canvas=np.zeros((size,size,3),'uint8')
    canvas[valid]=np.clip(color,0,255)
    save(maps/'neck.jpg',pad(canvas,valid))

def grid(name,p,uv,material,joints,bone='Spine2'):
    n,m,_=p.shape
    a=(np.arange(n-1)[:,None]*m+np.arange(m-1)).ravel()
    f=np.c_[a,a+1,a+m+1,a+m]
    return Mesh(name,p.reshape(-1,3),f,uv.reshape(-1,2),f,material,bone_weight(joints,n*m,bone))

def tailoring(fit,joints,lod,doc):
    light=fit.cfg['style']=='swept'
    maps=fit.d/'maps'
    # Extract a tile of the dyed shell. A separate colourway lines the diver's collar.
    if not (maps/'shell.jpg').exists():
        cloth=read(maps/'cloth.jpg')[1010:1350,139:563].astype('f')
        cloth=np.vstack([cloth,cloth[::-1]])
        cloth=np.hstack([cloth,cloth[:,::-1]])
        if light:cloth=cloth*[.99,.91,.74]
        else:cloth=(cloth.mean(-1,keepdims=True)+12)*[1.94,.69,.52]
        save(maps/'shell.jpg',cloth)
    doc.material('Storm cloth',[1]*3,.7,{'base':maps/'shell.jpg'},double=True)
    doc.material('Binding',[.063,.041,.018] if light else [.12,.024,.016],.68,double=True)
    from scipy.interpolate import CubicSpline
    n=[101,66,34][lod]
    v=np.linspace(0,1,n)
    # Open, turned collar: inner stand, rolled lip, then a short overlap on the shoulder.
    top=np.array([[.37,-1.994,1.64],[.565,-1.73,1.38],[.81,-1.46,1.19],[.94,-1.29,.94],
                  [.915,-1.062,.61],[.878,-.91,.25],[.79,-.85,-.15],[.55,-.77,-.514],[0,-.741,-.633]])
    base=np.array([[.30,-2.16,1.54],[.47,-2.01,1.417],[.749,-1.88,1.31],[.92,-1.78,1.19],
                  [1.035,-1.55,.91],[1.072,-1.37,.46],[1.034,-1.29,-.18],[.715,-1.24,-.56],[0,-1.22,-.74]])
    if not light:
        top[:,0]*=.82;top[:,1]-=.147;top[:,2]*=.954
        base[:,0]*=.8;base[:,1]-=.075;base[:,2]*=.972
    def curve(points):
        both=np.vstack([points,points[-2::-1]*[-1,1,1]])
        tr=np.r_[0,np.cumsum(np.linalg.norm(np.diff(both,axis=0),axis=1))]
        return CubicSpline(tr/tr[-1],both)(v)
    B=curve(base);P=curve(top)
    B[:,1]+=fit.eye_y;P[:,1]+=fit.eye_y
    P[:,1]+=.024*np.sin(v*33)+.008*np.sin(71*v)
    path=unit(np.gradient(P,axis=0))
    up=unit(P-B)
    outer=unit(np.cross(path,up))
    if outer[n//2,2]>0:outer*=-1
    # Finite rolled edge, then reverse to make a lined garment.
    profile=[(0,-.04),(.24,-.042),(.78,-.037),(.95,-.032),(1,-.029),(1.025,-.014),(1.021,-.004),(1,.006),(.96,.01),(.80,.016),(.6,.026),(.25,.028),(0,0)]
    surface=np.stack([B+(P-B)*u+outer*h for u,h in profile])
    coords=np.stack(np.meshgrid(v*3,np.linspace(0,1,len(profile))),-1)
    yield grid('Storm collar',surface,coords,'Storm cloth',joints)
    track=P+.022*outer-.032*up
    tape=np.stack([track+up*j for j in [-.033,.001]])
    yield grid('Piping',tape,coords[:2],'Binding',joints)
    if lod==2:return
    doc.material('Bronze',[.56,.34,.15],.39,metal=.81,double=True)
    # Cast metal closure, visible along both front edges.
    N=46 if light else 38
    ids=np.r_[np.linspace(.003,.166,N),np.linspace(.834,.997,N)]
    blend=lambda a: CubicSpline(v,a)(ids)
    C=blend(track)+blend(outer)*.009
    X=unit(blend(path))*.0057
    Y=unit(blend(up))*.013
    Z=unit(blend(outer))*.007
    pts=np.stack([C+i*X+j*Y+k*Z for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]],axis=1).reshape(-1,3)
    f=np.array([[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
    f=(f[None,:,:]+np.arange(2*N)[:,None,None]*8).reshape(-1,4)
    yield Mesh('Zipper',pts,f,np.zeros((len(pts),2)),f,'Bronze',bone_weight(joints,len(pts),'Spine2'))
