"""Small public walkthrough plates. Export only rendered pixels and named studies."""
import cv2
import numpy as np
from PIL import Image

from capture_set import digest
from hair_growth import camera,project
from raster import raster,sample


PLATES=('hair-views','hair-volume','hair-normal','hair-depth','hair-buzz','hair-mask',
        'hair-left','hair-right','hair-cards','hair-flow','hair-ends','hair-section','hair-wrap','hair-turns')


def grid(images):
    a,b,c,d=images
    return np.vstack((np.hstack((a,b)),np.hstack((c,d))))


def traced(views,g,lines):
    """Reproject actual 3D guides back onto the evidence for their loose ends."""
    images=[]
    for v in views:
        image=v.color.copy()
        for guide,sources,release,_ in lines:
            if not any(i==v.i for i,_ in sources):continue
            q=g.points[guide]
            i=int(np.clip(np.floor(release*(len(q)-1)),0,len(q)-2))
            line=v.xy(q[i:])[0]
            color=(7,186,162) if len(sources)>1 else (235,141,42)
            cv2.polylines(image,[np.rint(line).astype('i')],False,color,2,cv2.LINE_AA)
        images.append(image)
    return grid(images)


def observations(volume,g):
    """No style-specific plate for a subject lacking that observation."""
    from hair_orientation import stroke_map
    yield 'hair-flow',grid([stroke_map(v.color,v.orientation,v.mask,stride=27) for v in volume.views])
    lines=list(volume.stats.get('separateStrokes',{}).get('guides',[]))
    for tuft in volume.stats.get('tufts',[]):
        for guide in tuft['guides']:
            lines.append((guide,[(i,None) for i in tuft['views']],g.release[guide],tuft['widthMm']))
    if lines:yield 'hair-ends',traced(volume.views,g,lines)
    for key in ('section','wrap','turns'):
        if hasattr(volume,key):yield 'hair-'+key,getattr(volume,key)


def ear_views(face,plate,v,tri,ears,roots,src,intersections,*,pins=None,cells=None):
    """Project roots, pinna exclusions and any curve intersections into the study cameras."""
    _,off,width=camera(face)
    from scalp_reference import lookup
    transfer=lookup(plate.parent,face)
    if transfer is not None:
        from hair_skin import follow
        from workflow import read
        old,_=transfer
        camera_info=read(plate/'scalp-base.json')
        off=np.asarray(camera_info['offsetMm'])
        width=camera_info['widthMm']
        if pins is None:raise ValueError('Missing root correspondence for scalp study')
        roots=follow(tri,old,pins)
        if len(intersections):
            if cells is None:raise ValueError('Missing triangle for a scalp intersection')
            ids=tri[cells]
            start=v[ids]
            ab=start[:,1:]-start[:,:1]
            uv=np.einsum('ijk,ik->ij',np.linalg.pinv(ab.transpose(0,2,1)),intersections-start[:,0])
            intersections=(old[ids]*np.c_[1.-uv.sum(1),uv][...,None]).sum(1)
        v=old
    n=1024
    img,mask=[cv2.resize(cv2.imread(str(plate/('scalp-'+stem+'.png'))),(n*2,n*2),interpolation=cv2.INTER_AREA)
              for stem in ('base','mask')]
    result=[]
    tiles=[]
    for i in [1,3]:
        def proj(q):return project(q,off,width,i,n)
        depth=raster(proj(v),tri,n)[2]
        pinna=raster(proj(v),tri[ears.pinna],n)[2]>=depth-.08
        pinna&=depth>-9000
        y,x=divmod(i,2)
        region=np.s_[y*n:y*n+n,x*n:x*n+n]
        image=img[region].copy()
        b,g,r=cv2.split(mask[region])
        growth=((b>155)&(g<105)&(r>155))
        inside=growth&pinna
        image[growth]=image[growth]*.70+np.array([44,206,244])*.30
        image[inside]=[91,45,250]
        edges=cv2.findContours(growth.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        cv2.drawContours(image,edges,-1,(63,220,255),2,cv2.LINE_AA)
        q=proj(roots)
        keep=q[:,2]>sample(depth,q[:,:2])-1.
        for point,bad in zip(np.rint(q[keep,:2]).astype(int),src[keep]):
            radius=1 if len(roots)>12000 else 3
            cv2.circle(image,tuple(point),6 if bad else radius,(13,20,255) if bad else (244,254,144),-1,cv2.LINE_AA)
        k=proj(intersections)
        for point in np.rint(k[k[:,2]>0,:2]).astype(int):
            cv2.circle(image,tuple(point),5,(56,43,251),2,cv2.LINE_AA)
        side=1-i//2
        center=(ears.bounds[side,0]+ears.bounds[side,1])*.5
        u,w=np.rint(proj(center)[:2]+[0,-49]).astype(int)
        # Allow a small off-centre crop without wrapping into the opposite edge.
        padded=cv2.copyMakeBorder(image,250,250,250,250,cv2.BORDER_REPLICATE)
        tiles.append(padded[w:w+500,u:u+500])
        result.append(dict(camera=i,pinnaPixels=int(pinna.sum()),maskOverEarPixels=int(inside.sum()),
                      percentCovered=round(100*int(inside.sum())/max(1,int(pinna.sum())),2)))
    return result,tiles


def publish(d,face,s,g,local,web,cloud):
    dest=web/'study'
    dest.mkdir()
    files={}

    def save(key,img):
        picture=img.convert('RGB')
        picture.thumbnail((1280,1280),Image.Resampling.LANCZOS)
        picture.info.clear()
        path=dest/(key+'.jpg')
        picture.save(path,quality=92,subsampling=0)
        files[key]=digest(path)

    def capture(key,file):
        with Image.open(d/'hair'/file) as image:
            save('hair-'+key,image)

    if s.volume:
        capture('views','views.png')
        save('hair-volume',Image.fromarray(s.volume.preview[:,:,::-1]))
        for key,image in observations(s.volume,g):
            save(key,Image.fromarray(image))
        if s.cfg['maps']:
            for key in ('normal','depth'):
                capture(key,'face-'+key+'.png')
    if s.cfg['growth']:
        capture('buzz','scalp-buzz.png')
        capture('mask','scalp-mask.png')
        from hair_skin import pack
        _,tiles=ear_views(face,d/'hair',s.v,s.tri,s.ears,cloud.positions[:,0],
                          s.ears.pinna[cloud.tri],np.empty((0,3)),pins=pack(cloud.tri,cloud.bary))
        for key,tile in zip(('hair-left','hair-right'),tiles):
            save(key,Image.fromarray(tile[:,:,::-1]))
    with Image.open(local/'fibres.png') as atlas:
        background=Image.new('RGB',atlas.size,'#b3babb')
        background.paste(atlas,mask=atlas.getchannel('A'))
        save('hair-cards',background)
    return files


def verify(web,files):
    """Return a fixed allowlist for packaging, rejecting unrecognised keys and stale images."""
    if not isinstance(files,dict) or not set(files)<=set(PLATES):
        raise ValueError('Unrecognised hair study')
    paths=[]
    for key,sha in files.items():
        path=web/'study'/(key+'.jpg')
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file() or digest(path)!=sha:
            raise ValueError('Missing or changed hair study '+key)
        paths.append(path)
    return paths
