"""Publish registered photos, per-camera residuals and measured glTF motion.
All inputs are local. The viewer never needs the service credentials, vertex
files, internal cache, full resolution source images or the face detector.
"""
import json,sys,hashlib,subprocess
import multifit,virtual_camera
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from base import ROOT,ramp,unit,normals
from raster import read,raster,interp
from conform import conform,mirror
from multifit import Observation,Surface,N,SITES,external,reduce_img,HELD
from character_fit import clean,value
from fit_capture import CAMERAS
from exported import parse
from virtual_camera import setup

def save(path,image,quality=92):
    image=np.clip(image,0,255).astype('B')
    Image.fromarray(image).save(path,quality=quality,subsampling=0)

def save_json(path,doc):
    data=json.dumps(clean(doc),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
    path.with_suffix('.tmp').write_text(data)
    path.with_suffix('.tmp').replace(path)

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def glb_surface(fit,src,info):
    """Undo the exporter scale and UV seam splits using the original triangle order.

    This includes the post-subdivision lid wrap and final lip contact pass.
    Shape channels are at zero. Never use a fresh camera alignment or move the
    neck exclusion plane to match the delivered result.
    """
    s=Surface(fit)
    v,t,n=dict(parse(src,['Face'],neutral=True))['Face']
    count=s.sample_count=len(s.v)
    # Keep the parent edges so diagnostics can interpolate measured fields
    # onto the exact exported vertices, including adaptive ear refinement.
    s.refined_edges=np.empty((0,2),dtype=int)
    if info.get('surfaceRefinement') in ('vault-v1','vault-v2','vault-v3','vault-v4'):
        from vault_mesh import selection,split
        cap=info.get('vaultBudget') if info['surfaceRefinement']!='vault-v1' else None
        patch=fit if info['surfaceRefinement'] in ('vault-v3','vault-v4') else None
        s.tri,edges=split(s.tri,count,selection(s.v,s.tri,fit.eye_y,cap,patch,roll=info['surfaceRefinement']=='vault-v4'))
        s.refined_edges=edges
        count+=len(edges)
    if t.shape!=s.tri.shape:raise ValueError('Expected the undecimated master face topology')
    inverse=np.full(len(v),-1)
    inverse[t]=s.tri
    if not np.array_equal(inverse[t],s.tri):
        raise ValueError('Unrecognised face triangulation')
    order=np.zeros(count,int)
    order[s.tri]=t
    if not np.allclose(v[order][s.tri],v[t],atol=1.e-7):
        raise ValueError('Position mismatch at a UV seam')
    meter=info['ipd']/(fit.cfg.get('pupilSpanMm',62.5)/100.)
    eye=np.mean([p for p,_,_ in fit.eyes],0)
    s.v=(v[order]-np.array(info['eye']))/meter+eye
    s.normal=unit(n[order])
    from capture_lens import lens
    view=lens(fit)
    if view:s.v,s.normal=view.undo(s.v,s.normal)
    s.cut=fit.identity['registration'].get('cutMm',100*s.cut)*.01
    if np.median(np.linalg.norm(s.v[:s.sample_count]-s.stencil@s.base,axis=1))>.0005:
        raise ValueError('Export scale or vertex correspondence disagrees with calibration')
    return s

def evidence_digest(fit,src):
    # File content, never timestamps, controls reuse of fitted images. Include
    # the delivered geometry, fit, camera code and source studies. Do not retain
    # the old overlays when a build changes only an artist override.
    from review import fingerprint
    # Match the replay inventory, including the public form of Studio receipts.
    # An unrelated paint study or private job ID cannot change a camera overlay.
    key,_=fingerprint(fit.d)
    h=hashlib.sha256(bytes.fromhex(key))
    compact=(getattr(fit,'identity',None) or {}).get('captureMode')=='compact'
    identity=('compact-fit.json','compact-neutral.json') if compact else ('identity.json','neutral-fit.json')
    evidence=[src,Path(__file__),Path(multifit.__file__),Path(virtual_camera.__file__),
              *(fit.d/key for key in identity)]
    for p in evidence:
        h.update(p.name.encode())
        h.update(bytes.fromhex(sha(p)))
    return h.hexdigest()

def calibration(fit,folder,src,info):
    """Compare the exported surface against each registered camera in its own pixels.
    The whole scan is for inspection. Held views are withheld from the extra
    neutral adjustment, not from preparation of the Tripo prior or textures.
    """
    s=glb_surface(fit,src,info)
    stats={}
    for key in ('front',*CAMERAS):
        is_front=key=='front'
        photo=fit.d/'front.png' if is_front else fit.d/'scan'/(key+'.png')
        if not photo.is_file():continue
        obs=Observation(fit,key)
        initial=fit.identity['registration']['initial'][key]
        obs.freeze(initial)
        meta=obs.equations(s,False)
        pos=obs.project(s.v)
        tri,bc,z=raster(pos,s.tri,N)
        visible=tri>=0
        mask=external(visible)
        img=reduce_img(photo)
        file=folder/(key+'-capture.jpg')
        save(file,img,95)
        files=['capture']
        for field in ('depth','normal','mask'):
            source=photo.with_name(('' if is_front else key+'-')+field+'.png')
            if source.is_file():
                save(folder/(key+'-'+field+'.jpg'),reduce_img(source))
                files.append(field)
        # Work only in pixels occupied by the face in both images.
        compare=visible&(obs.sdf>2)
        patch=unit(interp(s.normal,s.tri,tri[compare],bc[compare]))@obs.r.T
        xyz=interp(s.v,s.tri,tri[compare],bc[compare])
        shade=np.clip(.54+.29*patch[:,2]+.16*patch[:,1]-.12*patch[:,0],.1,.95)
        valid=(patch[:,2]>.38)&(xyz[:,1]>obs.origin+s.cut)
        blank=np.full((N,N,3),[26,34,37],dtype='B')
        blank[compare]=shade[:,None]*[176,184,179]
        if obs.normal is not None:
            dot=np.clip((obs.normal[compare]*patch).sum(1),-1.,1.)
            angle=np.rad2deg(np.arccos(dot))
            lut=np.array([[45,102,108],[87,184,166],[227,202,119],[233,103,67],[165,53,60]])
            rgb=np.stack([np.interp(angle,[0,12,24,39,58],channel) for channel in lut.T],1)
            residual=blank.copy()
            colors=residual[compare]
            colors[valid]=rgb[valid]*(.64+.44*shade[valid,None])
            residual[compare]=np.clip(colors,0,255)
            save(folder/(key+'-error.jpg'),residual)
            files.append('error')
        actual=(111,236,205);reference=(255,174,94)
        guide=(img.astype('f')*.60+[8,11,14]).astype('B')
        for q,col in [(obs.mask,reference),(mask,actual)]:
            cont=cv2.findContours(np.uint8(q),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
            cv2.drawContours(guide,cont,-1,col,2,cv2.LINE_AA)
        if obs.lm is not None:
            for vertex,landmark in SITES+[(mirror()[7191],61),(mirror()[7086],98)]:
                idx=s.local[vertex]
                if idx<0 or landmark not in meta.get("landmarkIds",[]):continue
                a,b=(tuple(np.rint(q).astype(int)) for q in (obs.lm[landmark],pos[idx,:2]))
                cv2.line(guide,a,b,(244,244,237),1,cv2.LINE_AA)
                cv2.circle(guide,a,5,reference,2,cv2.LINE_AA)
                cv2.circle(guide,b,3,actual,-1,cv2.LINE_AA)
        save(folder/(key+'-outline.jpg'),guide,96)
        files.append('outline')
        stats[key]={**meta,'layers':files,'before':fit.identity['registration']['initial'][key]}
    return stats

def comparisons(fit,folder):
    """The same crop transform is used by scripts/matched.py and the viewer."""
    eyes=(np.mean([eye[0] for eye in fit.eyes],0)-[0,fit.eye_y,fit.eye_z])*100.
    captures={}
    for k,item in fit.studies.items():
        cams={}
        for camera in ('front','oblique','profile'):
            shots={}
            source=None
            for view,w,h in [('face',960,1200),('mouth',992,652),('eyes',1040,524)]:
                obs=setup(fit,k,view,w,h,camera)
                if obs is None:continue
                file,transform,target,R,s=obs
                if source is None:source=read(file)
                img=cv2.warpAffine(source,transform,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
                name=f'pose-{k}-{camera}-{view}.jpg'
                save(folder/name,img,94)
                shots[view]=[name,w,h,np.round(target-eyes,5).tolist(),round(w/s,5),float(np.arctan2(R[2,0],R[2,2]))]
            if shots:cams[camera]=shots
        captures[k]=cams
    return captures

def sweeps(count=25):
    query="""import {studyFrame,studyPoses} from './web/poses.js'
import {resolveMouth} from './web/performance.js'
let bank={}
for(const key of Object.keys(studyPoses)){
  bank[key]=Array.from({length: key==='neutral'?1:Number(process.argv[1])},
    (_,i)=>resolveMouth(studyFrame(key,i/(Number(process.argv[1])-1))))
}
console.log(JSON.stringify(bank))"""
    return json.loads(subprocess.check_output(['node','--input-type=module','-e',query,str(count)],cwd=ROOT))

def moving(data,w):
    vertices,tri,morph=data
    return vertices+sum(morph[k]*a for k,a in w.items() if k in morph)

def trace(fit,src,info):
    scale=fit.cfg.get('pupilSpanMm',62.5)/info['ipd']
    eyes=(np.mean([eye[0] for eye in fit.eyes],0)-[0,fit.eye_y,fit.eye_z])*100.
    origin=np.array(info['eye'])-eyes/scale
    home=(fit.dental_origin-[0,fit.eye_y,fit.eye_z])*100.
    meshes={}
    for name,(v,t,m) in parse(src,['Face','Mouth','Teeth','Gingiva','Tongue']):
        p=(v-origin)*scale-home
        if name=='Face':
            near=(abs(p)<[62,68,72]).all(1)
            t=t[near[t].any(1)]
            ids,local=np.unique(t,return_inverse=True)
            t=local.reshape(-1,3)
            p=p[ids]
            m={k:a[ids] for k,a in m.items()}
        meshes[name]=(p,t,{k:scale*a for k,a in m.items() if np.any(a)})
    teeth=meshes['Teeth']
    low=np.linalg.norm(teeth[2]['jawOpen'],axis=1)>.0001
    front=np.where(low&(abs(teeth[0][:,0])<3.6))[0]
    inc=front[np.argmax(teeth[0][front,1])]
    floor=low[teeth[1][:,0]]
    face=meshes['Face']
    size=504;H=368;S=6.;center=np.array([size/2,143,0])
    def sample_mesh(name,v):
        q,bc,z=raster(v*[S,-S,1]+center,meshes[name][1],size,H)
        return q,bc,z
    # Bind the neutral colour boundary to visible triangles in the final
    # glTF. Follow material points through the animation, even at a closed seal.
    q,bc,z=sample_mesh('Face',face[0])
    m=fit.studies['neutral']['mouth']
    xx=np.linspace(m['left'],m['right'],41)[16:25]
    bound=np.array(m['lips'])[[0,1,2,3],16:25]
    x,y=np.rint((np.c_[np.tile(xx,4),bound.ravel()]-home[:2])*[S,-S]+center[:2]).astype(int).T
    # The photographed seam can be subpixel-thin or slightly parted.
    # Attach each marker to skin on its own side of the slit.
    row=np.repeat(np.arange(4),len(xx))
    for step in range(round(1.5*S)):
        missing=q[y,x]<0
        if not missing.any():break
        y[missing]+=np.where(row[missing]<2,-1,1)
    if np.any(q[y,x]<0):raise RuntimeError('Neutral lip marker farther than 1.5 mm from skin')
    fixed=q[y,x],bc[y,x]
    sampled=sweeps()
    result={}
    for key,item in fit.studies.items():
        mouth=item['mouth']
        frames=[]
        for w in sampled[key]:
            layers=[]
            for name in ('Face','Mouth','Teeth','Gingiva','Tongue'):
                v=moving(meshes[name],w)
                hit,bary,depth=sample_mesh(name,v)
                layers.append(depth)
                if name=='Face':
                    borders=interp(v,face[1],*fixed)[:,1].reshape(4,-1)
                if name=='Teeth':
                    mandibular=(hit>=0)&floor[hit]
                    point=v[inc]
            which=np.argmax(layers,axis=0)
            cavity=which>0
            enamel=which==2
            cols=np.rint((xx-home[0])*S+center[0]).astype(int)
            narrow=cavity[:,cols]
            valid=narrow.any(0)
            up=np.where(valid,(center[1]-narrow.argmax(0))/S,0.)
            lo=np.where(valid,(center[1]-H+1+narrow[::-1].argmax(0))/S,0.)
            top=float(np.median((enamel&~mandibular)[:,cols].sum(0))/S)
            low_h=float(np.median((enamel&mandibular)[:,cols].sum(0))/S)
            # In a closed mouth the aperture has no measurable height.
            # Follow the same material point at the neutral contact edge.
            contact=.5*(borders[1]+borders[2])
            upper=np.median(borders[0]-np.where(valid,up,contact))
            lower=np.median(np.where(valid,lo,contact)-borders[3])
            gap=np.median(up-lo)
            frames.append([gap,top,low_h,upper,lower,*list(point[1:])])
        edge=np.array(mouth['lips'])[:,16:25]
        target=[mouth['aperture'],mouth.get('exposure') if fit.identity.get('captureMode')=='compact' else mouth.get('exposure') or 0.,None,
                np.median(edge[0]-edge[1]),np.median(edge[2]-edge[3])]
        region=mouth.get('regions',{}).get('mandible')
        if pair:=mouth.get('pairedEnamel'):
            target[1:3]=[pair['upperMm'],pair['lowerMm']]
        if region:
            mid=np.array(region)
            sel=mid[abs(mid[:,0])<5.]
            if len(sel):target[2]=np.median(sel[:,1]-sel[:,2])
        result[key]=dict(target=target,frames=np.round(frames,3).tolist(),
                         coverage=mouth['confidence'],error=item['alignmentMm'])
    point0=teeth[0][inc]
    return result,point0,eyes,home


def bind_contact(folder,data=None):
    """Attach the verified LOD0 result to the studies of this exact mesh."""
    path=folder/'index.json'
    if data is None:
        if not path.is_file():return
        data=json.loads(path.read_text())
    check=folder/'contact.json'
    qa=json.loads(check.read_text()) if check.is_file() else {}
    data['contact']=qa if (data.get('glb') and qa.get('glb')==data['glb'] and
                           qa.get('lod')==0 and qa.get('poseCount',0)>0 and
                           isinstance(qa.get('intersections'),dict)) else None
    save_json(path,data)


def publish(name,fast=False,info=None):
    fit=conform(name)
    if not fit.identity:
        print(name,'No registered studies')
        return
    root=ROOT/'web/public/characters'/name
    folder=root/'fitting'
    folder.mkdir(exist_ok=True,parents=True)
    src=root/'lod0.glb'
    if info is None:info=json.loads((root/'asset.json').read_text())
    path=folder/'index.json'
    old=json.loads(path.read_text()) if fast and path.exists() else {}
    digest=evidence_digest(fit,src)
    if old.get('evidence')!=digest:old={}
    if old:
        expected=[q[0] for views in old['captures'].values() for group in views.values() for q in group.values()]
        expected+=[key+'-'+layer+'.jpg' for key,scan in old['scans'].items() for layer in scan['layers']]
        if any(not (folder/f).is_file() for f in expected):old={}
    studies=old.get('captures') or comparisons(fit,folder)
    scans=old.get('scans') or calibration(fit,folder,src,info)
    print(name,len(studies),'expressions',len(scans),'scan views',flush=True)
    metrics,origin,eyes,home=trace(fit,src,info)
    ident=fit.identity
    axes=ident['regions']['jaw']
    prior=ident['registration']['iterations'][0]['holdout']
    current=multifit.summary({k:v for k,v in scans.items() if k in HELD})
    hinge=np.array(value(fit,'jaw.hinge'))
    # Place the transverse virtual hinge at the measured mandibular width.
    hinge[0]=.5*value(fit,'jaw.width')
    data=dict(format=1,evidence=digest,captures=studies,scans=scans,metrics=metrics,glb=sha(src),
        ipd=fit.cfg.get('pupilSpanMm',62.5),eyePosition=eyes,anchor=home-eyes,
        hinge=hinge,glide=value(fit,'jaw.glide'),degrees=value(fit,'jaw.angle'),
        incisor=origin,trajectory=axes['trajectory']['value'],
        dimensions=ident['regions'],crosscheck=[prior,current])
    bind_contact(folder,data)
    print(name,'fitting assets',round(sum(p.stat().st_size for p in folder.iterdir())/1.e6,1),'MB',flush=True)
    info['fitting']={'cameras':len(scans),'poses':len(metrics),'glb':data['glb']}
    from studies import commit
    commit(root/'asset.json',json.dumps(info,indent=2))
    return data

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='+')
    parser.add_argument('--metrics-only',action='store_true')
    opt=parser.parse_args()
    for name in opt.names:publish(name,opt.metrics_only)

