"""Find doubled ear relief or projected colour adjacent to the real ear.

Report *where* to inspect on a mixed-pose, shader-independent pair of
Tangent and Albedo captures. A visible helix should retain structure.
High signals in the upper attachment or posterior scalp need a look in
clay before deciding whether a ridge is an artefact.
"""
import argparse,json,sys,hashlib
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from base import unit
from conform import conform
from pinna_capture import origin
from pinna_material import distance
from fitdata import glb_surface
from vault_mesh import midpoint
from raster import read,raster,interp
from shadow_review import ANGLES,flags
import shadow_edges


def camera(points,params,w,scale):
    target,az,el,span=params
    y,a=np.deg2rad([az,el])
    R=np.array([[np.cos(y),0.,-np.sin(y)],[np.sin(y)*np.sin(a),-np.cos(a),np.cos(y)*np.sin(a)],
                [np.sin(y)*np.cos(a),np.sin(a),np.cos(y)*np.cos(a)]])
    p=(points-target)@R.T
    perspective=1./(1.-p[:,2]*scale/1.7)
    p[:,:2]=p[:,:2]*perspective[:,None]*(w/span)+w*.5-.5
    return p,R


def signals(plate,skin,pitch):
    """Band-pass in image-space model mm. No lighting term is included."""
    def filtered(sigma):
        def blur(v):return cv2.GaussianBlur(v,(0,0),sigma*pitch)
        w=np.maximum(.0001,blur(skin))
        return blur(plate*skin[:,:,None])/w[:,:,None]
    return np.linalg.norm(filtered(.38)-filtered(1.86),axis=-1)


def strongest(values,m,pitch):
    if m.sum()<pitch**2*1.25:return
    def blur(a):return cv2.GaussianBlur(a.astype('f'),(0,0),.68*pitch)
    den=blur(m)
    peak=blur(values*m)/np.maximum(.68,den)
    peak[~m]=0.
    y,x=np.unravel_index(peak.argmax(),m.shape)
    return dict(p95=round(float(np.quantile(values[m],.95)),2),
                peak=round(float(peak[y,x]),2),pixel=[int(x),int(y)],area=round(m.sum()/pitch**2,1))


def measure(folder,name,fit=None,root=ROOT):
    base=root/'web/public/characters'/name
    info=json.loads((base/'asset.json').read_text())
    path=base/'lod0.glb'
    fit=fit or conform(name)
    a=folder/name
    spec=json.loads((a/'cameras.json').read_text())
    surface=glb_surface(fit,path,info)
    scale=info['ipd']/info['pupilSpanMm']
    eye=np.mean([v[0] for v in fit.eyes],0)
    v=(surface.v-eye)*100.
    t,n=surface.tri,surface.normal
    keyset={}
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    results={'glb':digest,'views':keyset,'files':{},'shadows':{},'shadowFiles':{}}
    for side,tag in [(-1,'right'),(1,'left')]:
        center,h=origin(fit,side)
        center=center+([0,fit.eye_y,fit.eye_z]-eye)*100.
        ids,_,d=distance(fit,side)
        if not np.array_equal(ids,surface.ids):
            raise ValueError('Ear control cage ordering does not match')
        # A newly subdivided edge has no exact match on the old cage.
        # Check positions on the shared vertices and interpolate distance
        # along each newly inserted edge, even where the helix folds back.
        native=(surface.stencil@fit.v[ids]-eye)*100.
        base=surface.stencil@d
        gap=np.linalg.norm(native-v[:len(native)],axis=1)
        sel=base<14.
        if not sel.any() or np.quantile(gap[sel],.95)>.25:
            raise ValueError('Ear geometry and captures do not match')
        geo=midpoint(base,surface.refined_edges)
        for key in [tag+str(i) for i in [0,10,20,45,88,121,145,163]]:
            names=[a/(key+'-'+mode+'.png') for mode in ('Tangent','Albedo')]
            if not all(p.is_file() for p in names):continue
            for path in names:
                results['files'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
            tang,albedo=[read(p).astype('f') for p in names]
            w=len(tang)
            pitch=w/spec[key][3]
            coords,R=camera(v,spec[key],w,scale)
            hit,bc,_=raster(coords,t,w)
            mask=hit>=0
            points=interp(np.c_[v-center,geo,n],t,hit[mask],bc[mask])
            rel=points[:,:3]
            x,y,z=rel.T
            d=points[:,3]
            facing=unit(points[:,4:])@R[2]
            for rot in ANGLES.get(key,()):
                label=f'{key}-key{rot}'
                paths=[a/f'{label}-{mode}.png' for mode in ('lit','clear')]
                if not any(path.is_file() for path in paths):continue
                region=shadow_edges.probe(mask,rel,d,facing,h,pitch)
                for path in paths:
                    results['shadowFiles'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
                lit,clear=map(read,paths)
                if lit.shape!=tang.shape or clear.shape!=lit.shape:raise ValueError('Mismatched lit ear frames')
                results['shadows'][label]=shadow_edges.measure(lit,clear,region,pitch)
            skin=mask.astype('f')
            T=signals(tang[:,:,:2],skin,pitch)
            C=signals(albedo/np.sqrt(3),skin,pitch)
            valid=(facing>.25)&(d<34.)
            tmp={}
            for region,zone in [
                ('upperJoin',(d>.4)&(d<18.)&(y>h*.31)&(y<h*.60)&(z>-.12*h)&(z<.43*h)),
                ('back',(d>4.)&(abs(y)<h*.5)&(z<.04*h)&(z>-.59*h)),
                ('below',(d>3.)&(y<-h*.49)&(y>-.82*h)&(abs(z)<h*.33)),
                ('ear',(d<.3)&(abs(y)<h*.45))]:
                allowed=np.zeros_like(mask)
                allowed[mask]=zone&valid
                allowed&=cv2.erode(skin,np.ones((7,7),'B'))>.99
                strength=strongest(T,allowed,pitch)
                if strength:
                    tmp[region]={'normal':strength,'albedo':strongest(C,allowed,pitch)}
            keyset[key]=tmp
    if not keyset:raise ValueError('Render paired Tangent and Albedo with check_scalp.py')
    if results['shadows']:results['shadowIssues']=flags(results['shadows'])
    return results


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('folder',type=Path)
    a.add_argument('--subjects',nargs='+',required=True)
    a.add_argument('--shadow-out',type=Path,help='Require all paired key views and export the shadow audit')
    opt=a.parse_args()
    report={}
    for name in opt.subjects:
        report[name]=result=measure(opt.folder,name)
        for key,sample in result['views'].items():
            print(name,key,' '.join(k+'='+str(m['normal']['peak']) for k,m in sample.items()),flush=True)
    (opt.folder/'ears.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if opt.shadow_out:
        checks={}
        for name,value in report.items():
            samples=value['shadows']
            checks[name]=dict(glb=value['glb'],samples=samples,files=value['shadowFiles'],issues=flags(samples))
            print(name,len(samples),'paired views',checks[name]['issues'])
        opt.shadow_out.parent.mkdir(parents=True,exist_ok=True)
        opt.shadow_out.write_text(json.dumps(checks,indent=2,allow_nan=False)+'\n')
        if any(c['issues'] for c in checks.values()):raise SystemExit('Inspect lit ear views')
