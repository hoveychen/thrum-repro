"""Measure off-axis ocular exposure on the actual exported glTF triangles.

Test both sides through blink and horizontal/vertical gaze on the neutral face
and selected performance samples. Report disconnected leaks and closed-lid area.
This is a geometry diagnostic. It does not evaluate the appearance of eyelids.
"""
from occlusion import ROOT,parse,raster
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
import cv2,json,sys,subprocess,argparse,hashlib

def data(subject,lod=0):
    folder=ROOT/'web/public/characters'/subject
    info=json.loads((folder/'asset.json').read_text())
    measure=folder/'fitting/index.json'
    if measure.exists():info['pupilSpanMm']=json.loads(measure.read_text())['ipd']
    from exported import joint_origins
    info['eyeCentres']=joint_origins(folder/f'lod{lod}.glb')
    meshes=dict(parse(folder/f'lod{lod}.glb',parts=['Face','EyeLeft','EyeRight','Lid margin']))
    extra=json.loads(subprocess.check_output(['node','--input-type=module','-e',"""
    import {frame,duration,peak,resolveMouth,gazePitch} from './web/performance.js'
    import {studyPoses} from './web/poses.js'
    const poses={}
    for(const k of ['Frown','Stretch','Smile','Compress','Speech'])
        poses[k]=frame(k,duration[k]*peak[k],1,"""+str(info['subject'].get('performance','standard')!='quiet').lower()+""").weights
    for(const k of ['closedSmile','gentle','full','laugh','stretch','anger','surprise','compress']){
        poses['hold.'+k]=resolveMouth({...studyPoses[k]})
        for(const side of ['Left','Right'])for(const q of (k==='compress'?[0,.2,.4,.6,.8,.9,.95,1]:[.5,.9,1])){
            poses['wink.'+k+'.'+side+'.'+q]=resolveMouth({...studyPoses[k],['eyeBlink'+side]:q})
        }
    }
    const turns=JSON.parse(process.argv[1])
    for(const w of Object.values(poses))w._pitch=gazePitch(w,turns)
    console.log(JSON.stringify(poses))
    """,json.dumps(info.get('ocular',{}).get('pitchByPose',{}))],cwd=ROOT))
    return info,meshes,extra


def margin_measurements(info,meshes,issues):
    """Measure the exported wet rim as well as naked orbital coverage.

    A watertight socket can still show a large inner turn from the side.
    Exclude lashes from these geometric measurements. A labelled profile
    may include the lashes, so the areas are diagnostic, not pass targets.
    """
    from scipy.spatial import cKDTree
    F,Q,shapes=meshes['Face']
    rim,tr,moves=meshes['Lid margin']
    n=len(rim)//8
    if n not in (28,56) or len(rim)!=8*n:raise ValueError('Unrecognized lid strips')
    outer=np.r_[0:n,4*n:5*n]
    scale=info.get('pupilSpanMm',62.5)/info['ipd']
    dist,indices=cKDTree(F).query(rim[outer])
    error=float(dist.max()*scale)
    for k in set(shapes)|set(moves):
        a=shapes[k][indices] if k in shapes else 0
        b=moves[k][outer] if k in moves else 0
        error=max(error,float(np.linalg.norm(a-b,axis=1).max()*scale))
    if error>.005:issues.append(dict(sample='lining attachment',maxGapMm=error))
    report={'attachmentMm':round(error,7)}
    yaw,pitch=info.get('ocular',{}).get('gaze',[0.,.016])
    size=516
    rate=14
    for side,sign in [('Left',1),('Right',-1)]:
        origin=info['eyeCentres']['Eye'+side]
        globe,tri,_=meshes['Eye'+side]
        eye=(globe-origin)*scale
        rot=Rotation.from_euler('XYZ',[-pitch,yaw-.022*sign,0]).as_matrix()
        wet=(rim-origin)*scale
        face=(F-origin)*scale
        # The last strip turns away from the lid below the sclera.
        deep=(tr%(4*n)).min(1)>=2*n
        horizontal=wet[tr,0].mean(1)*sign
        medial=(horizontal<-6.)&(horizontal>-21.)
        sidewall=deep&medial
        report[side]={}
        for deg in (0,45,75,90):
            view=Rotation.from_euler('y',-sign*deg,degrees=True).as_matrix()
            def project(p,t):
                clip=(p@view.T)*[rate,-rate,1]+[size/2,size/2,0]
                hit,_,z=raster(clip,t,size)
                return hit,z
            _,skin=project(face,Q)
            _,cap=project(eye@rot.T,tri)
            hit,wall=project(wet,tr)
            exposed=(wall>skin)&(wall>cap)&(hit>=0)
            report[side][str(deg)]=dict(
                visibleGlobeMm2=round(float((cap>np.maximum(skin,wall)).sum())/rate**2,3),
                liningMm2=round(float(exposed.sum())/rate**2,3),
                medialReturnMm2=round(float((exposed&sidewall[hit]).sum())/rate**2,3))
    return report

def swept_margin(info,meshes,side,issues,steps=37):
    """Check separately sampled paths on the exported skin, including UV splits.

    The solver guards inner loops before splitting the two eyelids. Here we
    test the complete socket after export on another set of time intervals.
    """
    from lid_return import paths,positions
    from swept import contacts
    v,t,d=meshes['Face']
    origin=info['eyeCentres']['Eye'+side]
    scale=info.get('pupilSpanMm',62.5)/info['ipd']
    xyz=(v-origin)*scale
    near=np.all(abs(xyz)<[20.,12.,24.],axis=1)
    faces=t[near[t].any(1)]
    ids,remap=np.unique(faces,return_inverse=True)
    _,keep,idx=np.unique(xyz[ids],axis=0,return_index=True,return_inverse=True)
    ids=ids[keep]
    faces=idx[remap].reshape((-1,3))
    weights,segments,names=paths(side,steps)
    motion=positions(xyz[ids],{k:a[ids]*scale for k,a in d.items()},weights)
    crossed=contacts(motion,faces,segments)
    for i in np.flatnonzero(crossed.any(1)):
        key,start=names[i]
        issues.append(dict(side=side,sample=key,interval=[start/steps,(start+1)/steps],
                           facets=int(crossed[i].sum())))
    return dict(intervals=len(segments),vertices=len(ids),triangles=len(faces),
                paths=len(segments)//steps,flagged=int(crossed.any(1).sum()))


def contact_loop(p,tr,c):
    """Follow the attachment edge in triangle order, independent of vertex IDs."""
    n=len(p)//8
    block=min((0,4*n),key=lambda j:np.linalg.norm(p[j:j+n].mean(0)-c))
    u=np.arange(n)+block
    pairs=np.c_[tr.ravel(),np.roll(tr,-1,1).ravel()]
    edges=pairs[np.isin(pairs,u).all(1)]
    chain=[block]
    for _ in range(n):
        links=edges[edges[:,0]==chain[-1],1]
        if len(links)!=1:raise ValueError('Broken or branched lid contact')
        chain.append(links[0])
    if len(set(chain))!=n or chain[-1]!=block:raise ValueError('Incomplete lid contact loop')
    return np.array(chain[:-1])


def lid_separation(rim):
    """Match the two polylines at every vertex of either closed margin.

    The lower arc has extra subdivisions at the inner corner. Normalized
    arc length accounts for this without assuming either ring's start ID.
    """
    ring=np.roll(rim,-rim[:,0].argmin(),axis=0)
    split=ring[:,0].argmax()
    if not 0<split<len(ring)-1:raise ValueError('Degenerate lid margin')
    def length(points):
        u=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        if u[-1]<1.e-6:raise ValueError('Collapsed contact edge')
        return u/u[-1],u[-1]
    a,b=ring[:split+1],np.vstack([ring[0],ring[:split-1:-1]])
    x,L=length(a)
    y,R=length(b)
    u=np.unique(np.r_[x,y])
    def at(v,points):return np.array([np.interp(u,v,d) for d in points.T]).T
    gap=np.linalg.norm(at(x,a)-at(y,b),axis=1)
    return float(gap.max()),float(.5*(L+R)*np.trapezoid(gap,u))


def closure_seams(info,meshes,side,cases,issues):
    origin=info['eyeCentres']['Eye'+side]
    scale=info.get('pupilSpanMm',62.5)/info['ipd']
    p,tr,morph=meshes['Lid margin']
    idx=contact_loop(p,tr,origin)
    rows={}
    for key,w in cases.items():
        if w.get('eyeBlink'+side,0.)<.998:continue
        pos=p[idx]-origin+sum((morph[k][idx]*a for k,a in w.items()if k in morph),np.zeros((len(idx),3)))
        peak,area=lid_separation(pos*scale)
        rows[key]=dict(maxGapMm=round(peak,6),stripMm2=round(area,6))
        # Match the attachment tolerance and check the whole strip in 3D
        # even when an overhanging cheek hides the gap from the cameras.
        if peak>.005 or area>.20:issues.append(dict(side=side,sample=key,**rows[key]))
    return rows


def closed_coverage(eye,tri,skin,faces,cam,rate):
    def depth(v,f):
        size=41*rate
        projected=(v@cam.T)*[rate,-rate,1]+[size*.5,size*.5,0]
        return raster(projected,f,size)[2]
    return float((depth(eye,tri)>depth(skin,faces)).sum())/rate**2


def test(subject,angles=(0,48,74,90),step=9,lod=0):
    info,meshes,extra=data(subject,lod)
    from lid_edge import sweep
    tangent=sweep(info,meshes,extra) if info.get('orbital') else {}
    F,Q,shapes=meshes['Face']
    gaze=info.get('ocular',{}).get('gaze',[0.,.016])
    issues=[]
    margin=margin_measurements(info,meshes,issues)
    motion={side:swept_margin(info,meshes,side,issues) for side in ('Left','Right')} if info.get('orbital') else {}
    samples=0
    levels={}
    stable={}
    closure={}
    supersampled=[]
    for side,sign in [('Left',1),('Right',-1)]:
        origin=info['eyeCentres']['Eye'+side]
        scale=info.get('pupilSpanMm',62.5)/info['ipd']
        v=(F-origin)*scale
        # A profile ray from the rear hemisphere can hit the temple well
        # beyond a 29 mm socket patch on broad faces. Use all occluders.
        # The rasterizer clips off-screen triangles in camera space.
        q=Q
        globe,tri,_=meshes['Eye'+side]
        globe=(globe-origin)*scale
        cases={}
        for i,k in enumerate(['','eyeLookOut','eyeLookIn','eyeLookUp','eyeLookDown']):
            for blink in np.linspace(0,1,step if i<3 else 3):
                weights={'eyeBlink'+side:blink}
                if k:weights[k+side]=1.
                cases[k+'@'+str(round(float(blink),3))]=weights
        if not info.get('orbital'):extra={k:w for k,w in extra.items() if '.' not in k}
        cases.update(extra)
        closure[side]=closure_seams(info,meshes,side,cases,issues)
        # Compare actual skin positions surrounding the eye left open by a wink.
        # This catches a shared corrective changing the other eyelid even when
        # the closed lid itself is watertight.
        region=(np.abs(v-[0,0,8])<[14,6,11]).all(1)
        if not region.any():raise RuntimeError('No vertices around eye '+side)
        local={k:a[region]*scale for k,a in shapes.items() if np.any(a[region])}
        for key,w in extra.items():
            if not key.startswith('wink.'):continue
            _,pose,active,fraction=key.split('.',3)
            if active==side:continue
            still=extra['hold.'+pose]
            delta=sum((w.get(k,0)-still.get(k,0))*a for k,a in local.items())
            shift=float(np.max(np.linalg.norm(delta,axis=1)))
            stable[side+'.'+pose]=round(max(stable.get(side+'.'+pose,0),shift),5)
            if shift>.05:issues.append(dict(side=side,sample=key,shiftMm=round(shift,5)))
        size=328
        rate=8
        for deg in angles:
            cam=Rotation.from_euler('y',-sign*deg,degrees=True).as_matrix()
            def surface(xy,tr):
                clip=(xy@cam.T)*[rate,-rate,1]+[size/2,size/2,0]
                return raster(clip,tr,size)[2]
            eyes={}
            for key,weights in cases.items():
                def get(k):return weights.get(k+side,0.)
                yaw=gaze[0]+sign*((get('eyeLookOut')-get('eyeLookIn'))*.28-.022)
                pitch=-(get('eyeLookUp')-get('eyeLookDown'))*.21-gaze[1]-weights.get('_pitch',0.)
                if (yaw,pitch) not in eyes:
                    rot=Rotation.from_euler('XYZ',[pitch,yaw,0]).as_matrix()
                    eyes[yaw,pitch]=surface(globe@rot.T,tri)
                skin=v+sum(scale*val*shapes[k] for k,val in weights.items() if k in shapes)
                seen=(eyes[yaw,pitch]>surface(skin,q)).astype('B')
                n,lab,stat,_=cv2.connectedComponentsWithStats(seen)
                areas=np.sort(stat[1:,cv2.CC_STAT_AREA])[::-1]/(rate*rate)
                closed=get('eyeBlink')>.998
                other=float(areas[1:].sum())
                area=float(areas.sum())
                if closed and area>.10:
                    # A near-horizontal seam can cover a single row of
                    # pixel centres. Recheck at two different sample pitches
                    # and require both to satisfy the original area limit.
                    rot=Rotation.from_euler('XYZ',[pitch,yaw,0]).as_matrix()
                    fine=[closed_coverage(globe@rot.T,tri,skin,q,cam,r) for r in (31,32)]
                    supersampled.append(dict(side=side,deg=deg,sample=key,
                        areaMm2={str(r):round(v,6) for r,v in zip((rate,31,32),[area,*fine])}))
                    area=max(fine)
                if (closed and area>.20) or other>.35 or (get('eyeBlink')==0 and seen.sum()==0 and key=='@0.0'):
                    issues.append({'side':side,'deg':deg,'sample':key,'visible':round(area,3),'satellite':round(other,3)})
                samples+=1
                if key=='@0.0' or key=='@1.0':
                    levels[side+str(deg)+key]=round(area,3)
    print(subject,'frames',samples,'flags',len(issues),'front/profile open',levels.get('Left0@0.0'),levels.get('Left90@0.0'),flush=True)
    if issues:print(issues[:6])
    with (ROOT/'web/public/characters'/subject/f'lod{lod}.glb').open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(glb=digest,lod=lod,samples=samples,areas=levels,margin=margin,swept=motion,tangent=tangent,closure=closure,supersampled=supersampled,openEyeShiftMm=stable,flags=issues)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--out',type=Path,default=ROOT/'.cache/eye-coverage.json')
    a.add_argument('--step',type=int,default=9)
    a.add_argument('--lod',type=int,choices=[0,1,2],default=0)
    o=a.parse_args()
    result={name:test(name,step=o.step,lod=o.lod) for name in o.names}
    o.out.parent.mkdir(parents=True,exist_ok=True)
    o.out.write_text(json.dumps(result,indent=2))
    if any(v['flags'] for v in result.values()):sys.exit(1)
