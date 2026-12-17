"""Measure the fitted posterior head and overlay both meshes on the capture."""
from pathlib import Path
import sys,json,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from skincam import prep,conform,tripo,normals,cv2,ANGLES,camera_matrix,project,raster,save,read,np,triangles,ROOT
from projector import Surface

def measure(who,out):
    fit=conform(who)
    head,neck=prep(fit)
    v,uv,t,img=tripo(fit)
    p=head.v.copy()
    n=normals(p,head.f)
    with Surface(v,t) as surface:hit,data=surface.rays(p,n,.58)
    behind=(p[:,2]<.13)&(p[:,1]>fit.eye_y-.42)&(n[:,2]<-.43)
    dist=abs(data[:,2])*100
    valid=behind&(hit>=0)
    report=dict(count=int(behind.sum()),hits=int(valid.sum()),unit='template mm',
                p50=round(float(np.median(dist[valid])),3),
                p95=round(float(np.percentile(dist[valid],95)),3),
                max=round(float(dist[valid].max()),3))
    frames=[]
    for key in ['face','west','back']:
        cam=camera_matrix(fit,ANGLES[key])
        frame=read(fit.d/'scan'/(key+'.png'))
        for mesh,clr in [((v,t),(28,167,245)),((p,triangles(head.f)),(255,41,95))]:
            points,indices=mesh
            q,b,z=raster(project(points,cam),indices,2048)
            cv2.drawContours(frame,cv2.findContours((q>=0).astype('B'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],-1,clr,6)
        frames.append(frame)
    save(out/(who+'-vol.jpg'),cv2.resize(np.hstack(frames),(2370,790),interpolation=cv2.INTER_AREA))
    print(who,report,flush=True)
    return report

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--out',type=Path,default=ROOT/'.cache/contours')
    o=a.parse_args()
    o.out.mkdir(exist_ok=True,parents=True)
    info={name:measure(name,o.out) for name in o.names}
    (o.out/'posterior.json').write_text(json.dumps(info,indent=2)+'\n')
