"""Lid margins, tear meniscus and tapered lashes bound to the fitted face loops."""
import numpy as np
from scipy.interpolate import CubicSpline
from anatomy import islands,subset,Mesh,bone_weight,ramp,unit

def inner_rim(mesh,center,radius):
    """Continue the actual open socket border under the globe's surface.

    Lashes attach to the exterior loop. The cut edge inside it must follow
    the same blend shapes while turning back to meet the eye. Otherwise a
    grazing camera can see through the narrow gap between the two surfaces.
    """
    pairs=np.c_[mesh.f.ravel(),np.roll(mesh.f,-1,1).ravel()]
    _,first,count=np.unique(np.sort(pairs,axis=1),axis=0,return_index=True,return_counts=True)
    boundary=pairs[first[count==1]]
    dist=np.linalg.norm(mesh.v-center,axis=1)
    edges=boundary[(dist[boundary]<.235).all(axis=1)]
    ids,edges=np.unique(edges,return_inverse=True)
    if len(ids) not in (28,56):raise ValueError('Unrecognized socket boundary')
    a,b=edges.reshape(-1,2).T
    # Three nested strips span the cut edge and the cornea. With closure
    # their entire cross section moves together. Construct the meniscus on
    # this wet edge, never on the outer loop that carries the lash roots.
    N=len(ids)
    q=np.vstack([np.stack([b,a,a+N,b+N],1)+k*N for k in range(3)])
    outer=mesh.v[ids]
    x,y,z=(outer-center).T
    local=x*np.sign(center[0])
    dx=np.abs(local[:,None]-local[None,:])
    hi=np.max(y[None,:]-.72*dx,axis=1)
    lo=np.min(y[None,:]+.72*dx,axis=1)
    bottom=ramp(.003,-.003,y-.5*(hi+lo))
    corner=ramp(-.073,-.114,local)
    tip=ramp(.144,.094,abs(x))
    roll=(.095+.905*bottom)*(.5+.5*tip)
    def wrap(p):
        d=p-center
        n=unit(d)
        # Carry the contact edge smoothly into a small tear lake medially.
        # Only the innermost edge intersects the sclera, even during gaze.
        inner=unit(d-[0.,0.,.012])*(radius[0]-.018)+center
        arc=roll*ramp(.002,.013,d[:,2])
        ridge=p+np.c_[.00048*n[:,0],.00145*arc,.00015+.00115*arc]
        wet=.851*p+.149*inner+np.c_[.00025*n[:,0],.00197*arc,-.00056*arc]
        return np.vstack([p,ridge,wet,inner])
    p=wrap(outer)
    deltas={k:wrap(outer+dv[ids])-p for k,dv in mesh.shapes.items()
            if np.any(np.abs(dv[ids])>1e-8)}
    # Vary pigmentation across the mucocutaneous junction. Keep the medial
    # crease translucent in appearance when viewed from the opposite side.
    intensity=(.182+.319*bottom+.39*corner)*(.112+.888*ramp(.128,.073,local))
    c=np.vstack([intensity*.89, intensity*1.04, intensity, .47*intensity])
    c[2:]+=corner*.213
    color=np.minimum(1.,c.reshape(-1,1)*[1.,.945,.94])
    return p,q,deltas,color

def lids(fit,head,joints,lod,doc):
    young=1-fit.cfg['age']
    doc.material('Lashes',np.array([.097,.064,.046])*(1.63-young*1.42),.71,double=True)
    measured=bool(fit.identity and 'neutral' in fit.studies)
    if measured:
        from lacrimal import lining,coordinates
        doc.material('Lid margin',[1.,1.,1.],.322,dict(base=lining(fit)),double=True)
    else:
        doc.material('Lid margin',[.454,.194,.154],.235,double=True)
    f,ft,tag=islands()
    ids=subset(f,ft,tag==0)[0]
    groups={k:[] for k in ('Lashes','Lid margin')}
    rng=np.random.default_rng(132)
    for center,radius,ring in fit.eyes:
        sign=np.sign(center[0])
        side='Left' if sign==1 else 'Right'
        groups['Lid margin'].append(inner_rim(head,center,radius))
        if lod==2:continue
        for upper in [True,False]:
            ix=np.searchsorted(ids,ring[np.r_[22:28,0:8] if upper else np.arange(22,6,-1)])
            if not lod and fit.identity:
                from palpebral import chart
                root=chart(head,ring,center,0)[6]
                ix=root[:27] if upper else root[-np.arange(31)]
            bind=head.v[ix]
            dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(bind,axis=0),axis=-1))]
            d=dist/dist[-1]
            def sample(u):
                # Interpolate on the edge that moves with the lash line.
                basis=np.stack([np.interp(u,d,v) for v in np.eye(len(d))],1)
                return basis@bind,{k:basis@a[ix] for k,a in head.shapes.items()
                                  if np.any(np.abs(a[ix])>1e-6)}
            count=(122 if upper else 53) if lod==0 else (53 if upper else 22)
            u=.15+((np.arange(count)+rng.random(count))/count)*(.789 if upper else .78)
            roots,deltas=sample(u)
            # Millimetre-scale variation in length, sweep, curl, implantation and taper.
            size=(.63+.45*rng.random(count))*(.36+.77*ramp(.11,.63,u)-.26*ramp(.81,1,u))
            size*=.063+.019*young if upper else .036+.006*young
            through=1 if upper else -1
            # Implant the stalks inside the margin. Alternate a shallow
            # second rank to avoid equally spaced, comb-like silhouettes.
            roots[:,1]+=through*rng.uniform(-.00092,.00236,count)
            roots[:,2]+=-.00115 if upper else -.00069
            t=np.linspace(0,1,5 if lod==0 and upper else 4)
            breadth=(.00049+.000344*rng.random(count))*(.795+.205*young if upper else .245+.258*young)
            width=breadth[:,None]*(1-.84*t**1.55)
            bundle=2*np.pi*u*(23 if upper else 12)
            sweep=sign*((u-.235)*.81+.089*np.sin(58*u)+rng.normal(0,.066,count))
            grouping=.0029*sign*np.sin(bundle)
            curl=sign*(.162*np.cos(1.7*bundle)-.203)
            lift=np.clip(rng.normal(.253+.181*young if upper else .53,.106,count),.112,.629)
            zcurve=rng.uniform(.72,.96,count)
            if measured:
                from eye_detail import shafts,group
                study=shafts(fit,side).get(upper)
                group(study,roots,center,upper,sign,size,lift,sweep,grouping,width)
            if measured and upper:
                # The outer fibres turn downward at the root before arcing
                # forwards. Strong raised groups in the portrait retain lift.
                local=sign*(roots[:,0]-center[0])*100.
                temporal=ramp(-3.1,10.88,local)
                support=ramp(.113,.64,(study or {}).get('contrast',.2))
                bend=.028+.069*(1.-support)+temporal*(.153-.064*support)
                lift*=.94+.28*support
                sweep+=sign*(.009+.046*temporal)
                size*=.927+.04*support
                width*=.802+.114*support
                from lash_angle import drape
                dip=drape(fit,sign,local,u,size)
                dip*=.807+.245*support
                sweep+=sign*(.09*dip-.026*temporal)
                width*=1.+.486*dip[:,None]
                zcurve*=1.-.21*dip
            if measured and not upper:
                width*=1.25
                lift*=1.34
            def strands(shut):
                dy=through*(t**1.78*lift[:,None]-(.132 if upper else .069)*t)
                if upper and measured:
                    arc=(bend[:,None]*t*(1.92-.92*t))
                    dy-=arc*(1.-shut)
                    shape=t**1.05*(2.29-1.80*t)
                    dy-=dip[:,None]*shape*(1.-shut)
                if upper:dy-=shut*t*(.83*lift[:,None]+.563)
                xb=size[:,None]*(sweep[:,None]*t+curl[:,None]*t*(1.-t))+grouping[:,None]*t
                if upper:xb+=sign*shut*size[:,None]*.16*(t**1.42)
                yb=size[:,None]*dy
                zb=size[:,None]*zcurve[:,None]*t*(1.06-.18*t)
                if upper:zb+=shut*.004*ramp(0.,.26,t)
                if upper and measured:
                    zb*=1.-.12*ramp(.13,.74,u)[:,None]
                    xb*=1.-shut*.26
                    yb*=1.-shut*.081
                if measured and not upper:zb*=.86
                p=roots[:,None,:]+np.stack([xb,yb,zb],-1)
                shift=np.stack([width,-width*sweep[:,None]*through,width*.32],-1)
                return np.stack((p-shift,p+shift),axis=2).reshape(-1,3)
            rest=strands(0)
            q=np.arange(count*len(t)*2).reshape(count,len(t),2)[:,:-1,0].ravel()
            q=np.stack([q,q+1,q+3,q+2],axis=1)
            targets={k:a.repeat(len(t)*2,axis=0) for k,a in deltas.items()}
            targets['eyeBlink'+side]+=strands(1)-rest
            intensity=rng.uniform(.68,1.62,count)
            color=np.repeat(np.minimum(1,intensity[:,None]*[.78,.65,.59]),len(t)*2,axis=0)
            groups['Lashes'].append((rest,q,targets,color))
    result=[]
    for name,pieces in groups.items():
        if not pieces:continue
        total=0;faces=[]
        for v,q,d,c in pieces:
            faces.append(q+total)
            total+=len(v)
        q=np.vstack(faces)
        active=sorted(set(k for _,_,d,_ in pieces for k in d))
        targets={k:np.vstack([d.get(k,np.zeros_like(v)) for v,_,d,_ in pieces]) for k in active}
        uv=np.zeros((total,2))
        colors=np.vstack([c for _,_,_,c in pieces])
        if measured and name=='Lid margin':
            uv=np.vstack([coordinates(piece[0],eye[0]) for piece,eye in zip(pieces,fit.eyes)])
            colors=np.clip(1.47*colors,0.,1.)
        result.append(Mesh(name,np.vstack([v for v,_,_,_ in pieces]),q,uv,q,
                           name,bone_weight(joints,total),targets,colors=colors))
    return result
