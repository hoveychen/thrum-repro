"""Common intermediate mesh. Vertex skin data and blendshape deltas live in the same frame."""
from base import *
from dataclasses import dataclass,field

@dataclass
class Mesh:
    name:str
    v:np.ndarray
    f:np.ndarray
    uv:np.ndarray
    ft:np.ndarray
    material:str
    w:np.ndarray
    shapes:dict=field(default_factory=dict)
    custom_n:np.ndarray=None
    colors:np.ndarray=None
    normal_faces:np.ndarray=None
    def subd(self):
        M,f=catmull(len(self.v),self.f)
        U,ft=catmull(len(self.uv),self.ft,False)
        return Mesh(self.name,M@self.v,f,U@self.uv,ft,self.material,M@self.w,{k:M@x for k,x in self.shapes.items()},colors=None if self.colors is None else M@self.colors)
    def take(self,choose):
        i,t,f,ft=subset(self.f,self.ft,choose)
        return Mesh(self.name,self.v[i],f,self.uv[t],ft,self.material,self.w[i],{k:a[i] for k,a in self.shapes.items()},self.custom_n[i] if self.custom_n is not None else None,None if self.colors is None else self.colors[i])
    def split(self):
        pairs,ix=np.unique(np.stack((self.f.ravel(),self.ft.ravel()),axis=1),axis=0,return_inverse=True)
        return pairs[:,0],pairs[:,1],triangles(ix.reshape(self.f.shape))
    def frame(self):
        vi,ui,f=self.split()
        pos=self.v[vi]
        uv=self.uv[ui]
        n=(self.custom_n if self.custom_n is not None else normals(self.v,self.f))[vi]
        a,b,c=f.T
        p=pos[b]-pos[a];q=pos[c]-pos[a]
        ds,dt=(uv[b]-uv[a]).T
        es,et=(uv[c]-uv[a]).T
        det=ds*et-dt*es
        tangent=unit(p*et[:,None]-q*dt[:,None])*np.sign(det[:,None])
        bitangent=unit(q*ds[:,None]-p*es[:,None])*np.sign(det[:,None])
        tt=np.zeros_like(pos);bb=np.zeros_like(pos)
        for i in f.T:
            np.add.at(tt,i,tangent)
            np.add.at(bb,i,bitangent)
        tt-=n*(tt*n).sum(1,keepdims=True)
        # A UV island can collapse at a pole or run into a clamp at its rim.
        # In that case project an independent axis onto the tangent plane.
        invalid=np.linalg.norm(tt,axis=1)<1e-8
        if invalid.any():
            no=n[invalid]
            basis=np.eye(3)[np.argmin(np.abs(no),axis=1)]
            tt[invalid]=basis-no*(basis*no).sum(1,keepdims=True)
        tt=unit(tt)
        hand=np.where((np.cross(n,tt)*bb).sum(1)<0,-1.,1.)
        return pos,uv,n,tt,hand,f,vi

def bone_weight(joints,n,bone='Head'):
    w=np.zeros((n,len(joints)))
    w[:,list(joints).index(bone)]=1
    return w

def normal_channels(mesh):
    """Match the normal of a corrective in its *combined* expression.
    Evaluating a residual on a neutral face can invert the inside of a lip.
    Preserve the usual normal deltas on standalone ARKit targets.
    """
    faces=mesh.f if mesh.normal_faces is None else mesh.normal_faces
    base=normals(mesh.v,faces)
    result={k:normals(mesh.v+d,faces)-base for k,d in mesh.shapes.items()}
    # A release channel removes an existing action. Derive the normal
    # at the combined shape, since it is never posed in isolation.
    for key in result:
        if not key.startswith('__seal_'):continue
        origin=key.removeprefix('__seal_')
        if origin in result:
            release=mesh.shapes[origin]+mesh.shapes[key]
            result[key]=normals(mesh.v+release,faces)-base-result[origin]
    if not any(k.startswith('__') and k!='__tongueLift' for k in result):return result
    from articulation import pose_weights
    bank=pose_weights()
    # Each cheek displacement is a residual on a posed, open mouth.
    # In isolation it can fold the normals of an otherwise closed cheek.
    for k in ('gentle','full'):
        key='__buccal_'+k
        if key not in result:continue
        w=bank[k]
        start=mesh.v+sum(d*w[j] for j,d in mesh.shapes.items() if j in w and j!=key)
        result[key]=normals(start+mesh.shapes[key],faces)-normals(start,faces)
    if '__blade_E' in result:
        # A lifted tip meets the arch in a spread vowel. A large
        # isolated lift on a resting tongue can turn the normal over.
        key='__blade_E'
        w=bank['E']
        before=mesh.v+sum(d*w[j] for j,d in mesh.shapes.items() if j in w and j!=key)
        result[key]=normals(before+mesh.shapes[key],faces)-normals(before,faces)
    # Evaluate each inner-cheek motion with the jaw and lips in place.
    for key in result:
        if not key.startswith('__lining_'):continue
        pose=key.removeprefix('__lining_')
        w={'jawOpen':1.} if pose=='hinge' else bank[pose]
        tails=('__liningEnd_'+pose,'__liningEase_'+pose)
        start=mesh.v+sum(d*w[j] for j,d in mesh.shapes.items()
                         if j in w and j!=key and j not in tails)
        wall=start+mesh.shapes[key]
        result[key]=normals(wall,faces)-normals(start,faces)
        for end in tails:
            if end in result:
                # The last release acts on the already raised cheek.
                raised=wall+mesh.shapes[end]
                result[end]=normals(raised,faces)-normals(wall,faces)
                wall=raised
        arc='__liningArc_'+pose
        if arc in result:
            from lining_clearance import paths
            mid=max(paths(32)[pose],key=lambda frame:frame.get(arc,0.))
            before=mesh.v+sum(d*mid[j] for j,d in mesh.shapes.items() if j in mid and j not in (key,arc))
            after=before+mid[key]*mesh.shapes[key]+mid[arc]*mesh.shapes[arc]
            bend=normals(after,faces)-normals(before,faces)-mid[key]*result[key]
            result[arc]=np.clip(bend/mid[arc],-2.61,2.61)
    # These corrections never peak at the final pose. Evaluate the
    # incremental rotation on the already-deformed swing of the cheek.
    for key,path in (('__liningLead_A','hinge'),('__liningTurn_A','full.A'),('__bladeArc_E','E')):
        if key not in result:continue
        from lining_clearance import paths
        peak=max(paths(32)[path],key=lambda frame:frame.get(key,0.))
        amount=peak[key]
        before=mesh.v+sum(d*peak[j] for j,d in mesh.shapes.items() if j in peak and j!=key)
        change=normals(before+amount*mesh.shapes[key],faces)-normals(before,faces)
        result[key]=np.clip(change/amount,-2.61,2.61)
    keys=[key for key in result if key.startswith('__') and key[2:] in bank]
    if not keys:return result
    A=np.array([[bank[k[2:]].get(j,0) for j in keys] for k in keys])
    delta=[]
    for k in keys:
        w=bank[k[2:]]
        posed=mesh.v+sum(d*w[j] for j,d in mesh.shapes.items() if j in w)
        simple=base+sum(d*w[j] for j,d in result.items() if j in w and j not in keys)
        delta.append(normals(posed,faces)-simple)
    solved=np.einsum('ij,jvc->ivc',np.linalg.pinv(A,rcond=.0001),np.array(delta))
    for k,d in zip(keys,solved):
        result[k]=np.clip(d,-2.61,2.61)
    return result
