"""CC0 HM08 in its native Y-up, +Z-forward, decimetre frame."""
from pathlib import Path
import numpy as np
from scipy import sparse
import json
from functools import lru_cache

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'templates'
FACS=sorted(p.stem for p in (T/'targets/faceunits').glob('*.target'))

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)

def ramp(a,b,x):
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)

@lru_cache(maxsize=12)
def obj(path):
    v=[];uv=[];f=[];ft=[];groups={};g='default'
    with open(path) as source:
        for l in source:
            s=l.split()
            if not s: continue
            if s[0]=='v': v.append(s[1:4])
            elif s[0]=='vt': uv.append(s[1:3])
            elif s[0]=='g': g=s[1]
            elif s[0]=='f':
                vs=[list(map(int,k.split('/')[:2])) for k in s[1:]]
                groups.setdefault(g,[]).append(len(f))
                f.append([k[0]-1 for k in vs])
                ft.append([k[1]-1 for k in vs])
    return np.array(v,float),np.array(uv,float),np.array(f,int),np.array(ft,int),groups

@lru_cache()
def target(name):
    t=np.zeros_like(obj(T/'base.obj')[0])
    path=T/'targets'/name
    if "averagemuscle-averageweight" in name: return t
    data=np.loadtxt(path)
    t[data[:,0].astype(int)]=data[:,1:4]
    return t

def human(cfg):
    v=obj(T/'base.obj')[0].copy()
    sex=cfg['frame']
    for age,ratio in [('old',cfg['age']),('young',1-cfg['age'])]:
        if not ratio: continue
        for group,m in cfg['macro'].items():
            v+=ratio*m*target(f'macrodetails/{group}-{sex}-{age}.target.gz')
        for muscle,m in [('average',1-cfg['athletic']),('max',cfg['athletic'])]:
            v+=ratio*m*target(f'macrodetails/universal-{sex}-{age}-{muscle}muscle-averageweight.target.gz')
    return v

def shape_stack():
    return np.stack([target('faceunits/'+k+'.target') for k in FACS],axis=1)

@lru_cache()
def binding(name):
    path=T/name
    _,_,f,ft,_=obj(path/(path.name+'.obj'))
    raw=(path/(path.name+'.mhclo')).read_text().splitlines()
    bind=[];scales={}
    for s in raw:
        words=s.split()
        if not words: continue
        if words[0].endswith('_scale'): scales[words[0][0]]=list(map(float,words[1:]))
        if words[0]=='verts': bind=[[]];continue
        if bind:
            if not words[0].isdigit(): break
            if len(words)==1: words+=[0,0,1,0,0,0,0,0]
            bind.append(words)
    bind=np.array(bind[1:],float)
    assert bind.shape[0]==len(obj(path/(path.name+'.obj'))[0])
    return bind[:,:3].astype(int),bind[:,3:6],bind[:,6:],scales

def attached(name,v):
    idx,w,off,scale=binding(name)
    m=np.ones(3)
    for k,(i,j,length) in scale.items():
        a='xyz'.index(k)
        m[a]=abs(v[int(i),a]-v[int(j),a])/length
    return (v[idx]*w[...,None]).sum(1)+m*off

def skeleton(v):
    _,_,f,ft,g=obj(T/'base.obj')
    bones=json.load(open(T/'rig.mixamo.json'))['bones']
    skin=json.load(open(T/'weights.mixamo.json'))['weights']
    joints={}
    weights=np.zeros((len(v),len(bones)))
    def point(p):
        ix=np.unique(f[g[p['cube_name']]]) if p['strategy']=='CUBE' else p['vertex_indices']
        return np.mean(v[ix],axis=0)
    for i,(name,b) in enumerate(bones.items()):
        joints[name.split(':')[-1]]=(point(b['head']),point(b['tail']),(b['parent'] or '').split(':')[-1])
        a=np.array(skin[name])
        weights[a[:,0].astype(int),i]=a[:,1]
    return joints,weights

def triangles(q):
    if q.shape[1]==3: return q
    return np.concatenate([q[:,[0,1,2]],q[:,[2,3,0]]])

def normals(v,f):
    t=triangles(f)
    a,b,c=v[t].transpose(1,0,2)
    face=np.cross(b-a,c-a)
    out=np.zeros_like(v)
    for i in t.T: np.add.at(out,i,face)
    return unit(out)

def subset(f,ft,choose):
    idx,ff=np.unique(f[choose],return_inverse=True)
    ids,tt=np.unique(ft[choose],return_inverse=True)
    return idx,ids,ff.reshape(-1,f.shape[1]),tt.reshape(-1,ft.shape[1])

def catmull(n,f,smooth=True):
    """Reusable sparse subdivision stencils transfer positions, targets and skin together."""
    edges,inv,count=np.unique(np.sort(np.stack([f,np.roll(f,-1,axis=1)],-1).reshape(-1,2),1),axis=0,return_inverse=True,return_counts=True)
    inv=inv.reshape(-1,4)
    links=np.arange(len(f))
    E=sparse.csr_matrix((np.full(edges.size,.5),(np.arange(len(edges)).repeat(2),edges.ravel())),shape=(len(edges),n))
    F=sparse.csr_matrix((np.full(f.size,.25),(links.repeat(4),f.ravel())),shape=(len(f),n))
    I=sparse.eye(n,format='csr')
    V=I
    if smooth:
        a=sparse.csr_matrix((np.ones(f.size),(inv.ravel(),links.repeat(4))),shape=(len(edges),len(f)))
        boundary=(count==1)
        N=np.maximum(1,np.asarray(E.T.sum(1)).reshape(-1)*2)
        B=E[boundary]
        bound=np.asarray(B.T.sum(1)).reshape(-1)>0
        V=sparse.diags(1-3/N)@I + sparse.diags(4/N**2)@(F.T@F+E.T@E)
        V=sparse.diags(1-bound.astype(float))@V+sparse.diags(bound*.5)@I+.5*B.T@B
        E=sparse.diags(np.where(boundary,1,.5))@E+.25*sparse.diags((~boundary).astype(float))@a@F
    stencil=sparse.vstack([V,E,F],format='csr')
    faces=np.stack([f,n+inv,np.broadcast_to((n+len(edges)+links)[:,None],f.shape),n+np.roll(inv,1,axis=1)],axis=-1).reshape(-1,4)
    return stencil,faces

def resolve_recipe(data):
    """The standard dental prior is available to every input, including sparse recipes."""
    prior=json.loads((T/'recipe.json').read_text())['dentition']
    return {**data,'dentition':{**prior,**data.get('dentition',{})}}

def config(name):
    return resolve_recipe(json.loads((ROOT/'sources'/name/'recipe.json').read_text()))
