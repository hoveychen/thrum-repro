"""Small glTF 2.0 writer for the fixed, portable runtime contract."""
from mesh import *
import struct,io
from PIL import Image

class Document:
    def __init__(self,joints,ground,scale,name,lod=0):
        self.joints=joints;self.scale=scale;self.ground=np.array([0,ground,0])
        self.data=bytearray()
        self.g={'asset':{'version':'2.0','generator':'Thrum Character Lab'},'scene':0,'scenes':[{'nodes':[0]}],
                'nodes':[{'name':name,'children':[]}],'meshes':[],'materials':[],'textures':[],'images':[],
                'skins':[],'buffers':[],'bufferViews':[],'accessors':[]}
        self.mat={}
        self.lod=lod
        self.material_inputs={}
        if joints is None:
            # A head-local accessory has no skeleton of its own.
            del self.g['skins']
            return
        self.bones={k:i+1 for i,k in enumerate(joints)}
        bind=[]
        for k,(pos,tail,parent) in joints.items():
            off=(pos-(joints[parent][0] if parent else self.ground))*scale
            node={'name':k,'translation':off.tolist()}
            children=[self.bones[b] for b,(_,_,pr) in joints.items() if pr==k]
            if children:node['children']=children
            self.add('nodes',node)
            if not parent:self.g['nodes'][0]['children'].append(self.bones[k])
            m=np.eye(4,dtype='f');m[3,:3]=-(pos-self.ground)*scale
            bind.append(m.ravel())
        roots=self.g['nodes'][0]['children']
        if len(roots)!=1:raise ValueError('A skin must have one root')
        self.g['skins'].append({'joints':list(self.bones.values()),'inverseBindMatrices':self.acc(np.array(bind)),'skeleton':roots[0]})
    def add(self,k,x):
        self.g[k].append(x)
        return len(self.g[k])-1
    def view(self,data):
        while len(self.data)%4:self.data.append(0)
        i=self.add('bufferViews',{'buffer':0,'byteOffset':len(self.data),'byteLength':len(data)})
        self.data.extend(data)
        return i
    def acc(self,a,bounds=False):
        a=np.ascontiguousarray(a)
        if a.dtype==np.float64:a=a.astype('f')
        n=1 if a.ndim==1 else a.shape[1]
        entry={'bufferView':self.view(a.tobytes()),'count':len(a),'componentType':{'f':5126,'I':5125,'H':5123,'B':5121}[a.dtype.char],
               'type':{1:'SCALAR',2:'VEC2',3:'VEC3',4:'VEC4',16:'MAT4'}[n]}
        if bounds:
            entry.update(min=a.reshape(len(a),n).min(0).tolist(),max=a.reshape(len(a),n).max(0).tolist())
        return self.add('accessors',entry)
    def img(self,path,packed=False):
        fmt='jpeg' if path.suffix=='.jpg' else 'png'
        if self.lod:
            im=Image.open(path)
            dims=[max(1,round(n/2**self.lod)) for n in im.size]
            # Packed data has independent channels. Premultiplication
            # would erase the roughness and AO of dense facial hair.
            if packed and im.mode=='RGBA':
                im=Image.merge('RGBA',[v.resize(dims,Image.Resampling.LANCZOS) for v in im.split()])
            else:
                im=im.resize(dims,Image.Resampling.LANCZOS)
            tmp=io.BytesIO()
            if fmt=='jpeg':
                im.save(tmp,format='JPEG',quality=93,subsampling=0)
            else:im.save(tmp,format='PNG',compress_level=3)
            blob=tmp.getvalue()
        else:blob=path.read_bytes()
        idx=self.add('images',{'name':path.stem,'bufferView':self.view(blob),'mimeType':'image/'+fmt})
        return {'index':self.add('textures',{'source':idx})}
    def material(self,name,color,rough=.52,maps=None,alpha=False,metal=0,double=False):
        if name in self.mat:return
        self.material_inputs[name]=dict(name=name,color=color,rough=rough,maps=maps,alpha=alpha,metal=metal,double=double)
        pbr={'baseColorFactor':[float(np.clip(x,0,1)) for x in color]+[1.],'metallicFactor':metal,'roughnessFactor':rough}
        mat={'name':name,'pbrMetallicRoughness':pbr,'doubleSided':double or alpha}
        if alpha: mat.update(alphaMode='MASK',alphaCutoff=.35)
        if maps:
            if 'base' in maps:pbr['baseColorTexture']=self.img(maps['base'])
            if 'normal' in maps:mat['normalTexture']=self.img(maps['normal'])
            if 'orm' in maps:
                mat['occlusionTexture']=pbr['metallicRoughnessTexture']=self.img(maps['orm'],packed=True)
        self.mat[name]=self.add('materials',mat)
    def mesh(self,mesh):
        pos,uv,n,t,hand,f,vi=mesh.frame()
        weights=mesh.w[vi]
        joint=np.argsort(-weights,axis=1)[:,:4]
        w=np.maximum(0,np.take_along_axis(weights,joint,axis=1))
        w[w.sum(1)<1e-7,0]=1
        w/=w.sum(1,keepdims=True)
        joint[w==0]=0
        pos=(pos-self.ground)*self.scale
        s={'POSITION':self.acc(pos,True),'NORMAL':self.acc(n),
           'JOINTS_0':self.acc(joint.astype('H')),'WEIGHTS_0':self.acc(w)}
        if mesh.name=='Face' and 'EyeLeft' in self.joints and 'EyeRight' in self.joints:
            from tissue_transport import coefficients
            eyes=[(self.joints[k][0]-self.ground)*self.scale for k in ('EyeLeft','EyeRight')]
            s['_TISSUE']=self.acc(coefficients(pos,n,f,eyes))
        if mesh.colors is not None:
            s['COLOR_0']=self.acc(np.clip(mesh.colors[vi],0,1).astype('f'))
        if mesh.name=='Lid margin' and len(mesh.v) in (224,448):
            # Cross-section coordinate for the curved wet edge. glTF permits
            # application attributes beginning with an underscore. Preserve
            # it across vertex splits and later triangle reordering.
            ring=np.arange(len(mesh.v))//(len(mesh.v)//8)%4
            s['_WETLINE']=self.acc(ring[vi].astype('f'))
        if 'normalTexture' in self.g['materials'][self.mat[mesh.material]]:
            s['TANGENT']=self.acc(np.c_[t,-hand])
        prim={'attributes':s,'indices':self.acc(f.ravel().astype('I' if len(pos)>65535 else 'H')),'material':self.mat[mesh.material]}
        entry={'name':mesh.name,'primitives':[prim]}
        if any(k in self.g['materials'][self.mat[mesh.material]]['pbrMetallicRoughness'] for k in ('baseColorTexture','metallicRoughnessTexture')):
            s['TEXCOORD_0']=self.acc(uv*[1,-1]+[0,1])
        if mesh.shapes:
            keys=list(mesh.shapes)
            prim['targets']=[]
            has_normals=mesh.name in ('Face','Neck','Tongue','Teeth','Gingiva','Mouth','Lid margin','Lashes')
            if has_normals:channels=normal_channels(mesh)
            for key,delta in mesh.shapes.items():
                target={'POSITION':self.acc(delta[vi]*self.scale,True)}
                if has_normals:
                    target['NORMAL']=self.acc(channels[key][vi])
                prim['targets'].append(target)
            entry.update(extras={'targetNames':keys},weights=[0.]*len(keys))
        for block in [s,*prim.get('targets',[])]:
            for index in block.values():
                self.g['bufferViews'][self.g['accessors'][index]['bufferView']]['target']=34962
        self.g['bufferViews'][self.g['accessors'][prim['indices']]['bufferView']]['target']=34963
        self.g['scenes'][0]['nodes'].append(self.add('nodes',{'name':mesh.name,'mesh':self.add('meshes',entry),'skin':0}))
        return {'name':mesh.name,'triangles':len(f),'vertices':len(pos),'shapes':len(mesh.shapes)}
    def write(self,path):
        while len(self.data)%4:self.data.append(0)
        self.g['buffers']=[{'byteLength':len(self.data)}]
        raw=json.dumps(self.g,separators=(',',':'),allow_nan=False).encode()
        raw+=b' '*(-len(raw)%4)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+'.tmp')
        with open(tmp,'wb') as f:
            f.write(struct.pack('<4sIII4s',b'glTF',2,28+len(raw)+len(self.data),len(raw),b'JSON'))
            f.write(raw)
            f.write(struct.pack('<I4s',len(self.data),b'BIN\0'))
            f.write(self.data)
        tmp.replace(path)
