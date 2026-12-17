"""Read the uncompressed triangle and morph data in a Thrum glTF export."""
from pathlib import Path
import numpy as np
import struct,json

def parse(path,parts=("Face","Gingiva","Teeth","Tongue"),*,neutral=False,transport=False):
    raw=Path(path).read_bytes()
    size=struct.unpack_from('<I',raw,12)[0]
    doc=json.loads(raw[20:20+size])
    def acc(i):
        d=doc['accessors'][i];buff=doc['bufferViews'][d['bufferView']]
        n={'VEC4':4,'VEC3':3,'VEC2':2,'SCALAR':1}[d['type']]
        return np.frombuffer(raw,{5123:'<u2',5125:'<u4',5126:'<f4'}[d['componentType']],count=n*d['count'],offset=28+size+buff.get('byteOffset',0)).reshape(-1,n)
    for m in doc['meshes']:
        if m['name'] not in parts:continue
        p=m['primitives'][0];v=acc(p['attributes']['POSITION'])
        if neutral or transport:
            result=(v,acc(p['indices']).reshape(-1,3),acc(p['attributes']['NORMAL']))
            if transport:
                if '_TISSUE' not in p['attributes']:continue
                result=(*result,acc(p['attributes']['_TISSUE']))
            yield m['name'],result
            continue
        dsp={k:acc(d['POSITION']) for k,d in zip(m.get('extras',{}).get('targetNames',[]),p.get('targets',[]))}
        yield m['name'],(v,acc(p['indices']).reshape(-1,3),dsp)



def joint_origins(path,parts=('EyeLeft','EyeRight')):
    """Rest joint locations in the exporter's translation-only node hierarchy."""
    with Path(path).open('rb') as f:
        header=f.read(20)
        doc=json.loads(f.read(struct.unpack_from('<I',header,12)[0]))
    out={}
    joints={i for skin in doc['skins'] for i in skin['joints']}
    def visit(i,origin):
        node=doc['nodes'][i]
        if {'matrix','rotation','scale'}.intersection(node):
            raise ValueError('Unexpected bind transform in '+str(path))
        p=origin+node.get('translation',[0.,0.,0.])
        if i in joints and node.get('name') in parts:out[node['name']]=p
        for child in node.get('children',[]):visit(child,p)
    for root in doc['scenes'][doc['scene']]['nodes']:
        visit(root,np.zeros(3))
    if set(parts)!=set(out):raise ValueError('Missing joints in '+str(path))
    return out
