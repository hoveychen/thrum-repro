"""Check the fitted groom against actual neck and garment triangles in bind pose."""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import roster,digest
from exported import parse,joint_origins
from hair_contact import LAYERS,MAX_DRIVE
from hair_intersections import ribbon
from hair_segments import Surface
from hair_strands import decode,positions
from types import SimpleNamespace
from workflow import read,write


def inspect(name,layer):
    folder=ROOT/'exports'/name/layer
    body=ROOT/'web/public/characters'/name
    public=body/layer
    record=read(folder/'hair.json')
    profile=read(public/'manifest.json')
    if record['runtime']!=profile:raise ValueError('Outfit and groom manifest differ')
    eye,head=map(np.asarray,(record['eyeMeters'],record['headMeters']))
    result=dict(subject=name,style=profile['style'],fit=record['drape'],levels=[])
    for i,rec in enumerate(profile['levels']):
        path=body/f'lod{i}.glb'
        file=public/f'lod{i}.glb'
        if digest(path)!=profile['heads'][i] or digest(file)!=rec['sha256']:
            raise ValueError('Stale outfit or groom')
        offset=head-eye-joint_origins(path,('Head',))['Head']
        meshes=dict(parse(path,LAYERS,neutral=True))
        v,tri,_=meshes.pop('Face')
        row=dict(lod=i,layers=list(meshes),headSHA256=profile['heads'][i],hairSHA256=rec['sha256'])
        result['levels'].append(row)
        if not meshes:continue
        verts,faces=[],[]
        for points,indices,_ in meshes.values():
            faces.append(indices.astype(int)+sum(map(len,verts)))
            verts.append((points+offset)*1000)
        triangles=np.concatenate(faces)
        surf=Surface(np.concatenate(verts),triangles)
        mask=np.zeros(len(triangles),bool)
        if i==0:
            for label in ('master','guides'):
                source=folder/(label+'.npz')
                if digest(source)!=record['files'][source.name]:raise ValueError('Changed '+label)
                with np.load(source,allow_pickle=False) as g:
                    row[label+'CrossingPaths']=int((surf.curves(g['points'],root_skip=0.)[0]>=0).any(1).sum())
            pins,_,tex,_=decode(public,profile)
            s=SimpleNamespace(eye=eye,head=head,v=(v+offset)*1000,tri=tri)
            strands=positions(s,profile,pins,tex)
            amp=(tex[:,:,3]&1023).astype('f')/768.
            wind=np.asarray(profile['strands']['wind'])*1000
            row.update(strands=len(strands),strandsSHA256=profile['strands']['sha256'])
        v,_,shapes=dict(parse(file,('Locks',)))['Locks']
        p=(v.reshape(rec['cards'],-1,2,3)+head-eye)*1000
        bend=shapes['Sway'].reshape(p.shape)*1000
        row['loads']={}
        for drive in (0.,-MAX_DRIVE,-1.,-.5,.5,1.,MAX_DRIVE):
            hit=ribbon(surf,mask,p+drive*bend)
            totals=dict(center=hit['center']['cards'],ribbon=hit['ribbon']['cards'],interior=hit['faceContacts'])
            if i==0:
                crossings=surf.trace(strands+amp[...,None]*(wind*drive),root_skip=0.)
                totals['strands']=int((crossings>=0).any(1).sum())
            row['loads'][str(drive)]=totals
    result['clear']=all(row.get('guidesCrossingPaths',0)==0 and
                        not any(any(case.values()) for case in row.get('loads',{}).values())
                        for row in result['levels'])
    print(name,layer,result['clear'],result['levels'][0].get('masterCrossingPaths'),flush=True)
    return result


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--variants',action='store_true')
    a.add_argument('--out',type=Path,default=ROOT/'.cache/hair-outfit.json')
    o=a.parse_args()
    reports=[]
    for name in roster(o.names):
        layers=[Path('hair')]
        if o.variants:
            layers.extend(sorted(f.parent.relative_to(ROOT/'exports'/name)
                                 for f in (ROOT/'exports'/name/'hair-styles').glob('*/hair.json')))
        reports.extend(inspect(name,layer) for layer in layers)
    write(o.out,reports)
    if not all(r['clear'] for r in reports):raise SystemExit('Outfit crossings found')
