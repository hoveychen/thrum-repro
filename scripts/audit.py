"""Audit actual glTF payloads independently of the builder and its manifest."""
import argparse,hashlib,io,json,struct
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
FACIAL={'Face','Lashes','Lid margin','Teeth','Gingiva','Tongue','Mouth','EyeLeft','EyeRight'}
KEYS={p.stem for p in (ROOT/'templates/targets/faceunits').glob('*.target')}
TAKES={'Soft','Laugh','Surprise','Pucker','Idle','Blink','Smile','Frown','Speech','Compress','Stretch','Reel'}

def check(cond,reason):
    if not cond:raise ValueError(reason)

def dental_rows(name,uv,jaw):
    """The skin shader relies on the exported UV orientation of both rows."""
    check(len(uv)==len(jaw) and uv.shape[1]==2 and np.isfinite(uv).all(),name+' invalid dental UV')
    lower=np.linalg.norm(jaw,axis=1)>1.e-7
    check(lower.any() and (~lower).any(),name+' missing jaw partition')
    check((uv[lower,1]>.5).all() and (uv[~lower,1]<.5).all(),name+' dental texture rows do not follow the jaw')

def expression_contract(model,fit,portable,models):
    """Keep the original full-fit requirements. Verify compact evidence separately."""
    prior=model.get('motionPrior')
    if prior is None:
        check(len(fit['metrics'])==19,'Missing calibrated expressions')
        return None
    expected={'neutral','stretch','compress','blink'}
    views={'front','face','west','east','back','obliqueLeft','obliqueRight'}
    spec=(ROOT/'templates/motion-prior.json').read_bytes()
    inferred=set(json.loads(spec)['motion'])
    check(len(inferred)==15 and not expected&inferred,'Incomplete or overlapping motion template')
    check(prior.get('priorSha256')==hashlib.sha256(spec).hexdigest(),'Stale motion template')
    check(prior==portable.get('motionPrior'),'Portable and viewer motion sources differ')
    for k,required in [('observed',expected),('inferred',inferred)]:
        check(set(prior[k])==required and len(prior[k])==len(required),'Invalid '+k+' poses')
    check(set(fit['captures'])==set(fit['metrics'])==expected,'Incorrect compact expression evidence')
    check(set(fit['scans'])==views,'Incomplete compact camera set')
    check(not any(k in model or k in portable for k in ('lipAtlas','orbitalAtlas')),
          'Compact fit cannot supply full-capture expression maps')
    if 'strainAtlas' in model or 'strainAtlas' in portable:
        chart=model.get('strainAtlas',{})
        check(chart==portable.get('strainAtlas'),'Portable and viewer relief maps differ')
        provenance=chart.get('compact',{})
        check(set(provenance.get('observed',()))==expected,'Invalid compact relief evidence')
        groups=provenance.get('projected',{})
        for k,required in [('smile',{'gentle','full','laugh'}),('hold',{'anger','closedSmile'}),('upper',{'anger','surprise'})]:
            check(set(groups.get(k,{}))==required,'Missing projected relief channel')
            for entry in groups[k].values():
                check(entry['source'] in expected and entry.get('rest') in expected|{None} and
                      0<=entry['weight']<=1,'Invalid projected relief source')
        check(not chart.get('turn'),'Compact relief cannot use an unobserved oblique expression')
    for level in models:
        check({'__'+k for k in inferred}<=set(level['correctives']),'Missing transferred expression')
    return dict(observed=sorted(expected),inferred=sorted(inferred),priorSha256=prior['priorSha256'])

def inspect(path):
    raw=path.read_bytes()
    size=struct.unpack_from('<I',raw,12)[0]
    doc=json.loads(raw[20:20+size])
    def view(i):
        d=doc['bufferViews'][i]
        start=28+size+d.get('byteOffset',0)
        return memoryview(raw)[start:start+d['byteLength']]
    def acc(i):
        d=doc['accessors'][i]
        dtype={5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[d['componentType']]
        return np.frombuffer(view(d['bufferView']),dtype=dtype,offset=d.get('byteOffset',0)).reshape(d['count'],-1)
    tris={}
    motion={}
    tissue={}
    for m in doc['meshes']:
        p=m['primitives'][0]
        attrs=p['attributes']
        name=m['name']
        tris[name]=len(acc(p['indices']))//3
        weights=acc(attrs['WEIGHTS_0'])
        check(np.allclose(weights.sum(1),1.,atol=.00002),name+' unbound vertices')
        check(abs(np.linalg.norm(acc(attrs['NORMAL']),axis=1)-1.).max()<.002,name+' invalid normal')
        if 'TANGENT' in attrs:
            t=acc(attrs['TANGENT'])
            check(np.max(abs(np.linalg.norm(t[:,:3],axis=1)-1))<.002,name+' bad tangent')
            check(set(np.unique(t[:,3]))<={1.,-1.},name+' tangent handedness')
        if name=='Face':
            contract=doc['asset'].get('extras',{}).get('skinTransport')
            if contract or '_TISSUE' in attrs:
                check(contract and contract.get('attribute')=='_TISSUE' and '_TISSUE' in attrs,'Skin transport contract mismatch')
                field=acc(attrs['_TISSUE'])
                labels=['thinTransmission','signedCurvaturePerMm','broadObscurance','nearObscurance']
                check(contract.get('channels')==labels and contract.get('reference')=='neutral','Incorrect transport labels')
                check(field.shape==(len(weights),4) and np.isfinite(field).all(),'Invalid skin response')
                attenuation,curvature,broad,near=field.T
                check(0<=near.min() and .1<broad.max()<=1 and np.all(near<=broad+1e-6),'Invalid diffuse light occlusion')
                check(attenuation.min()>=0 and .08<attenuation.max()<=1 and abs(curvature).max()<=.501,'Out of bounds skin response')
                tissue=dict(vertices=len(field),translucent=int(np.sum(attenuation>.05)),
                            peak=round(float(attenuation.max()),4),peakObscurance=round(float(broad.max()),4),
                            curvatureRange=[round(float(f(curvature)),4) for f in (min,max)])
            names=m['extras']['targetNames']
            public=[k for k in names if not k.startswith('__')]
            check(len(public)==52 and set(public)==KEYS,'Incorrect face target list')
            for label,target in zip(names,p['targets']):
                movement=np.linalg.norm(acc(target['POSITION']),axis=1).max()
                check(np.isfinite(movement) and movement>1e-8,label+' has zero travel on Face')
                motion[label]=round(float(movement)*1000,4)
        if name=='Tongue':check('__tongueLift' in m['extras']['targetNames'],'Missing tongue corrective')
        if name in ('Teeth','Gingiva'):
            shape=m['extras']['targetNames'].index('jawOpen')
            dental_rows(name,acc(attrs['TEXCOORD_0']),acc(p['targets'][shape]['POSITION']))
    check(FACIAL-{'Lashes'}<=set(tris),'Missing head geometry')
    takes={a['name']:a for a in doc['animations']}
    check(set(takes)==TAKES,'Missing animation')
    for key,t in takes.items():
        check(any(c['target']['path']=='weights' for c in t['channels']),key+' has no face motion')
        for s in t['samplers']:
            check((np.diff(acc(s['input']).ravel())>0).all(),key+' unordered times')
            check(np.isfinite(acc(s['output'])).all(),key+' non-finite keyframes')
    mat=next(m for m in doc['materials'] if m['name']=='Skin')
    def img(tex):
        src=doc['textures'][tex['index']]['source']
        return Image.open(io.BytesIO(view(doc['images'][src]['bufferView'])))
    pbr=mat['pbrMetallicRoughness']
    color=img(pbr['baseColorTexture'])
    normal=img(mat['normalTexture'])
    orm=img(mat['occlusionTexture'])
    check(orm.getextrema()[2]==(0,0),'Non-zero skin metallic value')
    check(mat['occlusionTexture']==pbr['metallicRoughnessTexture'],'Not a packed ORM')
    check(color.size==normal.size,'Mismatched albedo and normal dimensions')
    return dict(filename=str(path.relative_to(ROOT)),sha256=hashlib.sha256(raw).hexdigest(),
           triangles=sum(tris.values()),headTriangles=sum(v for k,v in tris.items() if k in FACIAL),
           hairTriangles=tris.get('Groom',0),channels=len(KEYS),correctives=sorted(set(motion)-KEYS),clips=list(takes),
           joints=len(doc['skins'][0]['joints']),dimensions=dict(color=color.size,normal=normal.size,orm=orm.size),
           maxTravelMm=motion,skinTransport=tissue)

def audit(who):
    folder=ROOT/'web/public/characters'/who
    model=json.loads((folder/'asset.json').read_text())
    solo=inspect(ROOT/'exports'/who/'face.glb')
    check(solo['joints']==4,'Expected just neck, head and two eye joints')
    lods=[inspect(folder/f'lod{i}.glb') for i in range(3)]
    for i,level in enumerate(lods):
        check(level['triangles']==model['levels'][str(i)]['triangles'],'Bad count')
        if 'combined' in model.get('surfaces',[]):
            suffix=f'-lod{i}' if i else ''
            im=Image.open(folder/'surfaces'/('combined'+suffix+'.jpg'))
            check(im.size==level['dimensions']['color'],'Incorrect comparison level dimensions')
    check(lods[0]['triangles']>lods[1]['triangles']>lods[2]['triangles'],'Invalid LOD ordering')
    check(25000<=solo['headTriangles']<=45000,'Face budget')
    if not model['subject'].get('faceOnly'):
        check(100000<=lods[0]['triangles']<=180000,'Hero budget')
        check(20000<=lods[0]['hairTriangles']<=50000,'Hair card budget')
    for key in model.get('surfaces',[]):
        check((folder/'surfaces'/(key+'.jpg')).exists(),'Missing surface '+key)
    wrinkle=Image.open(folder/'wrinkles.png')
    check(wrinkle.mode=='RGBA','Wrinkles must be four-channel')
    ranges=wrinkle.getextrema()
    check(all(a<127 and b>129 for a,b in ranges),'Missing signed wrinkle data')
    print(who,solo['headTriangles'],'face triangles, levels',[l['triangles'] for l in lods],flush=True)
    stats=dict(portrait=solo,levels=lods,wrinkleRanges=ranges)
    if model.get('fitting'):
        fit=json.loads((folder/'fitting/index.json').read_text())
        origin=np.asarray(model['oralLight']['originMeters'])
        scale=fit['ipd']/model['ipd']
        registered=(origin-np.asarray(model['eye']))*scale
        residual=float(np.linalg.norm(registered-np.asarray(fit['anchor'])))
        check(np.isfinite(residual) and residual<.01,'Exported jaw origin moved after calibration')
        stats['oralOriginErrorMm']=residual
        portable=json.loads((ROOT/'exports'/who/'face.json').read_text())
        contract=expression_contract(model,fit,portable,[solo,*lods])
        if contract:stats['motionPrior']=contract
        atlas=model.get('lipAtlas',{})
        row=atlas.get('voiceRow')
        if model.get('surfaceRefinement')=='vault-v4' and not contract:
            check(row and row['states']==['A','E','O','U','F','M','parted','surprise'],'Speech row incomplete')
            check(row['crop']==[.25,.3125,.5,.5] and row['offsetY']==4*row['tileSize'],'Speech atlas layout')
        if row:
            size=row['tileSize']
            fallback=row.get('fallback',{})
            check(all(k in row['states'] and 0<=c<.55 for k,c in fallback.items()),'Invalid lip fallback')
            stats['speechFallback']=fallback
            for slot in ('albedo','normal'):
                path=folder/atlas[slot]
                with Image.open(path) as stack:
                    check(stack.size==(8*size,5*size) and stack.mode=='RGBA','Incorrect speech atlas dimensions')
                    plane=stack.getchannel('A')
                    coverage={}
                    for i,key in enumerate(row['states']):
                        cell=plane.crop((size*i,4*size,size*(i+1),5*size))
                        coverage[key]=int(sum(cell.histogram()[12:]))
                        if key in fallback:
                            check(cell.getbbox() is None,'Active '+slot+' in declared fallback for '+key)
                        else:
                            check(coverage[key]>=250,'Empty '+slot+' patch for '+key)
                stats['speech'+slot.title()+'Pixels']=coverage
    for key,file in [('tripoUV',ROOT/'sources'/who/'scan/tripo-projection.json'),
                     ('lipProfile',ROOT/'.cache'/who/'profile-fit.json')]:
        if file.is_file():stats[key]=json.loads(file.read_text())
    return stats

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--out',type=Path,default=ROOT/'.cache/asset-audit.json')
    o=a.parse_args()
    o.out.parent.mkdir(parents=True,exist_ok=True)
    calculated={c:audit(c) for c in o.names}
    o.out.write_text(json.dumps(calculated,indent=2)+'\n')
