"""Rehearse the paid stages from one concept without any requests.

The two provider boundaries return recorded outputs in an isolated tree. All
camera guides, crops, speech splits and landmarks are produced locally again.
No receipt from this exercise is a new provider claim. The temporary source
tree is discarded after validation. Run verify_replay.py for the export half.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from threading import Lock
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'pipeline'),str(ROOT/'tests')]
import capture_set as cs
import thrum
import workflow
from clean_room import setup


def worker(ref,subject):
    """Run only inside the scratch copy. The detector must already be on disk."""
    import banana
    from PIL import Image
    if not (ROOT/'.rehearsal').is_file() or os.environ.get('THRUM_OFFLINE')!='1':
        raise ValueError('An isolated offline workspace is required.')
    def prevent_network(event,args):
        if event in ('socket.connect','socket.getaddrinfo'):raise RuntimeError('Network disabled for capture rehearsal')
    sys.addaudithook(prevent_network)
    cfg=thrum.recipe(ref)
    if not cfg.get('faceOnly'):raise ValueError('Use a saved face-only subject with the stock recipe.')
    if not (ref/'retexture.glb').is_file():raise ValueError('The full rehearsal needs both Studio outputs.')
    d=ROOT/'sources'/subject
    compact=cs.compact(ref)
    def schedule():
        return (workflow.schedule(d,fitted=False,hair=True,hair_mask=True,hair_study=True,
                                  registered_uv=True,compact=True) if compact else workflow.schedule(d))
    initial=schedule()
    requested=[p for group in initial['stages'] for p in group.get('outputs',[])]
    images={}
    models=[]
    pause=True
    mutex=Lock()

    def emitted(dest,prompt,refs=(),*args,**kwargs):
        nonlocal pause
        dest=Path(dest)
        key=dest.relative_to(d).as_posix()
        if dest.exists():return dest
        if key not in requested or not (ref/key).is_file():raise ValueError('Unrecorded request '+key)
        paths=[refs] if isinstance(refs,Path) else refs
        used={p.name:cs.digest(p) for p in paths}
        meta=workflow.read((ref/key).with_suffix('.json'))
        with mutex:
            if key in images:raise ValueError('Duplicate provider request '+key)
            # Exercise the actual resume path after part of the foundation was saved.
            if pause and key=='views.png':
                pause=False
                raise InterruptedError('Injected transfer interruption')
            original=meta.get('inputs',{})
            changed=sorted(k for k in set(original)|set(used) if original.get(k)!=used.get(k))
            images[key]={'dependencies':sorted(used),'changedDependencies':changed,
                         'promptChanged':meta.get('prompt')!=prompt}
        data=(ref/key).read_bytes()
        if meta.get('sha256') and hashlib.sha256(data).hexdigest()!=meta['sha256']:
            raise ValueError('Invalid recorded bytes '+key)
        with Image.open(ref/key) as image:
            return banana.publish(dest,image,dict(source='offline fixture',inputs=used),data)

    def invoke(stage,*args,paid=False):
        if not (ROOT/'pipeline'/(stage+'.py')).is_file():raise ValueError('Invalid stage')
        print('Rehearsing',stage,flush=True)
        with patch.object(sys,'argv',[stage,*map(str,args)]):
            runpy.run_path(str(ROOT/'pipeline'/(stage+'.py')),run_name='__main__')

    def studio(stage):
        # The Studio adapter, polling and resubmission logic have their own
        # transport tests. Validate its real four inputs at each handoff here.
        output=d/(stage+'.glb')
        base=d if stage=='target' else d/'scan'
        photos=[base/(k+'.jpg') for k in ('face','west','back','east')]
        for pic in photos:
            with Image.open(pic) as im:im.verify()
        if output.exists():raise ValueError('Duplicate Studio stage')
        shutil.copyfile(ref/output.name,output)
        workflow.write(output.with_suffix('.json'),dict(source='offline fixture',sha256=cs.digest(output)))
        models.append(stage)
        thrum.check_captures(d)

    thrum.init(argparse.Namespace(name=subject,image=ref/'concept.png',
               recipe=ref/'recipe.json' if compact else ROOT/'templates/recipe.json'))
    if compact:
        workflow.write(d/'hair.json',dict(style='reference',volume=True,maps=True))
    with patch.object(banana,'generate',emitted),patch.object(banana,'perception',emitted),patch.object(thrum,'pipeline',invoke):
        try:thrum.capture(subject)
        except InterruptedError:
            if pause:raise
        else:raise ValueError('Interruption was not exercised')
        saved=len(images)
        pending=schedule()
        if saved+pending['imageOutputs']!=len(requested):raise ValueError('Resume cost mismatch')
        thrum.capture(subject)
        studio('target')
        thrum.angles(subject)
        if (ROOT/'web/public/characters/catalog.json').exists() or (ROOT/'exports'/subject/'face.glb').exists():
            raise ValueError('Guide step leaked an intermediate character')
        studio('retexture')
        if compact:
            from hair_reference import VIEWS,adopt_volume,validate
            invoke('hair_reference',subject,'--maps',*VIEWS,'--capture')
            shutil.copyfile(ref/'hair/volume.glb',d/'hair/volume.glb')
            adopt_volume(d)
            validate(d,True)
            models.append('hair')
            thrum.check_captures(d)
            final=schedule()
            local=[p for p in cs.compact_files() if p not in requested]
            atlas=workflow.read(d/'scan/directUV.json')
            if (not final['offlineReady'] or set(images)!=set(requested) or len(requested)!=34 or
                models!=['target','retexture','hair'] or atlas.get('source')!='local' or
                cs.full_started(d) or any(not (d/p).is_file() for p in local)):
                raise ValueError('Incomplete photographic fixture')
            report=dict(method='Offline portrait replay with recorded image and Studio responses',
                  source=ref.name,conceptSHA256=cs.digest(ref/'concept.png'),networkRequests=0,
                  initialImages=len(requested),uniqueImages=len(images),studioFixtures=models,
                  interruptedAfter=saved,remainingAfterInterruption=pending['imageOutputs'],
                  duplicateRequests=0,localFiles=len(local),
                  changedLocalFiles=sorted(k for k in local if cs.digest(d/k)!=cs.digest(ref/k)),
                  changedDependencies={k:v['changedDependencies'] for k,v in sorted(images.items()) if v['changedDependencies']},
                  changedPrompts=sorted(k for k,v in images.items() if v['promptChanged']),
                  offlineReady=True,earlyPublication=False,registeredUV=cs.digest(d/'scan/directUV.png'))
            workflow.write(ROOT/'rehearsal.json',report)
            return
        thrum.fit_capture(subject)
        thrum.check_captures(d,fitted=True)
        # Reproduce a terminated process after saving crop pixels and
        # before metadata. Restore labels from their actual source cameras.
        receipts=[d/'performance'/(key+'.json') for key in cs.CROPS]
        prior={p:cs.digest(p) for p in receipts}
        for path in receipts:path.unlink()
        local=workflow.schedule(d)
        if not local['localOnly'] or local['offlineReady']:raise ValueError('Incorrect cost for local repairs')
        thrum.fit_capture(subject)
        if any(before!=cs.digest(path) for path,before in prior.items()):raise ValueError('Changed crop registration')
        final=workflow.schedule(d)
        if not final['offlineReady'] or set(images)!=set(requested) or models!=['target','retexture']:
            raise ValueError('Incomplete stage coverage')
    files=[*cs.fit_files(),*(k+'.points.json' for k in cs.BASE_POINTS)]
    local=[k for k in files if k not in requested]
    report=dict(method='Cached provider outputs with fresh local guides, detector, crops and receipts',
                source=ref.name,conceptSHA256=cs.digest(ref/'concept.png'),networkRequests=0,
                initialImages=len(requested),uniqueImages=len(images),studioFixtures=models,
                interruptedAfter=saved,remainingAfterInterruption=pending['imageOutputs'],
                duplicateRequests=0,recoveredLabels=len(receipts),localFiles=len(local),changedLocalFiles=sorted(k for k in local if cs.digest(d/k)!=cs.digest(ref/k)),
                changedDependencies={k:v['changedDependencies'] for k,v in sorted(images.items()) if v['changedDependencies']},
                changedPrompts=sorted(k for k,v in images.items() if v['promptChanged']),
                offlineReady=final['offlineReady'],earlyPublication=False)
    workflow.write(ROOT/'rehearsal.json',report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=thrum.identifier)
    parser.add_argument('--out',type=Path,default=ROOT/'exports/checks/capture-rehearsal.json')
    args=parser.parse_args()
    ref=ROOT/'sources'/args.source
    thrum.check_captures(ref,fitted=not cs.compact(ref))
    model=ROOT/'.cache/face_landmarker.task'
    if not model.is_file():raise ValueError('This optional rehearsal needs a previously cached face detector. No downloads were made.')
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache',prefix='rehearsal-') as tmp:
        work=Path(tmp)
        setup(work)
        (work/'.rehearsal').touch()
        (work/'.cache').mkdir()
        shutil.copyfile(model,work/'.cache'/model.name)
        env={'PATH':os.environ['PATH'],'HOME':tmp,'TMPDIR':tmp,'THRUM_OFFLINE':'1','LANG':'en_US.UTF-8'}
        subprocess.run([sys.executable,'-u','-c',
                        'import sys; sys.path.insert(0,"tests"); from rehearse_capture import worker,Path; worker(Path(sys.argv[1]),"fresh_id")',
                        str(ref)],env=env,cwd=work,check=True)
        report=workflow.read(work/'rehearsal.json')
        workflow.write(args.out,report)
        print(json.dumps(report,indent=2))


if __name__=='__main__':main()
