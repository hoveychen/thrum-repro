"""Integration check for cached grooms. All writes go into a disposable workspace."""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import roster, digest
from workflow import private_tree, run_private, write, read


def check(name, brush=True):
    official = ROOT/'exports'/name
    viewer = ROOT/'web/public/characters'/name
    source = official/'hair'
    original = read(source/'hair.json')
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache',prefix='verify-groom-') as tmp:
        work = Path(tmp)
        private_tree(ROOT,work,name)
        for src,files in [(official,['face.glb','face.json']),(viewer,['asset.json','lod0.glb','lod1.glb','lod2.glb'])]:
            dst = work/src.relative_to(ROOT)
            dst.mkdir(parents=True,exist_ok=True)
            for file in files:
                shutil.copyfile(src/file,dst/file)
        config = work/'groom.json'
        write(config,original['recipe'])
        cmd = ('hair',name,'--config',str(config),'--no-blend')
        run_private(work,*cmd)
        run_private(work,'hair',name,'--verify')
        local = work/'exports'/name/'hair'
        rebuilt = read(local/'hair.json')
        equal = [file for file,value in rebuilt['files'].items() if original['files'][file]==value]
        assert set(equal)==set(rebuilt['files']) and original['runtime']==rebuilt['runtime'], 'Hair replay differs'
        run_private(work,'hair',name,'--refit','--no-blend')
        fitted=read(local/'hair.json')
        for field in ('files','runtime','master','recipe','locks','drape'):
            assert fitted[field]==rebuilt[field], f'Refit changed {field} without an outfit change'
        report = dict(subject=name,matchingRefit=True,replay=equal,matchingLevels=3,matchingStudies=len(rebuilt['runtime'].get('studies',{})))
        for key,file in [('anchors','roots.bin'),('strands','strands.bin')]:
            if key not in original['runtime']:continue
            actual=digest(work/'web/public/characters'/name/'hair'/file)
            assert digest(viewer/'hair'/file)==actual==original['runtime'][key]['sha256']
            report[file]=actual
        if brush:
            from hair_blender import bpy
            file = work/'artist.blend'
            bpy.ops.wm.open_mainfile(filepath=str(source/'hair.blend'),load_ui=False,use_scripts=False)
            data = bpy.data.objects['Groom Guides'].data
            data.curves[0].points[-1].position.x += .003
            data.update_tag()
            bpy.ops.wm.save_as_mainfile(filepath=str(file),compress=True)
            run_private(work,*cmd,'--from-blend',str(file))
            run_private(work,'hair',name,'--verify')
            changed = read(local/'hair.json')
            assert changed['sculptSHA256']==digest(file)
            with np.load(local/'master.npz') as after, np.load(source/'master.npz') as before:
                difference = after['points']-before['points']
                tip = difference[0,-1].copy()
                assert np.allclose(tip,[3,0,0],atol=.001)
                difference[0,-1] = 0
                assert abs(difference).max()<.001
                report.update(editedTipMm=tip.round(4).tolist(),maxOtherChangeMm=float(abs(difference).max()))
                reference=before['points']
            mod=bpy.data.objects['Render Strands'].modifiers[0]
            key=mod.node_group.interface.items_tree['Length'].identifier
            inputs=getattr(getattr(mod,'properties',None),'inputs',None)
            if inputs is None:mod[key]=.74
            else:getattr(inputs,key).value=.74
            cut=work/'trim.blend'
            bpy.ops.wm.save_as_mainfile(filepath=str(cut),compress=True)
            run_private(work,*cmd,'--from-blend',str(cut))
            run_private(work,'hair',name,'--verify')
            with np.load(local/'master.npz') as shortened:
                p=shortened['points']
                assert np.allclose(p[:,0],reference[:,0],atol=1.e-6)
                length=lambda a:np.linalg.norm(np.diff(a,axis=1),axis=2).sum()
                ratio=float(length(p)/length(reference))
                assert .70<ratio<.75, 'Cut was not applied to exported guides'
                report.update(trimLengthRatio=round(ratio,4))
        print(report,flush=True)
        return report


if __name__=='__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--no-brush',action='store_true',help='Only compare byte-for-byte replay')
    a.add_argument('--out',type=Path,default=ROOT/'.cache/hair-verified.json')
    o = a.parse_args()
    write(o.out,[check(name,not o.no_brush) for name in roster(o.names)])
