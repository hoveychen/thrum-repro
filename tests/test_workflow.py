"""Production entry point regression tests. No network, renderer or reference cast."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'pipeline')]
import banana
import capture_set as cs
import thrum
import workflow as job


class Create(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.src=self.root/'sources'
        self.d=self.src/'demo'
        self.web=self.root/'web/public/characters'
        self.exports=self.root/'exports/demo'
        self.image=self.root/'example.png'
        Image.new('RGB',(42,60),(120,80,40)).save(self.image)
        (self.root/'templates').mkdir()
        shutil.copyfile(ROOT/'templates/recipe.json',self.root/'templates/recipe.json')
        self.enterContext(patch.multiple(thrum,ROOT=self.root,SOURCES=self.src,WEB=self.web))
        self.enterContext(patch.dict(os.environ,THRUM_OFFLINE='0'))
        self.calls=self.enterContext(patch.object(thrum,'run',side_effect=AssertionError('unexpected process')))
        self.create=['create','demo','--image',str(self.image),'--fitted']

    def cli(self,*argv):
        out=io.StringIO()
        with patch.object(sys,'argv',['thrum.py',*argv]),redirect_stdout(out):thrum.main()
        return out.getvalue()

    def init(self):
        self.cli('init','demo',str(self.image))

    def test_candidate_hair_checks_are_offline_and_follow_published_assets(self):
        report=self.exports/'checks'
        self.calls.side_effect=None
        thrum.check_grooms(['demo'],report)
        self.calls.assert_not_called()
        (self.web/'demo/hair').mkdir(parents=True)
        thrum.check_grooms(['demo'],report)
        self.assertEqual(self.calls.call_count,3)
        first,neutral,animated=self.calls.call_args_list
        self.assertIn('--verify',first.args)
        self.assertNotIn('--blender',neutral.args)
        self.assertIn('--fibres',animated.args)
        self.assertIn('--strict',animated.args)
        self.assertEqual(animated.args[-1],report/'hair/demo/animation.json')
        self.calls.reset_mock()
        (self.exports/'hair').mkdir(parents=True)
        (self.exports/'hair/hair.blend').touch()
        (self.exports/'hair/master.npz').touch()
        thrum.check_grooms(['demo'],report)
        self.assertIn('--blender',self.calls.call_args_list[1].args)
        self.assertIn('--cubic',self.calls.call_args_list[1].args)
        self.assertIn('scripts/hair_outfit.py',self.calls.call_args_list[-2].args)
        self.assertIn('--variants',self.calls.call_args_list[-2].args)
        self.assertIn('scripts/hair_blend_motion.py',self.calls.call_args.args)
        self.assertIn('--cubic',self.calls.call_args.args)
        self.assertTrue(all(not call.kwargs.get('paid') for call in self.calls.call_args_list))

    def test_bulk_preflight_relative_paths_limits_resume_and_selection(self):
        manifest=self.root/'actors.json'
        rows=[{'id':'one','image':'example.png'},{'id':'two','image':'example.png','recipe':'templates/recipe.json'}]
        job.write(manifest,{'subjects':rows})
        command=['create','--manifest',str(manifest),'--photographic','--basic','--hair','recipe','--hair-study']
        plan=json.loads(self.cli(*command,'--plan'))
        self.assertEqual((plan['imageOutputs'],plan['studioJobs']),(68,6))
        self.assertTrue(all(p['compact'] for p in plan['subjects']))
        self.assertNotIn(str(self.root),json.dumps(plan))
        for flag,cap in [('--max-images','67'),('--max-studio-jobs','5')]:
            with self.assertRaisesRegex(ValueError,'No requests made'):self.cli(*command,flag,cap)
        with patch.object(job,'create_one',return_value=True) as submit:
            self.cli(*command,'--max-images','68','--max-studio-jobs','6')
            self.assertEqual([x.args[1]['subject'] for x in submit.call_args_list],['one','two'])
            self.assertEqual(submit.call_args.args[2].recipe,(self.root/'templates/recipe.json').resolve())
            self.assertEqual(submit.call_args.args[2].image,self.image.resolve())
        single=json.loads(self.cli('create','two',*command[1:],'--plan'))
        self.assertEqual((single['imageOutputs'],single['studioJobs']),(34,3))
        self.assertEqual(single['subjects'][0]['subject'],'two')
        self.assertFalse(self.src.exists())
        self.assertFalse(self.calls.called)

    def test_bulk_rejects_malformed_or_ambiguous_jobs_before_io(self):
        manifest=self.root/'actors.json'
        command=['create','--manifest',str(manifest)]
        valid={'id':'one','image':'example.png'}
        for row in [valid,{'id':'bad id'},{'id':'two','images':'example.png'},
                    {'id':'two','image':None},{'id':'two','image':'missing.png'}]:
            job.write(manifest,{'subjects':[valid,row]})
            with self.assertRaises((ValueError,FileNotFoundError)):self.cli(*command)
        job.write(manifest,{'subjects':[valid]})
        with self.assertRaises(ValueError):self.cli(*command,'--image',str(self.image))
        with self.assertRaises(ValueError):self.cli('create','absent',*command[1:])
        with self.assertRaises(ValueError):self.cli('create')
        self.assertFalse(self.src.exists())
        self.assertFalse(self.calls.called)

    def test_plan_is_read_only_with_paid_counts(self):
        p=json.loads(self.cli(*self.create,'--plan'))
        self.assertEqual(p['imageOutputs'],128)
        self.assertEqual(p['studioJobs'],2)
        self.assertFalse(p['subjects'][0]['offlineReady'])
        self.assertFalse(self.src.exists())
        self.assertFalse((self.root/'exports').exists())
        self.assertFalse(self.calls.called)
        self.assertNotIn(str(self.root),json.dumps(p))
        basic=json.loads(self.cli(*self.create[:-1],'--plan','--skip-retexture'))
        self.assertEqual((basic['imageOutputs'],basic['studioJobs']),(25,1))

    def test_photographic_plan_counts_mask_once_and_uses_local_atlas(self):
        opts=[*self.create,'--photographic','--hair','recipe','--hair-study','--hair-roots']
        plan=json.loads(self.cli(*opts,'--plan'))
        self.assertEqual((plan['imageOutputs'],plan['studioJobs']),(139,3))
        subject=plan['subjects'][0]
        self.assertTrue(subject['registeredUV'])
        self.assertEqual(subject['captureProfile'],'photographic')
        outputs=[k for step in subject['stages'] for k in step.get('outputs',[])]
        self.assertEqual(outputs.count('hairmask.png'),1)
        self.assertNotIn('scan/directUV.png',outputs)
        self.assertIn('scan/directUV.png',next(s for s in subject['stages'] if s['stage']=='angles')['local'])
        self.assertFalse(self.src.exists())
        self.cli('init','demo',str(self.image),'--photographic')
        self.assertEqual(json.loads(self.cli(*opts,'--plan'))['imageOutputs'],139)
        self.assertEqual(json.loads(self.cli(*self.create,'--plan'))['imageOutputs'],128)
        self.assertEqual(job.read(self.d/'recipe.json')['name'],'Demo')
        self.calls.assert_not_called()

    def test_resume_cannot_change_existing_profile_by_flag(self):
        self.init()
        with self.assertRaisesRegex(ValueError,'standard capture profile'):
            self.cli(*self.create,'--photographic','--plan')
        self.calls.assert_not_called()

    def test_compact_route_is_local_after_foundation_and_preserves_review(self):
        opts=[*self.create[:-1],'--basic','--photographic','--hair','recipe','--hair-study']
        plan=json.loads(self.cli(*opts,'--plan'))
        self.assertEqual((plan['imageOutputs'],plan['studioJobs']),(34,3))
        subject=plan['subjects'][0]
        self.assertTrue(subject['compact'])
        self.assertFalse(subject['fitted'])
        stages=[stage['stage'] for stage in subject['stages']]
        self.assertEqual(stages[-3:],['verify','review','publish'])
        self.assertNotIn('fit-capture',stages)
        self.assertFalse(self.src.exists())
        self.calls.assert_not_called()

    def test_offline_never_enters_a_provider_or_writes_a_partial_subject(self):
        for flag,env in [(['--offline'],'0'),([],'1')]:
            with patch.dict(os.environ,THRUM_OFFLINE=env),self.assertRaisesRegex(ValueError,'No requests'):
                self.cli(*self.create,*flag,'--adapter','missing.mjs')
        self.assertFalse(self.calls.called)
        self.assertFalse(self.d.exists())

    def test_scalp_capture_follows_fitted_head_and_has_an_explicit_cost(self):
        opts=[*self.create,'--hair','swept','--hair-roots']
        plan=json.loads(self.cli(*opts,'--plan'))
        self.assertEqual((plan['imageOutputs'],plan['studioJobs']),(130,2))
        p=plan['subjects'][0]
        stages=[s['stage'] for s in p['stages']]
        self.assertLess(stages.index('rebuild'),stages.index('hair-roots'))
        self.assertLess(stages.index('hair-roots'),stages.index('hair'))
        self.assertTrue(p['hair']['growth'])
        self.assertEqual(json.loads(self.cli(*opts,'--hair-study','--plan'))['imageOutputs'],139)
        with self.assertRaisesRegex(ValueError,'No requests'):self.cli(*opts,'--offline')
        with self.assertRaisesRegex(ValueError,'Specify --hair'):self.cli(*self.create,'--hair-roots')
        self.assertFalse(self.calls.called)
        self.assertFalse(self.d.exists())

    def test_explicit_hair_study_reports_cost_before_creating_a_subject(self):
        opts=[*self.create,'--hair','curls','--hair-study']
        plan=json.loads(self.cli(*opts,'--plan'))
        self.assertEqual((plan['imageOutputs'],plan['studioJobs']),(137,3))
        p=plan['subjects'][0]
        self.assertEqual(p['studioStages'],['target','retexture','hair'])
        self.assertTrue(p['hair']['maps'] and p['hair']['volume'])
        self.assertEqual(p['hair']['style'],'curls')
        self.assertEqual(json.loads(self.cli(*opts,'--hair-mask','--plan'))['imageOutputs'],138)
        with self.assertRaisesRegex(ValueError,'No requests'):self.cli(*opts,'--offline')
        with self.assertRaisesRegex(ValueError,'Specify --hair'):self.cli(*self.create,'--hair-study')
        self.assertFalse(self.calls.called)
        self.assertFalse(self.d.exists())

    def test_reference_hair_can_omit_perception_without_omitting_volume_or_scalp(self):
        opts=[*self.create,'--hair','recipe','--hair-roots']
        for flag,count in [('--hair-study-rgb',131),('--hair-study',139)]:
            data=json.loads(self.cli(*opts,flag,'--plan'))
            p=data['subjects'][0]
            self.assertEqual(p['hair']['style'],'reference')
            self.assertTrue(p['hair']['volume'] and p['hair']['growth'])
            self.assertEqual(p['hair']['maps'],flag=='--hair-study')
            self.assertEqual(data['imageOutputs'],count)
            self.assertEqual(p['studioStages'],['target','retexture','hair'])
            step=next(k for k in p['stages'] if k['stage']=='hair-views')
            self.assertEqual(len(step['outputs']),count-130)
            if flag=='--hair-study-rgb':
                self.assertEqual(step['outputs'],['hair/views.png'])
                self.assertEqual(len(step['local']),4)
                self.assertTrue(all(k.endswith('.jpg') for k in step['local']))
        self.assertFalse(self.d.exists())
        self.calls.assert_not_called()

    def test_public_guide_reports_fresh_costs_without_paths_or_receipts(self):
        from studies import build_route
        self.init()
        job.write(self.d/'concept.json',{'model':'nano-banana-3','private':'never-publish'})
        hair={'studies':{'hair-mask':'opaque','hair-volume':'private-value'}}
        asset={'subject':{'faceOnly':True},'fitting':{'views':17},'surfaces':['tripo']}
        guide=build_route(self.d,asset,hair)
        self.assertEqual(guide['concept'],'nano')
        self.assertEqual(sum(row.get('images',0) for row in guide['steps']),131)
        self.assertEqual(sum(row.get('studio',0) for row in guide['steps']),3)
        self.assertTrue(all(set(row)<={'id','images','studio'} for row in guide['steps']))
        self.assertNotIn('private',json.dumps(guide))
        self.assertNotIn('never-publish',json.dumps(guide))
        self.assertNotIn(str(self.root),json.dumps(guide))
        hair['studies'].update({'hair-normal':'n','hair-depth':'d'})
        full=build_route(self.d,asset,hair)
        self.assertEqual(sum(row.get('images',0) for row in full['steps']),139)
        self.assertFalse(self.calls.called)

    def test_existing_study_requires_inputs_before_requesting_the_rest(self):
        self.init()
        job.write(self.d/'hair.json',dict(style='knot',volume=True,maps=True))
        with self.assertRaisesRegex(ValueError,'hair study inputs'):
            self.cli(*self.create,'--hair','recipe')
        self.assertFalse(self.calls.called)
        plan=json.loads(self.cli('hair','demo','--plan'))
        self.assertIn('sources/demo/hair/volume.glb',plan['subjects'][0]['missing'])
        self.assertIn('sources/demo/hair/east-normal.png',plan['subjects'][0]['missing'])

    def test_repeated_id_must_match_source_and_recipe(self):
        self.init()
        self.assertEqual(json.loads(self.cli(*self.create,'--plan'))['subjects'][0]['input'],'existing')
        self.cli('create','demo','--image',str(self.d/'concept.png'),'--plan')
        before=cs.digest(self.d/'concept.png')
        Image.new('RGB',(42,60),(8,20,90)).save(self.image)
        with self.assertRaisesRegex(ValueError,'different portrait'):self.cli(*self.create)
        self.assertEqual(cs.digest(self.d/'concept.png'),before)
        alt=job.read(self.d/'recipe.json')
        alt['age']=.84
        job.write(self.root/'alt.json',alt)
        with self.assertRaisesRegex(ValueError,'different recipe'):
            self.cli('create','demo','--recipe',str(self.root/'alt.json'))
        self.assertFalse(self.calls.called)

    def test_invalid_recipe_does_not_reserve_id(self):
        invalid=self.root/'invalid.json'
        job.write(invalid,{'name':'incomplete'})
        with self.assertRaisesRegex(ValueError,'Missing recipe'):
            self.cli('init','demo',str(self.image),'--recipe',str(invalid))
        self.assertFalse(self.d.exists())
        self.init()

    def test_changed_evidence_stops_before_purchase(self):
        self.init()
        Image.new('RGB',(4,4)).save(self.d/'front.png')
        job.write(self.d/'front.json',{'sha256':'corrupt'})
        with self.assertRaisesRegex(ValueError,'Changed capture'):self.cli(*self.create)
        self.assertFalse(self.calls.called)

    def test_resume_skips_complete_stages(self):
        self.init()
        todo=job.schedule(self.d)
        self.assertEqual(todo['imageOutputs'],128)
        for group in todo['stages']:
            for key in group.get('outputs',[])+group.get('local',[]):
                path=self.d/key
                path.parent.mkdir(parents=True,exist_ok=True)
                path.touch()
        for key in ('target','retexture'):(self.d/(key+'.glb')).touch()
        self.assertTrue(job.schedule(self.d)['offlineReady'])
        (self.d/'performance/full.png').unlink()
        pending=job.schedule(self.d)
        self.assertEqual(pending['imageOutputs'],1)
        self.assertEqual([s['stage'] for s in pending['stages'] if s['status']=='capture'],['fit-capture'])
        (self.d/'performance/full.png').touch()
        (self.d/'performance/speech0.png').unlink()
        self.assertTrue(job.schedule(self.d)['offlineReady'])

    def test_capture_checkpoint_uses_same_budget_and_never_publishes(self):
        args=(*self.create,'--capture-only')
        p=json.loads(self.cli(*args,'--plan'))
        self.assertEqual(p['imageOutputs'],json.loads(self.cli(*self.create,'--plan'))['imageOutputs'])
        self.assertFalse(any(s['stage']=='publish' for s in p['subjects'][0]['stages']))
        with self.assertRaisesRegex(ValueError,'exceeds'):self.cli(*args,'--max-images','0')
        with self.assertRaisesRegex(ValueError,'requires a rebuilt head'):
            self.cli(*args,'--hair','recipe','--hair-roots','--plan')
        self.init()
        empty=dict(offlineReady=True,localOnly=True,subject='demo',fitted=True,imageOutputs=0,
                   studioStages=[],stages=[dict(stage='fit-capture',status='cached')])
        with patch.object(job,'schedule',side_effect=lambda *a,**kw:empty.copy()), \
                patch.object(thrum,'check_captures') as check,patch.object(job,'build_checked') as build:
            self.cli(*args,'--offline')
            check.assert_called_with(self.d,fitted=True)
            build.assert_not_called()
        self.assertEqual(job.read(self.exports/'run.json')['state'],'captured')
        self.assertFalse(self.web.exists())

    def test_handoff_has_separate_exit_and_no_viewer(self):
        with patch.object(thrum,'capture'),patch.object(thrum,'studio',return_value=False):
            with self.assertRaises(SystemExit) as exc:self.cli(*self.create)
        self.assertEqual(exc.exception.code,3)
        receipt=job.read(self.exports/'run.json')
        self.assertEqual((receipt['stage'],receipt['state']),('target','handoff'))
        self.assertNotIn(str(self.root),json.dumps(receipt))
        self.assertFalse(self.web.exists())

    def test_handoff_preserves_earlier_service_choices(self):
        with patch.object(thrum,'capture'),patch.object(thrum,'studio',return_value=False):
            with self.assertRaises(SystemExit):self.cli(*self.create,'--skip-retexture')
        retry=json.loads(self.cli('create','demo','--plan'))
        self.assertEqual(retry['imageOutputs'],128)
        self.assertTrue(retry['subjects'][0]['fitted'])
        self.assertEqual(retry['subjects'][0]['studioStages'],['target'])
        change=json.loads(self.cli('create','demo','--basic','--retexture','--plan'))
        self.assertEqual((change['imageOutputs'],change['studioJobs']),(25,2))

    def test_studio_handoff_checks_truncation_and_retexture_source(self):
        import struct
        self.init()
        path=self.d/'target.glb'
        path.write_bytes(b'glTF')
        with self.assertRaisesRegex(ValueError,'binary glTF'):self.cli(*self.create)
        body=json.dumps({'asset':{'version':'2.0'},'meshes':[{}]}).encode()
        body+=b' '*(-len(body)%4)
        blob=struct.pack('<4sIII4s',b'glTF',2,len(body)+32,len(body),b'JSON')+body+struct.pack('<I4sI',4,b'BIN'+bytes(1),0)
        path.write_bytes(blob[:-1])
        with self.assertRaisesRegex(ValueError,'binary glTF'):cs.validate_glb(path)
        path.write_bytes(blob)
        cs.validate_glb(path)
        with self.assertRaisesRegex(ValueError,'original model ID'):
            self.cli(*self.create,'--adapter',str(self.image))
        self.assertFalse(self.calls.called)

    def test_crop_repair_preserves_the_original_pixels(self):
        path=self.root/'rim.png'
        image=Image.new('RGB',(16,16))
        image.save(path)
        before=cs.digest(path)
        self.assertFalse(cs.local_plate_ready(path))
        with self.assertRaisesRegex(ValueError,'matching pixels'):
            cs.save_plate(path,Image.new('RGB',(16,16),'white'),{})
        self.assertFalse(cs.local_plate_ready(path))
        cs.save_plate(path,image,{'cell':True})
        self.assertTrue(cs.local_plate_ready(path))
        self.assertEqual(before,cs.digest(path))

    def test_mid_capture_failure_never_exports_secrets(self):
        with patch.object(thrum,'capture',side_effect=ValueError('private provider details')):
            with self.assertRaises(ValueError):self.cli(*self.create)
        record=job.read(self.exports/'run.json')
        self.assertEqual((record['stage'],record['state']),('capture','failed'))
        self.assertNotIn('private provider details',json.dumps(record))
        self.assertFalse(self.web.exists())

    def test_no_half_written_image_on_encoder_failure(self):
        output=self.root/'front.png'
        with Image.open(self.image) as image:
            with patch.object(image,'save',side_effect=OSError('full')):
                with self.assertRaises(OSError):banana.publish(output,image,{})
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix('.json').exists())
            with redirect_stdout(io.StringIO()):banana.publish(output,image,{'inputs':{}})
        self.assertEqual(job.read(output.with_suffix('.json'))['sha256'],cs.digest(output))

    def test_capture_lock_clears_after_interruption(self):
        with job.lock(self.root,'demo'):
            with self.assertRaisesRegex(ValueError,'Another creation'):
                with job.lock(self.root,'demo'):pass
        with job.lock(self.root,'demo'):pass

    def test_release_cancellation_between_backup_and_promotion(self):
        work=self.root/'work'
        actor=self.web/'demo'
        actor.mkdir(parents=True)
        (actor/'lod0.glb').write_text('accepted')
        (work/'exports/demo').mkdir(parents=True)
        incoming=work/'web/public/characters/demo'
        incoming.mkdir(parents=True)
        (incoming/'lod0.glb').write_text('new')
        original=Path.replace
        def interrupt_after_move(src,dest):
            value=original(src,dest)
            if src==actor:raise KeyboardInterrupt
            return value
        with patch.object(Path,'replace',interrupt_after_move):
            with self.assertRaises(KeyboardInterrupt):job.install(self.root,work,'demo',lambda:None)
        self.assertEqual((actor/'lod0.glb').read_text(),'accepted')
        self.assertEqual((incoming/'lod0.glb').read_text(),'new')

    def test_candidate_rejects_changed_models_and_maps(self):
        self.exports.mkdir(parents=True)
        actor=self.web/'demo'
        actor.mkdir(parents=True)
        models=[self.exports/'face.glb',*(actor/f'lod{k}.glb' for k in range(3))]
        for path in models:path.write_text('v1')
        entry={'sha256':cs.digest(models[0]),'channels':52}
        audit=dict(portrait=entry,levels=[entry]*3)
        job.write(self.exports/'checks/asset-audit.json',{'demo':audit})
        job.write(actor/'asset.json',dict(levels={str(i):dict(triangles=4) for i in range(3)}))
        job.write(self.exports/'face.json',{})
        for f in ('wrinkles.png','blink.png'):
            for d in (actor,self.exports):(d/f).write_text('current')
        from studies import resources
        with self.assertRaisesRegex(ValueError,'asset revisions'):job.candidate(self.root,'demo',False)
        job.write(actor/'asset.json',dict(job.read(actor/'asset.json'),resources=resources(actor)))
        job.candidate(self.root,'demo',False)
        for file in models:
            file.write_text('modified')
            with self.assertRaisesRegex(ValueError,'changed after verification'):job.candidate(self.root,'demo',False)
            file.write_text('v1')
        (self.exports/'wrinkles.png').write_text('old')
        with self.assertRaisesRegex(ValueError,'differs from the viewer'):job.candidate(self.root,'demo',False)

    def test_bad_release_leaves_last_published_actor_intact(self):
        work=self.root/'work'
        for root,version in [(work,'new'),(self.root,'old')]:
            for rel in ('exports/demo/face.glb','exports/demo/review/review.json','exports/demo/checks/contacts.json',
                        'web/public/characters/demo/lod0.glb'):
                file=root/rel
                file.parent.mkdir(parents=True,exist_ok=True)
                file.write_text(version)
        (self.exports/'face.blend').write_text('old version')
        (self.exports/'preview.png').write_text('old preview')
        decision=self.exports/'review/decisions/id.json'
        job.write(decision,{'action':'retain'})
        def fail():raise OSError('catalog update failed')
        with self.assertRaises(OSError):job.install(self.root,work,'demo',fail)
        for path in [self.exports/'face.glb',self.web/'demo/lod0.glb',self.exports/'checks/contacts.json']:
            self.assertEqual(path.read_text(),'old')
        self.assertTrue((self.exports/'face.blend').is_file())
        job.install(self.root,work,'demo',lambda:None)
        self.assertFalse((self.exports/'face.blend').exists())
        self.assertFalse((self.exports/'preview.png').exists())
        self.assertEqual(next((self.exports/'history').glob('*/face.blend')).read_text(),'old version')
        for path in [self.exports/'face.glb',self.web/'demo/lod0.glb',self.exports/'checks/contacts.json']:
            self.assertEqual(path.read_text(),'new')
        self.assertEqual(job.read(decision),{'action':'retain'})


if __name__=='__main__':unittest.main()
