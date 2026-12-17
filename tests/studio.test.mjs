import test from 'node:test'
import assert from 'node:assert/strict'
import {readFile,mkdir,mkdtemp,writeFile} from 'node:fs/promises'
import {resolve} from 'node:path'
import {execute,requestFor} from '../pipeline/studio.mjs'

async function scenario(){
  await mkdir('.cache',{recursive:true})
  const workspace=await mkdtemp(resolve('.cache/studio-test-'))
  const name='demo',d=resolve(workspace,'sources',name)
  await mkdir(resolve(d,'scan'),{recursive:true})
  const receipts=JSON.parse(await readFile(new URL('./fixtures/studio.json',import.meta.url),'utf8'))
  for(const stage of ['target','retexture']){
    const used=receipts[stage]
    const q=requestFor(stage)
    assert.deepEqual(used.config,q.config)
    assert.deepEqual(used.images,q.images)
    for(const f of Object.values(q.images))await writeFile(resolve(d,f),Uint8Array.of(255,216,1,2,255,217))
  }
  let counter=0
  const queue=new Map(),calls=[],puts=[]
  function job(type,fields){
    const t={task_id:type+'-'+counter,task_type:type,status:'submit'}
    queue.set(t.task_id,{...t,...fields,status:'success'})
    return {task:t}
  }
  const opts={name,workspace,sleep:async()=>{},
    async callTool(tool,args){
      calls.push(tool)
      if(tool==='tripo_create_image_upload_grant'){
        assert.equal(args.size_bytes,6)
        const key='ephemeral-'+(++counter)
        return {structuredContent:{upload_grant:{object_key:key,required_headers:{'x-upload':'temporary'},upload_url:'https://mock.invalid/'+key}}}
      }
      if(tool==='tripo_multiview_to_model'||tool==='tripo_texture_model'){
        const keys=args.images||args
        for(const view of ['front','left','back','right'])assert.ok(puts.includes(keys[view]))
        if(args.images)assert.equal(args.source_model_id,'id4')
        assert.ok(args.idempotency_key)
        return job('generate',{model_ids:['id'+counter]})
      }
      if(tool==='tripo_get_model_task')return {task:queue.get(args.task_id)}
      if(tool==='tripo_export_model')return job('export',{export_id:args.source_model_id})
      if(tool==='tripo_get_model_export')return {export:{format:'glb',source_model_id:args.export_id,download_url:'https://mock.invalid/download'}}
      throw Error('Unexpected operation')
    },
    async fetcher(url,args){
      if(args.method==='PUT'){
        assert.equal(args.headers['x-upload'],'temporary')
        puts.push(new URL(url).pathname.slice(1))
        return {ok:true}
      }
      const glb=Buffer.alloc(32)
      glb.write('glTF');glb.writeUInt32LE(2,4);glb.writeUInt32LE(32,8)
      return {ok:true,arrayBuffer:async()=>glb}
    }}
  return {opts,calls,d}
}
test('Both four-view contracts match the real receipts and persist no transfer addresses',async()=>{
  const {opts,calls,d}=await scenario()
  for(const stage of ['target','retexture']){
    const x=await execute({...opts,stage})
    assert.equal(x.bytes,32)
    const length=calls.length
    assert.deepEqual(await execute({...opts,stage}),{cached:true})
    assert.equal(calls.length,length)
    const report=await readFile(resolve(d,stage+'.json'),'utf8')
    assert.doesNotMatch(report,/ephemeral|https:|required_headers|idempotency_key/)
  }
})
test('An interrupted poll resumes the same task and does not submit again',async()=>{
  const {opts,calls}=await scenario()
  opts.stage='target'
  const skip=async(n,a)=>{if(n==='tripo_get_model_task')throw Error('offline');return opts.callTool(n,a)}
  await assert.rejects(execute({...opts,callTool:skip}),/outcome unknown/)
  await execute(opts)
  assert.equal(calls.filter(n=>n==='tripo_multiview_to_model').length,1)
})
test('Unconfirmed admission blocks automatic resubmission',async()=>{
  const {opts,calls}=await scenario()
  opts.stage='target'
  const skip=async(n,a)=>{if(n==='tripo_multiview_to_model')throw Error('no reply');return opts.callTool(n,a)}
  await assert.rejects(execute({...opts,callTool:skip}),/outcome unknown/)
  await assert.rejects(execute(opts),/original submission/)
  assert.equal(calls.filter(n=>n==='tripo_create_image_upload_grant').length,4)
})
test('Hair uses independent views, request cache, receipt and model path',async()=>{
  const {opts,calls,d}=await scenario()
  const q=requestFor('hair')
  assert.equal(q.tool,'tripo_multiview_to_model')
  assert.deepEqual(q.images,{front:'hair/face.jpg',left:'hair/west.jpg',back:'hair/back.jpg',right:'hair/east.jpg'})
  await mkdir(resolve(d,'hair'))
  for(const f of Object.values(q.images))await writeFile(resolve(d,f),Uint8Array.of(255,216,3,7,255,217))
  const job={...opts,stage:'hair'}
  assert.equal((await execute(job)).bytes,32)
  assert.equal((await execute(job)).cached,true)
  assert.equal(calls.filter(n=>n==='tripo_multiview_to_model').length,1)
  await assert.rejects(readFile(resolve(d,'target.glb')),/ENOENT/)
  const receipt=await readFile(resolve(d,'hair/volume.json'),'utf8')
  assert.deepEqual(JSON.parse(receipt).images,q.images)
  assert.doesNotMatch(receipt,/ephemeral|https:|required_headers|idempotency_key/)
})
