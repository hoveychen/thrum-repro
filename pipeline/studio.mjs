// Connected personal Studio MCP adapter. The caller supplies its authorized
// callTool(name, arguments) function. No Studio credential is needed on disk.
import {createHash} from 'node:crypto'
import {readFile,writeFile,rename,stat,mkdir} from 'node:fs/promises'
import {dirname,resolve} from 'node:path'
import {fileURLToPath,pathToFileURL} from 'node:url'
const root=resolve(dirname(fileURLToPath(import.meta.url)),'..')
const digest=bytes=>createHash('sha256').update(bytes).digest('hex')
const readJSON=async file=>JSON.parse(await readFile(file,'utf8'))
const exists=async file=>{try{await stat(file);return true}catch(e){if(e.code==='ENOENT')return false;throw e}}
const delay=ms=>new Promise(r=>setTimeout(r,ms))
async function atomic(path,bytes){
  await writeFile(path+'.part',bytes)
  await rename(path+'.part',path)
}
const json=(file,v)=>atomic(file,JSON.stringify(v,null,2)+'\n')
const subset=t=>Object.fromEntries(['task_id','task_type','status','model_ids','model_version','model_family',
  'export_id','create_time','finish_time','update_time'].filter(k=>t[k]!=null).map(k=>[k,t[k]]))

export function requestFor(stage){
  if(!['target','retexture','hair'].includes(stage))throw new Error('Expected target, hair or retexture')
  const base=stage!=='retexture'
  const prefix=stage==='hair'?'hair/':base?'':'scan/'
  const config=base
    ? {family:'hd',model_version:'v3.5-20261108',face_limit:1000000,geometry_quality:'standard',
       texture:true,pbr:true,delight:true,texture_quality:'detailed'}
    : {delight:true,texture_quality:'detailed',texture_alignment:'geometry',texture_seed:39152}
  const images={front:'face',left:'west',back:'back',right:'east'}
  for(const name in images)images[name]=prefix+images[name]+'.jpg'
  return {tool:base?'tripo_multiview_to_model':'tripo_texture_model',config,images}
}
async function transfer(fetcher,url,init){
  if(new URL(url).protocol!=='https:')throw Error('Studio transfer requires HTTPS')
  try{
    const response=await fetcher(url,{...init,redirect:'error',signal:AbortSignal.timeout(240000)})
    if(!response.ok)throw Error()
    return response
  }catch{throw Error('Studio transfer failed. The signed address was omitted.')}
}
export async function execute({name,stage,callTool,fetcher=fetch,sleep=delay,workspace=root,interval=8000}){
  if(!/^[a-z][a-z0-9_-]*$/.test(name))throw Error('Invalid character ID')
  const {tool,images,config}=requestFor(stage)
  const folder=resolve(workspace,'sources',name)
  const stem=stage==='hair'?'hair/volume':stage
  const receipt=resolve(folder,stem+'.json'),model=resolve(folder,stem+'.glb')
  if(await exists(model))return {cached:true}
  if(process.env.THRUM_OFFLINE==='1'&&fetcher===fetch)throw Error('Studio submissions are disabled offline')
  const source=stage==='retexture'?(await readJSON(resolve(folder,'target.json'))).task?.model_ids?.[0]:null
  if(stage==='retexture'&&!source)throw Error('The retexture needs a successful target receipt')
  const bytes={},hashes={}
  for(const [key,path] of Object.entries(images)){
    const b=await readFile(resolve(folder,path))
    if(b.length>20971520||b[0]!==255||b[1]!==216)throw Error('Invalid Studio JPEG '+path)
    bytes[key]=b
    hashes[key]=digest(b)
  }
  const id=digest(JSON.stringify({name,tool,source,config,hashes}))
  const pending=resolve(workspace,'.cache',name,'studio-'+stage+'.json')
  await mkdir(dirname(pending),{recursive:true})
  const saved=await exists(receipt)?await readJSON(receipt):null
  const checkpoint=saved||((await exists(pending))?await readJSON(pending):{provider:'Tripo Studio',images,config,hashes})
  if(checkpoint.hashes&&digest(JSON.stringify(checkpoint.hashes))!==digest(JSON.stringify(hashes)))
    throw Error('Input images changed. Use a fresh character ID to avoid stale tasks.')
  async function invoke(op,params){
    let result
    try{result=await callTool(op,params)}
    catch{throw Error('Studio request outcome unknown for '+op+'. Check the original task before retrying.')}
    if(!result||result.isError)throw Error('Studio rejected '+op+'. Consult the authorized host for recovery.')
    return result.structuredContent||result
  }
  async function submit(k,op,body){
    if(checkpoint[k])return
    if(checkpoint.submitting)throw Error('Unconfirmed Studio task. Resolve with the authorized host before resuming.')
    checkpoint.submitting=k
    await json(pending,checkpoint)
    const result=await invoke(op,{...body,idempotency_key:'thrum-'+k+'-'+id.slice(0,32)})
    if(!result.task?.task_id)throw Error('Studio submission unconfirmed. Stop and check the original task.')
    checkpoint[k]=subset(result.task)
    delete checkpoint.submitting
    await json(pending,checkpoint)
  }
  async function poll(k){
    let t=checkpoint[k]
    for(let i=0;i<450&&t.status!=='success';i++){
      if(['expire','fail','cancel'].includes(t.status))throw Error('Studio '+k+' ended with '+t.status)
      if(!['admitting','accept','submit'].includes(t.status))throw Error('Unknown Studio task state')
      await sleep(interval)
      const task=(await invoke('tripo_get_model_task',{task_id:t.task_id})).task
      if(!task||t.task_id!==task.task_id)throw Error('Studio task mismatch')
      t=checkpoint[k]=subset(task)
      await json(pending,checkpoint)
    }
    if(t.status!=='success')throw Error('Studio task is still pending. Resume this stage to poll the same task.')
    return t
  }
  if(!checkpoint.task){
    if(checkpoint.submitting)throw Error('Resolve the original submission with the authorized host')
    const keys={}
    for(const [angle,body] of Object.entries(bytes)){
      const {upload_grant:g}=await invoke('tripo_create_image_upload_grant',{content_type:'image/jpeg',size_bytes:body.length})
      if(!g?.upload_url||!g.object_key)throw Error('Invalid Studio upload grant')
      await transfer(fetcher,g.upload_url,{method:'PUT',body,headers:g.required_headers})
      keys[angle]=g.object_key
    }
    await submit('task',tool,source?{source_model_id:source,images:keys,...config}:{...keys,...config})
  }
  const t=await poll('task'),source_model_id=t.model_ids?.[0]
  if(!source_model_id)throw Error('Studio task did not return a model')
  await submit('export','tripo_export_model',{source_model_id,format:'glb',name:name+'-'+stage,texture_size:4096})
  const record=await poll('export')
  if(!record.export_id)throw Error('Missing Studio export ID')
  const file=(await invoke('tripo_get_model_export',{export_id:record.export_id})).export
  if(file?.source_model_id!==source_model_id||file.format!=='glb'||!file.download_url)
    throw Error('Unexpected Studio export')
  const response=await transfer(fetcher,file.download_url,{method:'GET'})
  const glb=Buffer.from(await response.arrayBuffer())
  if(glb.length<28||glb.subarray(0,4).toString()!=='glTF'||glb.readUInt32LE(4)!==2||glb.readUInt32LE(8)!==glb.length)
    throw Error('Invalid binary glTF export')
  checkpoint.sha256=digest(glb)
  await json(receipt,checkpoint)
  await atomic(model,glb)
  return {cached:false,bytes:glb.length}
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  const [name,stage,adapter]=process.argv.slice(2)
  if(!adapter)console.log(JSON.stringify(requestFor(stage),null,2))
  else{
    if(process.env.THRUM_OFFLINE==='1')throw Error('Studio submissions are disabled offline')
    const bridge=await import(pathToFileURL(resolve(adapter)).href)
    const {callTool}=bridge
    if(typeof callTool!=='function')throw Error('Expected an ESM adapter exporting callTool(name, args)')
    try{console.log(name,stage,await execute({name,stage,callTool}))}
    finally{await bridge.close?.()}
  }
}
