// Local Studio adapter for a Codex host with an authorised "tripo" MCP
// connection. No prompts, model turns, stored threads, or token handling.
// The main build and replay commands don't start this optional host.
import {spawn} from 'node:child_process'
import {createInterface} from 'node:readline'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {dirname,resolve} from 'node:path'
import {readFile} from 'node:fs/promises'
const root=resolve(dirname(fileURLToPath(import.meta.url)),'..')
const allowed=new Set([
  'tripo_create_image_upload_grant','tripo_multiview_to_model','tripo_texture_model',
  'tripo_get_model_task','tripo_get_model_export','tripo_export_model',
  'tripo_get_model_task_by_idempotency_key'
])
let cli,ready,counter=0
const waiting=new Map()
function closePending(message){
  for(const entry of waiting.values())entry.reject(new Error(message))
  waiting.clear()
}
function send(data){cli.stdin.write(JSON.stringify(data)+'\n')}
function request(method,params){
  return new Promise((resolve,reject)=>{
    const id=++counter
    const timeout=setTimeout(()=>{
      waiting.delete(id)
      reject(new Error('Studio host timeout at '+method))
    },180000)
    const settle=fn=>v=>{clearTimeout(timeout);fn(v)}
    waiting.set(id,{resolve:settle(resolve),reject:settle(reject),method})
    send({id,method,params})
  })
}
async function connect(){
  cli=spawn('codex',['app-server','--stdio'],{cwd:root,stdio:['pipe','pipe','ignore']})
  cli.once('error',()=>closePending('Cannot launch local Codex host'))
  cli.once('exit',()=>closePending('Studio host closed'))
  cli.stdin.on('error',()=>closePending('Could not write to the Studio host'))
  createInterface({input:cli.stdout}).on('line',line=>{
    let msg
    try{msg=JSON.parse(line)}catch{return}
    if(msg.id==null)return
    if(msg.method){
      // An unattended adapter must never answer an approval request.
      send({id:msg.id,error:{code:-32601,message:'Interactive request requires the desktop host'}})
      console.error('Interactive Studio action required in the desktop host.')
      return
    }
    const entry=waiting.get(msg.id)
    if(!entry)return
    waiting.delete(msg.id)
    if(msg.error)return entry.reject(new Error('Host failed '+entry.method+' ('+msg.error.code+')'))
    entry.resolve(msg.result)
  })
  await request('initialize',{clientInfo:{name:'thrum_studio',title:'Thrum Studio bridge',version:'1.0.0'},
                             capabilities:{experimentalApi:true}})
  send({method:'initialized'})
  // The host scopes external tools to a context. No turn is started.
  const context=await request('thread/start',{cwd:root,ephemeral:true})
  const threadId=context.thread.id
  const list=await request('mcpServerStatus/list',{serverName:'tripo',detail:'toolsAndAuthOnly',threadId})
  const server=list.data.find(x=>x.name==='tripo')
  if(!server?.tools?.tripo_get_model_task)throw new Error('Connect Tripo Studio in this host first.')
  return {threadId,tools:server.tools}
}

export async function callTool(tool,args){
  if(!allowed.has(tool))throw new Error('Unsupported Studio operation')
  const {threadId,tools}=await (ready??=connect())
  if(!tools[tool])throw new Error('This Studio connection does not offer '+tool)
  const response=await request('mcpServer/tool/call',{server:'tripo',threadId,tool,arguments:args})
  if(response.isError)throw new Error('Studio declined '+tool)
  if(!response.structuredContent){
    const text=response.content?.find(block=>block.type==='text')?.text
    if(text)try{response.structuredContent=JSON.parse(text)}catch{}
  }
  return response
}

export function close(){
  if(!cli)return
  cli.stdin.end()
  const child=cli
  setTimeout(()=>{if(child.exitCode===null)child.kill()},2400).unref()
  ready=null
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  try{
    const id=process.argv[2]
    if(!/^[a-z][a-z0-9_-]*$/.test(id||''))throw new Error('Supply an existing character ID for a read-only test')
    const record=JSON.parse(await readFile(resolve(root,'sources',id,'target.json'),'utf8'))
    const task_id=record.task?.task_id
    if(!task_id)throw new Error('No Studio target task recorded')
    const result=await callTool('tripo_get_model_task',{task_id})
    if(result.structuredContent?.task?.task_id!==task_id)throw new Error('Studio task mismatch')
    console.log(id,'Studio target status',result.structuredContent.task.status)
  }finally{close()}
}
