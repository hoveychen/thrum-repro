import fs from 'node:fs/promises'
import path from 'node:path'
import validator from 'gltf-validator'
const args=process.argv.slice(2)
let out
if(args[0]==='--out'){args.shift();out=args.shift()}
if(args.length===0)throw Error('Provide at least one .glb')
const summary={}
for(const file of args){
  const bytes=await fs.readFile(file)
  const report=await validator.validateBytes(new Uint8Array(bytes),{uri:file,maxIssues:2000})
  const {numErrors,numWarnings,numInfos,messages}=report.issues
  const codes={}
  for(const item of messages) {
    codes[item.code]??={n:0,msg:item.message,at:item.pointer}
    codes[item.code].n++
  }
  const rel=path.relative(process.cwd(),file)
  summary[rel]={numErrors,numWarnings,numInfos,codes}
  console.log(rel,{numErrors,numWarnings,numInfos})
  if(numErrors||numWarnings){process.exitCode=1;console.log(codes)}
}
if(out){
  await fs.mkdir(path.dirname(out),{recursive:true})
  await fs.writeFile(out,JSON.stringify(summary,null,2)+'\n')
}
