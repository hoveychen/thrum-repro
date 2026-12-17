// Build a standalone offline inspection page from a private beard study.
import {readFile,writeFile} from 'node:fs/promises'
import {join} from 'node:path'
import {createHash} from 'node:crypto'
import {rolldown} from 'rolldown'

const dir=process.argv[2]
const info=JSON.parse(await readFile(join(dir,'preview.json')))
const data={}
for(const key of ['beard.bin','lod0.glb']){
  const bytes=await readFile(join(dir,key))
  if(createHash('sha256').update(bytes).digest('hex')!==info.resources[key])throw Error('Stale '+key)
  data[key]=bytes.toString('base64')
}
const bundle=await rolldown({input:'scripts/beard_view.mjs'})
const {output:[{code}]}=await bundle.generate({format:'iife',minify:true})
await bundle.close()
const license=await readFile('node_modules/three/LICENSE','utf8')
const title=info.subject.replace(/[^a-z0-9_]/gi,'')
const markup=`<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thrum • Beard study</title>
<style>
*{box-sizing:border-box}body{background:#121617;color:#f5f2ea;font:15px/1.5 system-ui;margin:0}
main{width:min(1120px,94vw);margin:3vh auto}header,section,label{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between}h1{font-size:clamp(22px,3vw,34px);margin:0;letter-spacing:-.03em}
small{font:12px monospace;letter-spacing:.11em;color:#9ce3ce}p{color:#c3c6c6;margin:8px 0 16px}
canvas{display:block;width:100%;height:min(64vh,64vw);background:#262c2e;border-radius:6px;touch-action:none;cursor:grab}
section{margin:18px 0;gap:14px 26px}input{accent-color:#9ce3ce;max-width:31vw}
button{color:#f5f2ea;background:#24302e;border:1px solid #54615d;border-radius:6px;padding:8px 14px;cursor:pointer;font:inherit}
button[aria-pressed=true]{color:#102520;background:#9ce3ce}span{text-transform:capitalize}
</style><main><small>THRUM &nbsp; / &nbsp; FIRST SCULPT</small>
<header><h1><span>${title}</span> · Beard study</h1><div>
<button id="fibres" aria-pressed="true">Strands</button>
<button id="clay" aria-pressed="false">Clay</button></div></header>
<p id="status">Loading the first sculpt…</p>
<canvas aria-label="Interactive beard and lower face"></canvas>
<section>
<label>Turn <input id="turn" type="range" min="-78" max="78" value="0"></label>
<label>Smile <input id="smile" type="range" min="0" max="70" value="0"></label>
<label>Jaw <input id="jaw" type="range" min="0" max="38" value="0"></label>
<button id="reset">Reset</button></section>
<p>Drag to rotate. Switch to clay to isolate the strands from the captured colour. This early mesh omits the mouth interior and the final expression fit.</p>
</main><script>window.study=${JSON.stringify({info,data}).replaceAll('<','\\u003c')};</script>
<script>${code.replace(/<\/script/gi,'<\\/script')}</script><!-- ${license} --></html>`
await writeFile(join(dir,'index.html'),markup)
