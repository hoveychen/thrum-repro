import test from 'node:test'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readAsset,checkLayouts,AssetMismatch} from '../web/assets.js'

test('a stale response is never bound to the rig',async()=>{
  const sha=createHash('sha256').update('same').digest('hex')
  const revisions={'skin.png':sha}
  const calls=[]
  const bytes=await readAsset('/a/','skin.png',revisions,async(url,options)=>{
    calls.push([url,options.cache])
    return new Response(calls.length===1?'old':'same')
  })
  assert.equal(new TextDecoder().decode(bytes),'same')
  assert.deepEqual(calls,['default','reload'].map(mode=>['/a/skin.png?rev='+sha,mode]))
  await assert.rejects(readAsset('/a/','skin.png',revisions,async()=>new Response('old')),AssetMismatch)
  await assert.rejects(readAsset('/a/','missing',revisions),AssetMismatch)
})

test('cross-generation speech and expression tiles fail before drawing',()=>{
  const meta={lipAtlas:{layout:[4,2],voiceRow:{tileSize:512,offsetY:2048,states:Array(8)}},
              strainAtlas:{width:1536,height:4096}}
  const frame=(width,height)=>({image:{width,height}})
  const now=frame(4096,2560),old=frame(4096,2048)
  const check=(lips,strain=frame(1536,4096))=>checkLayouts(meta,lips,strain,null)
  check([now,now])
  assert.throws(()=>check([now,old]),AssetMismatch)
  assert.throws(()=>check([old,old]),AssetMismatch)
  assert.throws(()=>check([now,now],frame(1536,3072)),AssetMismatch)
  checkLayouts({lipAtlas:{layout:[4,2]}},[old,old],null,null)
})
