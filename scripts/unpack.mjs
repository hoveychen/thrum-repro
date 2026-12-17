// Unpack the single-primitive Tripo Studio GLB into temporary arrays for fitting.
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js'
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
const [, , file,dir] = process.argv
const src=readFileSync(file), len=src.readUInt32LE(12)
const json=JSON.parse(src.subarray(20,20+len).toString())
const data=src.subarray(28+len)
if(json.meshes.length!==1 || json.meshes[0].primitives.length!==1 || json.nodes.length!==1)
  throw new Error('Expected single target in default export orientation')
const p=json.meshes[0].primitives[0]
mkdirSync(dir,{recursive:true})
await MeshoptDecoder.ready
function view(i) {
  const b=json.bufferViews[i], c=b.extensions?.EXT_meshopt_compression
  if(!c) return data.subarray(b.byteOffset||0,(b.byteOffset||0)+b.byteLength)
  const out=new Uint8Array(b.byteLength)
  MeshoptDecoder.decodeGltfBuffer(out,c.count,c.byteStride,data.subarray(c.byteOffset,c.byteOffset+c.byteLength),c.mode,c.filter)
  return out
}
for(const [k,i] of Object.entries({v:p.attributes.POSITION,uv:p.attributes.TEXCOORD_0,f:p.indices})) {
 const a=json.accessors[i]
 if(a.componentType!==(k==='f'?5125:5126)) throw new Error('Expected float32 attributes, uint32 indices')
 writeFileSync(dir+'/'+k+'.bin',view(a.bufferView).subarray(a.byteOffset??0))
}
const mat=json.materials[p.material].pbrMetallicRoughness
writeFileSync(dir+'/color.jpg',view(json.images[json.textures[mat.baseColorTexture.index].source].bufferView))
