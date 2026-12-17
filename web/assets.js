// Pin meshes and animated skin maps to a single published asset manifest.
// A URL revision separates browser caches. A digest also checks stale proxies
// and catches files that change while a new build is being installed.
export class AssetMismatch extends Error {}

export async function readAsset(path,file,resources,request=fetch){
  const revision=resources?.[file]
  if(resources&&!/^[0-9a-f]{64}$/.test(revision))throw new AssetMismatch('Missing revision for '+file)
  const url=path+file+(revision?'?rev='+revision:'')
  for(let i=0;i<2;i++){
    const response=await request(url,{cache:i?'reload':revision?'default':'no-cache'})
    if(!response.ok)throw Error('Could not load '+file+' ('+response.status+')')
    const bytes=await response.arrayBuffer()
    // Web Crypto is available on localhost and HTTPS. Plain HTTP on a LAN
    // still gets cache separation and the decoded layout checks below.
    if(!revision||!globalThis.crypto?.subtle)return bytes
    const digest=await crypto.subtle.digest('SHA-256',bytes)
    const actual=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,'0')).join('')
    if(actual===revision)return bytes
  }
  throw new AssetMismatch('Different build of '+file)
}

export async function readMap(loader,path,file,resources){
  const bytes=await readAsset(path,file,resources)
  const type=file.endsWith('.png')?'image/png':'image/jpeg'
  const url=URL.createObjectURL(new Blob([bytes],{type}))
  try{return await loader.loadAsync(url)}
  finally{URL.revokeObjectURL(url)}
}

export function checkLayouts(info,lips,strain,orbital){
  if(info.lipAtlas){
    const {layout,voiceRow}=info.lipAtlas
    const [a,b]=lips.map(t=>t.image)
    if(!a||!b||a.width!==b.width||a.height!==b.height)
      throw new AssetMismatch('Lip colour and normal sizes disagree')
    if(layout){
      const [cols,rows]=layout
      const tile=a.width/cols
      if(!Number.isInteger(tile)||tile*rows+(voiceRow?.tileSize||0)!==a.height||
        (voiceRow&&(voiceRow.offsetY!==tile*rows||voiceRow.tileSize*voiceRow.states.length!==a.width)))
        throw new AssetMismatch('Lip tiles disagree with the expression layout')
    }
  }
  for(const [meta,map] of [[info.strainAtlas,strain],[info.orbitalAtlas,orbital]]){
    if(!meta||!map)continue
    const {width,height}=map.image
    if((meta.width&&width!==meta.width)||(meta.height&&height!==meta.height)||
       (meta.rows&&height%meta.rows)||(meta.columns&&width%meta.columns))
      throw new AssetMismatch('Wrong tile dimensions in '+meta.file)
  }
}
