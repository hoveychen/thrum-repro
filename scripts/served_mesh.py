"""Bind captured films and frame times to the GLB consumed by the loader."""
import json


def observe(page,subject,level):
    """Hash the unmodified reader result once before the warm-up.

    Leave fetch, the response, the array buffer and the render loop intact.
    Only the digest crosses the browser protocol. Routing the binary through
    the test process would buffer several more copies of a production GLB.
    """
    target=f'/characters/{subject}/lod{level}.glb'
    page.add_init_script("""(() => {
        const path=%s, read=Response.prototype.arrayBuffer
        Response.prototype.arrayBuffer=function(...args){
            const result=read.apply(this,args)
            // Three may build a new response around a progress stream
            // and omit its URL. Confirm the GLB header and resource path.
            result.then(buf=>{
                if(buf.byteLength<12 || new DataView(buf).getUint32(0,true)!==0x46546c67)return
                if(!performance.getEntriesByType('resource').some(r=>new URL(r.name).pathname===path))return
                window.__thrumMeshHash=crypto.subtle.digest('SHA-256',buf)
                  .then(hash=>Array.from(new Uint8Array(hash),x=>x.toString(16).padStart(2,'0')).join(''))
                Response.prototype.arrayBuffer=read
            },()=>{})
            return result
        }
    })()"""%json.dumps(target))
    def digest():
        value=page.evaluate('window.__thrumMeshHash')
        if not value or len(value)!=64:raise ValueError('Missing GLB digest for '+target)
        return value
    return digest
