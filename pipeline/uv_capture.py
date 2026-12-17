"""Experimental single-call full UV albedo. Keep the renderer/test robust to layout drift."""
from views import *
from bake import pad
def prepare(name):
    fit=conform(name)
    j,_=skeleton(fit.v)
    m=head_mesh(fit,face_shapes(fit),j)
    _,uv,_,_,_,f,_=m.frame()
    path=fit.d/'scan';n=3072
    # Keep one immutable pre-experiment material, independent of subsequent bakes.
    guide=path/'original.jpg'
    if not guide.exists():guide.write_bytes((fit.d/'maps/base.jpg').read_bytes())
    for k in ['normal.jpg','orm.png','neck.jpg']:
        dest=path/('original-'+k)
        if not dest.exists():dest.write_bytes((fit.d/'maps'/k).read_bytes())
    image=read(guide)
    tex=path/'template.png'
    valid=raster(np.c_[uv*[n,-n]+[-.5,n-.5],np.ones(len(uv))],f,n)[0]>=0
    if not tex.exists():
        Image.fromarray(np.where(valid[:,:,None],image,np.uint8(35))).save(tex)
    Image.fromarray(valid.astype('uint8')*255).save(path/'island.png')

BRIEF="""Deliver a single seamless FULL HEAD diffuse/albedo TEXTURE in the exact custom unwrapped UV coordinate system of image 1. This is a material for a photoreal digital double. Do not produce a head portrait. Edit the pixels of the first image as a UV texture. Keep the exact positions of eyes, lips, brows, nostrils, ears, forehead, temples and scalp AND the exact UV island border and empty charcoal background. Every detail must remain pixel-aligned, no change of size or crop. Keep the mouth and eyelid seams in place. Replace the blurred texels, directional shadows and stretches at the sides, ears, under jaw and rear skull with believable full high-resolution detail from this exact individual's photographic references. Match all distinctive details, skin hue, age, scars, stubble, freckles, wrinkles, pore detail and fine hair follicles. No eyeballs or teeth painted in, just the closed dark openings in the existing atlas. Remove scalp hair to expose skin, match the bald photographic captures. Only natural pigment. Flat cross-polarized light, remove highlights and all directional shading. No labels or watermark."""
def uv(name):
    d=ROOT/'sources'/name
    path=d/'scan'
    generate(path/'directUV.png',BRIEF,[path/'template.png',d/'front.png',path/'west.jpg',path/'east.jpg'],size='4K')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--generate',action='store_true')
    o=a.parse_args()
    if o.generate:
        with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(uv,o.names))
    else:
        for c in o.names:prepare(c)
