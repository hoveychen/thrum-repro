"""Lay out the real multiview camera coverage and final baked head for review."""
from PIL import Image,ImageFont,ImageDraw,ImageOps
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1]
def font(size,bold=False):
    for path in ['/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf','DejaVuSans'+('-Bold' if bold else '')+'.ttf']:
        try:return ImageFont.truetype(path,size)
        except OSError:pass
    return ImageFont.load_default(size=size)

def chart(name,out):
    d=ROOT/'sources'/name
    c=d/'scan/coverage'
    w=334
    gutter=12
    margin=31
    total=5*w+4*gutter+2*margin
    h=1094
    image=Image.new('RGB',(total,h),'#12191e')
    pen=ImageDraw.Draw(image)
    def line(x,y,txt,size=21,ink='#edf2f2',bold=False):
        pen.text((x,y),txt,fill=ink,font=font(size,bold))
    line(margin,23,name.capitalize()+'   /   How the head gets its colour',30,bold=True)
    pen.rounded_rectangle((total-476,25,total-452,49),radius=4,fill='#41586a')
    line(total-439,23,'No usable view of this surface yet',23)
    for i,(tag,label,study) in enumerate([('front','Front only','face'),('angle','Add both 47° views','obliqueLeft'),
                 ('side','Add both profiles','west'),('rear','Add the back','back'),('final','Finished bake',None)]):
        x=margin+(w+gutter)*i
        line(x,82,f'0{i+1}',20,'#8bdac8',True)
        line(x+42,80,label,22,bold=True)
        a=d/'scan'/(study+'.png') if study else d/'maps/skin.jpg'
        b=c/('view-'+tag+'.jpg')
        chart=d/'maps/skin.jpg' if not study else c/(tag+'.jpg')
        for path,y,ht in [(a,118,237),(b,365,w),(chart,709,278)]:
            if not study and y==118:
                path=d/'scan'/'directUV.png'
            with Image.open(path) as src:
                im=src.convert('RGB')
                bg=Image.new('RGB',(w,ht),'#1f272d')
                im.thumbnail((w,ht),Image.Resampling.LANCZOS)
                bg.paste(im,((w-im.width)//2,(ht-im.height)//2))
            image.paste(bg,(x,y))
    line(31,1008,'Top row shows one input per stage. The middle row keeps the head at 95°. The bottom row shows the same surface laid flat.',22)
    line(31,1043,'The final bake adds the identity portrait, Tripo colour, the UV study and seam repairs. Eye and mouth interiors use separate materials.',21,'#b3c2ca')
    out.mkdir(exist_ok=True,parents=True)
    image.save(out/('projection-'+name+'.jpg'),quality=96,subsampling=0)
if __name__=='__main__':
    sys.path.insert(0,str(ROOT/'pipeline'))
    from capture_set import bundled_roster,roster
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='*',default=bundled_roster(ROOT))
    parser.add_argument('--out',type=Path,default=ROOT/'proof/56-fitting')
    parser.add_argument('--from-bake',action='store_true',help='Render the saved coverage maps from the last bake')
    args=parser.parse_args()
    for name in roster(args.names):
        if args.from_bake:
            from skincam import prep,conform
            from skin_views import render
            fit=conform(name)
            render(fit,prep(fit)[0],fit.d/'scan/coverage')
        chart(name,args.out)
