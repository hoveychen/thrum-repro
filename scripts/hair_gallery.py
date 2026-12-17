"""Arrange matched viewer frames into a compact review sheet."""
from pathlib import Path
import argparse
from PIL import Image,ImageDraw,ImageFont,ImageOps
from hair_compare import ROOT,roster


def board(rows,labels,dest,size):
    space,title=10,48
    output=Image.new('RGB',(len(labels)*(size+space)+space,len(rows)*(size+space)+title),'#162126')
    pen=ImageDraw.Draw(output)
    font=ImageFont.load_default(size=max(17,int(size*.051)))
    for i,label in enumerate(labels):
        pen.text((space+(size+space)*i+4,13),label,font=font,fill='#edd2a6')
    for j,paths in enumerate(rows):
        for i,path in enumerate(paths):
            with Image.open(path) as frame:
                part=ImageOps.contain(frame.convert('RGB'),(size,size),Image.Resampling.LANCZOS)
                output.paste(part,(space+(space+size)*i+(size-part.width)//2,
                                   title+(space+size)*j+(size-part.height)//2))
    dest.parent.mkdir(parents=True,exist_ok=True)
    output.save(dest,quality=95,subsampling=0)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--before',type=Path,default=ROOT/'proof/58-hair/ear-fit/before')
    a.add_argument('--after',type=Path,default=ROOT/'proof/58-hair/ear-fit/after')
    a.add_argument('--out',type=Path,default=ROOT/'proof/58-hair/ear-fit/compare.jpg')
    a.add_argument('--size',type=int,default=410)
    a.add_argument('--index',type=int,default=0)
    a.add_argument('--label',default='Fitted growth mask')
    o=a.parse_args()
    board([[folder/f'{n}-{o.index}-all.png' for folder in (o.before,o.after)] for n in roster(o.names)],
          ['Original fit',o.label],o.out,o.size)
