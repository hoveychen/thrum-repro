from plate import plate,ROOT,Image
from pathlib import Path
import sys
a=Path(sys.argv[1]);out=Path(sys.argv[2])
out.mkdir(exist_ok=True,parents=True)
cast=['ivar','mara']
for c in cast:
 for ix,d in enumerate([Path('.cache/eyes1'),a]):
  for key in ['open','smile','v1','v3','v5']:
   im=Image.open(d/(c+'-'+key+'.png'))
   x,y=im.width/2,im.height*(.54 if c=="ivar" else .575)
   r=(323 if c=='ivar' else 348)*(im.height/870)
   im.crop((x-r,y-r*.56,x+r,y+r*.56)).save(out/(c+str(ix)+'-'+key+'.png'))
plate(out/'teeth.jpg',[[out/(c+'0-open.png'),'sources/'+c+'/mouth-study.png',out/(c+'1-open.png')] for c in cast],['EARLIER 3D','2D MOUTH STUDY','CURRENT 3D'],width=535,aspect=1.79)
plate(out/'motion.jpg',[[out/(c+'1-'+k+'.png') for k in ['smile','v1','v5','open']] for c in cast],['SMILE','A','U','STRETCH'],width=410,aspect=1.6)
