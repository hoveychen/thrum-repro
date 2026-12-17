from plate import plate,ROOT
from types import SimpleNamespace
import json,numpy as np,cv2,sys
sys.path.insert(0,str(ROOT/'pipeline'))
from enamel import measure
for c in ['ivar','mara']:
 d=ROOT/'sources'/c
 f=SimpleNamespace(d=d,cfg=json.loads((d/'recipe.json').read_text()))
 teeth=measure(f)
 im=cv2.imread(str(d/'mouth-study.png'))
 for (s,k),t in teeth.items():
  x,y,a,b=t['box'];q=np.rint(t['profile']*[a-x,y-b]+[(a+x)/2,(b+y)/2]).astype('i')
  cv2.polylines(im,[q],True,[(145,247,167),(255,219,83),(70,153,254)][k],4,cv2.LINE_AA)
 cv2.imwrite(str(ROOT/'.cache'/(c+'-mark.jpg')),im[295:892,607:2087],[1,98])
plate('proof/11-bite/crowns.jpg',[['.cache/ivar-mark.jpg','.cache/mara-mark.jpg']],['IVAR   /   CAPTURED CONTOURS','MARA   /   CAPTURED CONTOURS'],width=663,aspect=1480/597)
