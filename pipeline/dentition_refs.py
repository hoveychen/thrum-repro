"""Optional close-up identity study. The input is a crop of the stretch capture."""
import argparse, json, concurrent.futures
import numpy as np
from PIL import Image
from banana import ROOT,generate,perception

BRIEF="""A single photoreal straight-on macro capture of the same original adult's mouth and natural teeth for building a digital double. Preserve the supplied person's lips, the expression, natural skin and pigmentation, and characteristic colour. Frame only the lips, teeth and a little surrounding skin. The relaxed wide toothy grin shows the incisors, premolars and some gum and tongue, upper and lower teeth separated by a little space, jaw open. Very high fidelity neutral cross-polarized dental photography, diffuse illumination, minimal reflections. Realistic hydrated, translucent, naturally irregular individual teeth, detailed papillae, enamel ridges. Camera squarely in front, centered, level. Do not straighten, idealize or whiten the smile. No tools or text. """
def study(name):
    d=ROOT/'sources'/name
    crop=d/'mouth-study-input.png'
    p=np.asarray(json.loads((d/'stretch.points.json').read_text())['points'])[:,:2]
    mid=(p[13]+p[14])/2
    w=np.linalg.norm(p[468]-p[473])*.74
    frame=Image.open(d/'stretch.png').crop((*list(mid-[w,w*.5625]),*list(mid+[w,w*.5625])))
    if not crop.exists():frame.save(crop)
    options=json.loads((d/'recipe.json').read_text()).get('dentition',{})
    ref=generate(d/'mouth-study.png',BRIEF+options.get('notes',''),[crop],ratio='16:9',size='2K')
    return perception(d/'mouth-mask.png',"""Make an exact pixel-aligned semantic segmentation mask of this mouth. Label the two broad center teeth at the top (both upper central incisors) solid pure RED. Both upper lateral incisors solid GREEN. Upper pointed canines solid BLUE. All remaining upper teeth to the left and right of those solid YELLOW. The visible lower row of teeth solid CYAN. Tongue solid MAGENTA. Gum tissue at the roots of upper teeth solid WHITE. Black for everything else including lips, skin, throat, gaps. Only these eight pure RGB colors. No outlines, shading, or writing.""",ref)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(study,a.parse_args().names))
