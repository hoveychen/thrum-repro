"""Re-texture CC0 patterns in their exact UV layout using the concept as reference."""
from banana import *
from base import T,config
import sys
prompt="""Image 1 is an exact flat UV texture atlas for a jacket over a shirt and trousers. Repaint only the inside of its pieces as the beautifully detailed distressed utilitarian outerwear from Image 2. Keep the EXACT original layout and silhouettes, black background, same size and orientation, same positions pixel-perfect. This is a 2D game texture, do not draw actual clothes, a character, hangers or a photo. Every greenish-grey piece in image 1 is a part of the jacket outer shell. Change it to the weathered jacket fabric from image 2 with realistic edge wear, reinforced double stitching, durable seams, pockets, nuanced salt stains, weathering, pilling, abrasion, minute fibres, fine seam puckering. The two large blue denim panels lower left become charcoal washed workwear canvas trousers. All bright striped fabric pieces are the inner shirt, replace with unstriped dark ribbed fine knit. Completely flat neutral albedo, no lighting or shadows other than seams. Do not write, add logos or resize, rotate, rearrange or move the panels."""
if __name__=='__main__':
    for name in sys.argv[1:]:
        d=ROOT/'sources'/name
        generate(d/'weave.png',prompt,[T/'clothes/male_casualsuit05/male_casualsuit05_diffuse.png',d/'concept.png'],size='4K')
