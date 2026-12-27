"""Generate aligned texture and reconstruction references from a single portrait."""
from banana import ROOT,generate,perception
from portrait_capture import photographic, FRONT
from restraint import action
import argparse, concurrent.futures, re

NEUTRAL = """Make a de-lit digital double capture of this exact fictional adult, a single color orthographic reference photo on plain light grey. Preserve their unique face, ears, eye shape, age and exact skin tone, every freckle, scar, facial wrinkle and asymmetry. Remove the scalp hair. Keep eyebrows, eyelashes and any facial hair including stubble, moustache and sideburns below the top of the ears. Preserve areas of bare skin. Remove eyewear, accessories and makeup. Level head at rest, both eyes looking directly forward and open, lips meeting gently, relaxed face. Show the entire head and upper neck only, from just above skull to halfway down neck. No shoulders visible. High-resolution cross-polarized diffuse albedo capture, shadowless frontal flat soft ambient fill from all sides, no directional lighting, specular highlights or cast shadows. Crisp pores, extremely detailed skin microtexture, no retouching, no color grade, no text. Centered symmetrical framing, exactly frontal, extremely long lens."""
SHEET = """Make a horizontal lineup of exactly FOUR isolated photographic orthographic head turnarounds of this same bald person as a 3D scan reference. Four equal columns from left to right: direct FRONT view, exact SIDE PROFILE nose pointing to the LEFT edge of the image, exact BACK view, exact SIDE PROFILE nose pointing to the RIGHT edge of the image. Match the shape of the face, age, features, ears, skin texture, eyebrow color and expression in all views. Identical perfectly level head angles and framing at the EXACT same height, entire skull down to midway down neck, cut off cleanly with flat base, a small margin around each. Bare scalp, no shoulders, no clothing. Preserve the same facial hair wherever visible, including the colour, length, density, gaps and sideburns below the top of the ears. Preserve all clean-shaven areas. Flat, completely even neutral diffuse albedo lighting. Perfectly solid white background. No text, borders, panels, or shadows."""
POSE = """Same single bald head capture, identical identity, same resolution, framing, position, focal length, color and flat diffuse illumination. Preserve the distribution of any facial hair as the jaw and lips move. Keep the lip corners legible. Change ONLY the expression to a very extreme, naturalistic facial action study. Show real skin folding and stretching at pore level. """
BODY = """Generate a full length outfit reference of this exact character for production. A single frontal standing adult character in a relaxed symmetric A-pose with straight arms separated from body at 40 degrees, palms facing thighs, legs slightly apart. Very long lens, orthographic, front on, equal height feet, upright. Include entire head, hands, boots, no crop, plain white background, no text or shadows. Reproduce the exact same face, hair, weathered jacket, open standing collar, inner sweater, color palette and material details in the portrait. Complete the outfit with dark work trousers, belt, practical boots. Flat diffuse lighting. Cinematic realistic technical clothing, nuanced wear and fabric folds, no logos, no equipment."""
NORMAL = """Output a camera-space 3D surface normal map aligned pixel for pixel to the image. Axes X right, Y up, Z towards camera. Encode RGB as 127.5 times (1-nx,1+ny,1+nz), so flat front is (128,128,255), left-facing surfaces red (255,128,128), right-facing teal (0,128,128), upward surfaces green (128,255,128), downward purple (128,0,128). Preserve anatomical detail and creases. Remove lighting, color and texture. Infer the underlying skin through any hair, stubble, or glasses."""
DEPTH = """Predict monocular metric depth as a smooth rainbow RGB map following these distance stops in metres: 0 black, .38 dark red, .8 red, 1.28 orange, 1.83 yellow, 2.47 yellow green, 3.23 green, 4.14 aquamarine, 5.28 cyan, 6.73 sky blue, 8.71 blue, 11.6 violet, 16.5 magenta, 27.4 pink, 50 pale pink, infinity white. Distances only. Remove texture shading and shadows. Pixel-perfect alignment."""
MASK = """Segment this image precisely with solid flat colors. Skin including ears and neck is pure red. Lips pure green. Visible eyeballs including irises and sclera pure blue. Eyebrows bright yellow. Hair on scalp magenta. Include facial hair with red skin, including stubble and any sideburns below the top of the ears. Everything else solid black. Exact 1:1 alignment, no other colors, borders, writing or shading."""

PORTRAIT_MASK = """Segment the exact portrait at 1:1 alignment. Bare skin including ears and neck pure red, lips pure green, eyeballs including irises and sclera pure blue, eyebrows bright yellow and scalp hair magenta. Exclude all facial hair from both bare skin and scalp hair. Beard, moustache, sideburns below the tops of the ears and everything else solid black. No other colours, shading or writing."""

def extract(name,stage):
    if not re.fullmatch('[a-z][a-z0-9_-]*',name): raise ValueError(name)
    d=ROOT/'sources'/name
    c=d/'concept.png'
    f=d/'front.png'
    jobs={
        'front':(NEUTRAL,c,'1:1','2K'),
        'views':(SHEET,f,'21:9','4K'),
        'body':(BODY,c,'2:3','2K'),
        'compress':(POSE+'Scrunch up the nose, forcefully furrow the brow, squeeze the eyes tight and press the lips hard together, lifting cheeks.',f,'1:1','2K'),
        'closed':("Match every pixel of this same de-lit texture reference photo, exact crop and camera. Only close both eyes gently and completely as if asleep. Relax the forehead, cheeks and all other features. Show the real eyelid skin with fine detail and the dark lash line where upper and lower eyelids meet, no makeup. Preserve the face exactly with the identical flat neutral lighting.",f,'1:1','2K'),
        'compress-normal':(NORMAL,d/'compress.png','1:1','2K'),
        'stretch-normal':(NORMAL,d/'stretch.png','1:1','2K'),
        'stretch':(POSE+'Raise eyebrows very high with wide eyes and a huge open mouthed joyous grin showing teeth.',f,'1:1','2K'),
        'normal':(NORMAL,f,'1:1','2K'),
        'depth':(DEPTH,f,'1:1','2K'),
        'mask':(MASK,f,'1:1','2K'),
        'hairmask':(PORTRAIT_MASK,c,'1:1','2K'),
    }
    prompt,ref,ratio,size=jobs[stage]
    if stage in ('compress','stretch'): prompt=action(d,stage,prompt)
    if stage=='front' and photographic(d): prompt=FRONT
    if stage.endswith('normal') or stage in ('depth','mask','hairmask'): return perception(d/(stage+'.png'),prompt,ref)
    return generate(d/(stage+'.png'),prompt,[ref],ratio,size)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--stages',nargs='+',default='front views body compress stretch closed normal depth mask hairmask compress-normal stretch-normal'.split())
    args=a.parse_args()
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for stages in (['front'],[k for k in args.stages if k!='front' and not k.endswith('-normal')],['compress-normal','stretch-normal']):
            jobs=[pool.submit(extract,n,k) for k in stages if k in args.stages for n in args.names]
            for j in jobs: j.result()
