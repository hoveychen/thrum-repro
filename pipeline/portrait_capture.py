"""Shared capture direction. A photo carries its own skin detail and complexion."""
import json


def is_photo(recipe):
    profile = recipe.get('captureProfile', 'standard')
    if profile not in ('standard', 'photographic'):
        raise ValueError(f'Unknown captureProfile {profile!r}')
    return profile == 'photographic'


def use_pigment(recipe):
    enabled = recipe.get('portraitPigment', is_photo(recipe))
    if type(enabled) is not bool:
        raise ValueError('portraitPigment must be true or false')
    return enabled


def local_atlas(recipe):
    source = recipe.get('uvSource', 'registered' if is_photo(recipe) else 'generated')
    if source not in ('registered', 'generated'):
        raise ValueError('uvSource must be registered or generated')
    return source == 'registered'


def photographic(folder):
    recipe = folder / 'recipe.json'
    return recipe.exists() and is_photo(json.loads(recipe.read_text()))


FRONT = """A single straight-on photographic head study of this exact adult person.
Preserve the proportions, distance between the eyes, brow line, eyelid shape, cheek
volume, nose length and tip, mouth width, lip contours, jaw and chin. Keep asymmetries,
age, skin tone and the existing distribution of freckles, lines and marks. Match the
subtle natural texture of the photograph, including the quieter areas of skin. No
added spots, grain, stippling, skin smoothing, makeup, sharpening or color grade.
Remove scalp hair, revealing the entire bare skull and both ears. Keep eyebrows
and lashes. Preserve existing facial hair, including its length, colour, sparse
areas and any sideburns below the top of the ears. Preserve bare skin everywhere
the portrait is clean shaven. Keep the lip edges visible. Remove accessories. Level the head,
look directly at the camera with both eyes open and relax the expression, lips resting
gently together. Preserve natural lip fullness. Use even diffuse illumination from
all sides, neutral daylight color, no directional shadows or specular highlights.
An extremely long lens at eye level, exactly frontal, centered. Fill a square with the
whole head, a small margin above the crown, ending halfway down the neck. No shoulders.
Plain light gray background. No text."""

REGISTERED = """One unretouched photographic study of the bald adult in image two.
Image one sets the exact camera, position, angle and outline. Align all features to
that guide, including the neck, ears and skull, pixel for pixel. Preserve the likeness,
skin tone, brows, facial hair, age, distinctive marks and delicate variation of image
two. Keep areas of clear skin clear. No new marks, repeated texture, grain, sharpening
or smoothing. Bare scalp. Match any stubble, beard, sideburns below the top of
the ears and moustache to image two. Keep bare cheeks bare. Eyes looking ahead relative to head, relaxed face and
closed lips. Even cross-polarized diffuse fill, no gloss, shading or cast shadows.
Pure white background. No writing or overlays. """


def camera_prompt(folder, standard):
    return REGISTERED if photographic(folder) else standard
