# From portrait 03 to a Thrum head

[Original PNG](03.png) · [Casting prompts, entry 03](prompts.md) · [Compare the casts](compare.html)

Keep the original PNG and prompt together. The prompt describes a family of faces. The specific eye spacing, mouth corners, jaw, and freckle pattern belong to the PNG. The 1254 × 1254 source has roughly 618 pixels across the cheeks. Inspect the original at 100% before attributing fine patterns near the nose to a later stage.

## Route A · Keep this face

Use 03 as the likeness and hair guide. This route needs permission to use image inputs downstream. The first proposed image input is to Nano Banana for a single neutral front. Keep ImageGen text-only. Compare the result with 03 before asking for any other outputs. Start each retry from the original.

### Nano Banana · Proposed neutral front prompt

> Make one straight-on photographic head study of this adult woman. Preserve her short face, soft cheek volume, gently rounded jaw and small round chin, the distance and shape of her green eyes, individual brows, slightly upturned nose, Cupid’s bow, full lower lip and natural asymmetries. Preserve the color and placement of her existing light freckles. Keep the complexion clear. Leave smooth areas quiet, with subtle natural differences between cheek, forehead and nose. No added spots, stippling, grain, sharpening or skin smoothing.
>
> Remove the scalp hair and sideburns. Keep brows and lashes. Complete both ears and the entire rounded crown. Level the head, look straight ahead, release the smile gently with lips touching. Use soft even diffuse illumination from both sides, neutral daylight color, no window shadow or glossy highlights. Long lens at eye level. Square frame, centered from just above the skull to halfway down the neck, no shoulders, solid pale grey background, no text.

Use a 2048 × 2048 `front.png`. The current default prompt differs from this proposal. For a fair prompt comparison, run the default and proposed versions independently from the same concept at the same size. Keep each result separate. A single pair can screen for obvious problems. Repeat if results are close.

## Route B · Keep casting text-only

Use this for a fresh ImageGen candidate that can go straight to the neutral-front review. It may be a different person. If she wins, use her as the new identity and keep 03 as the hairstyle brief. No image input.

### ImageGen · Proposed standalone front prompt

> A quiet, unretouched casting photograph of a strikingly pretty 26-year-old woman with a cleanly shaved head. Her face is short and softly rounded, with open, slightly wide spaced almond eyes, clear leaf-green irises under naturally full dark brown brows. Little turned-up nose set high between softly rounded pink cheeks. Gently curved jaw and a small round chin. Delicate upper lip with a defined Cupid’s bow and a full soft pink lower lip. A light sprinkle of pale freckles over the nose and forehead, clear fair skin, no pimples. Natural eyelashes. No jewelry or makeup.
>
> She looks directly into the camera, calm and warm, mouth at rest with lips meeting gently. Level head, straight on. Soft daylight from a large opening directly behind the photographer, gentle contrast, subtle detail, natural color. Long portrait lens at eye level. A square photograph with the whole bare crown visible, a little space above it, both ears visible, ending halfway down her neck. Plain pale grey background. No shoulders or text.

## Turnaround and handoff

Once a front passes, use that single front as the image input for the turnaround if downstream image inputs are allowed. The current Nano Banana step fits this job. An ImageGen turnaround can also be supplied as `views.png` before capture if the same checks pass. An independent text-only sheet needs a fresh identity check. Never enlarge its front tile to replace the approved front.

### Turnaround prompt

> One wide white sheet with exactly four equal columns showing the same adult bald head at the same scale. In order from the viewer’s left, show straight front, exact profile with nose pointing toward the left edge, straight back, exact profile with nose pointing toward the right edge. Hold the head level, lips at rest, gaze forward relative to the head. Preserve her compact facial proportions, rounded cheeks and chin, brow line, ear placement, nose projection and neck width. Align crowns and chins horizontally, show the full skull through mid-neck in each column. Uniform diffuse light. Leave clear pure white vertical gaps between views. No scalp hair, shoulders, clothing, labels, borders or shadows.

Target the existing 4K, 21:9 strip. Check the three white gaps and the silhouette before sending the split views to Tripo. Both profiles are estimates from a single portrait. Reject a longer jaw or pointed chin even if the sheet looks photographic.

## Review before spending on the full build

1. Align the eye centers of the candidate and 03 for comparison. Check eye-to-chin distance, cheeks, brow shape, lip contour and chin width. Allow for the relaxed smile. Inspect nose, cheek and forehead at native resolution for repeated ridges, new spots, and smoothing.
2. Freeze the accepted front before generating masks, normals, depth, expressions and the other studies. Every aligned map must use the exact corresponding view. Use the original concept separately for the copper bob, with the wave on the viewer’s left and exposed ear on the viewer’s right.
3. On a fitted head, compare the frontal color bake and merged color with lighting disabled. Then hold color and camera fixed and switch surface detail and reflections on separately under moving light. A freckle should stay a color mark as the light turns.
4. If color already drifted, test a local transfer of selected freckle and cheek color from 03 after alignment and lighting correction. Exclude hair, shadows, highlights, eyelids, lips and suspect nose texture. If relief introduces the problem, separately test reducing the color-derived normal contribution. Both tests require local work. Keep the original bake for comparison.

The relevant code is in [extraction](../../../pipeline/extract.py), [sheet splitting](../../../pipeline/landmarks.py), [frontal baking](../../../pipeline/bake.py) and [skin blending](../../../pipeline/skin.py).
