# Expression blending across Ivar, Mara and Ren

[Watch eight before-and-after transitions](transitions.mp4) · [See the verification commands](../../docs/verification.md#expression-blends)

The shared driver keeps the fitted lip shapes together on ten closed-mouth transitions. For softer expressions it estimates how much neutral is present. Five releases follow the measured endpoints more closely. On the way from laugh or stretch to open jaw the corners stay wide enough to clear the upper teeth. The driver uses existing controls and shapes and has no subject-specific branches.

## What changed on screen

The columns below show the previous and current driver at the same instant. The rows are Ivar, Mara and Ren. In the movie the characters are in columns, with the original above the update. Each transition pauses at its midpoint for inspection.

![Closed smile to compression, matched midpoints](closedSmile-compress-0-Beauty.jpg)

- **Ivar** — The dark slit under the upper lip closes during compression. The oblique laugh release shows more of the tongue and lower row. The original pucker still has a different lower-lip contour from the reference.
- **Mara** — The thin light strip at the centre disappears in the smile-to-frown and compression blends. The corners draw in gradually toward M. The stretch-to-jaw sequence keeps the outside cheek clear of the teeth.
- **Ren** — The most obvious flash of upper teeth disappears midway through compression. The wet lip line stays continuous into M and the pucker opens progressively into O. The original A and U studies still have differences in opening and tooth exposure.

I would retain the existing capture sets. The change addresses a shared interpolation defect. The matched reviews still call for inspection of the original F references on Ivar and Ren, facial creases, and some camera and depth estimates. Their lists of findings were unchanged. See [Ivar](../../exports/ivar/review/review.json), [Mara](../../exports/mara/review/review.json) and [Ren](../../exports/ren/review/review.json). Hidden contact and tooth clearance were evaluated on the meshes.

## Regression results

| Published character | Flagged sampled positions before, LOD 0 / 1 / 2 | After | Largest projected slit before → after, model mm² |
| --- | --- | --- | --- |
| Ivar | 43 / 37 / 37 | 0 / 0 / 0 | 40.417 → 1.396 |
| Mara | 46 / 41 / 41 | 0 / 0 / 0 | 44.722 → 1.451 |
| Ren | 37 / 37 / 37 | 0 / 0 / 0 | 45.465 → 1.347 |

- The [same-grid comparison](pairs.json) uses the nine interior 10% steps on 171 pairs of 19 studies, on three characters at three levels. Flags dropped from 356 to zero in 13,851 positions. Speech had zero flagged frames in both versions at 60 Hz. The [projected slit](closure.json) uses the ten closed pairs on the same grid including both ends. The raster can report a small opening along a visually closed seam.
- The [triangle sweeps](sweeps.json) split each path into 37 linear intervals. The ten full-strength closed paths went from 1,482 flagged intervals to zero out of 3,330. All 171 full-strength pairs plus the ten closed pairs repeated at 50% and 80% had zero flags in 63,603 lip intervals. The 15 protected paths also passed 4,995 tongue and dental intervals. The denser closed-path samples peaked at 1.611 model mm² at full strength and 1.764 including partial effort.
- All 12 authored clips produced identical weights at 15, 30 and 60 Hz in both timing modes at full strength. All 32 JavaScript and 123 Python tests passed. The compiled viewer passed cast, switching, paired playback, viewer, process, fitting, socket and pipeline checks. All 60 switching comparisons matched fresh loads, and the 2,700 socket samples had zero flags.
- Offline verification passed on the published characters and separately on three private rebuilds. The final adjustment for uneven controls produced byte-identical inputs for the verification tracks. Each set passed glTF validation on the three portraits and nine character levels. The private Blender exports reopened and rendered. The rebuilt GLB buffers differed only in tongue morph positions and normals. Published meshes and their hair bindings were preserved.

### Limit for live input

An extra [stress test](stress.json) changed the public controls before resolution on the 15 protected paths. Each variant covers 720 swept intervals on the three highest-detail heads. The left wink, half effort and 80% effort produced zero flags. Scaling every left or right mouth control by 0.95 or 1.05, one side at a time, reduced the total from 1,087 to 315 out of 2,880. Every remaining flag also occurred with the original driver. These include unresolved contacts and possible buried intersections near the ends of transitions. Check uneven capture tracks on the intended character before using them for close-ups. The checks cover straight segments between samples and do not establish collision-free motion for arbitrary inputs.

## Matched WebGL views

The motion sheets show 0%, 25%, 50%, 75% and 100%. The remaining columns compare midpoints using the same viewer, camera, lighting and mesh. Capture manifests record the served mesh and driver hashes for the [33-frame](captures-32.json) and [17-frame](captures-16.json) sequences.

| Public studies | Motion | Front | Front clay | 47° | 85° clay |
| --- | --- | --- | --- | --- | --- |
| closedSmile → compress | [Steps](closedSmile-compress-motion.jpg) | [Beauty](closedSmile-compress-0-Beauty.jpg) | [Clay](closedSmile-compress-0-Clay.jpg) | [Beauty](closedSmile-compress-47-Beauty.jpg) | [Clay](closedSmile-compress-85-Clay.jpg) |
| pucker → M | [Steps](pucker-M-motion.jpg) | [Beauty](pucker-M-0-Beauty.jpg) | [Clay](pucker-M-0-Clay.jpg) | [Beauty](pucker-M-47-Beauty.jpg) | [Clay](pucker-M-85-Clay.jpg) |
| closedSmile → anger | [Steps](closedSmile-anger-motion.jpg) | [Beauty](closedSmile-anger-0-Beauty.jpg) | [Clay](closedSmile-anger-0-Clay.jpg) | [Beauty](closedSmile-anger-47-Beauty.jpg) | [Clay](closedSmile-anger-85-Clay.jpg) |
| stretch → pucker | [Steps](stretch-pucker-motion.jpg) | [Beauty](stretch-pucker-0-Beauty.jpg) | [Clay](stretch-pucker-0-Clay.jpg) | [Beauty](stretch-pucker-47-Beauty.jpg) | [Clay](stretch-pucker-85-Clay.jpg) |
| pucker → O | [Steps](pucker-O-motion.jpg) | [Beauty](pucker-O-0-Beauty.jpg) | [Clay](pucker-O-0-Clay.jpg) | [Beauty](pucker-O-47-Beauty.jpg) | [Clay](pucker-O-85-Clay.jpg) |
| laugh → jaw | [Steps](laugh-jaw-motion.jpg) | [Beauty](laugh-jaw-0-Beauty.jpg) | [Clay](laugh-jaw-0-Clay.jpg) | [Beauty](laugh-jaw-47-Beauty.jpg) | [Clay](laugh-jaw-85-Clay.jpg) |
| stretch → jaw | [Steps](stretch-jaw-motion.jpg) | [Beauty](stretch-jaw-0-Beauty.jpg) | [Clay](stretch-jaw-0-Clay.jpg) | [Beauty](stretch-jaw-47-Beauty.jpg) | [Clay](stretch-jaw-85-Clay.jpg) |
| stretch → A | [Steps](stretch-A-motion.jpg) | [Beauty](stretch-A-0-Beauty.jpg) | [Clay](stretch-A-0-Clay.jpg) | [Beauty](stretch-A-47-Beauty.jpg) | [Clay](stretch-A-85-Clay.jpg) |
| closedSmile → pucker | [Steps](closedSmile-pucker-motion.jpg) | [Beauty](closedSmile-pucker-0-Beauty.jpg) | [Clay](closedSmile-pucker-0-Clay.jpg) | [Beauty](closedSmile-pucker-47-Beauty.jpg) | [Clay](closedSmile-pucker-85-Clay.jpg) |
| closedSmile → M | [Steps](closedSmile-M-motion.jpg) | [Beauty](closedSmile-M-0-Beauty.jpg) | [Clay](closedSmile-M-0-Clay.jpg) | [Beauty](closedSmile-M-47-Beauty.jpg) | [Clay](closedSmile-M-85-Clay.jpg) |
| pucker → anger | [Steps](pucker-anger-motion.jpg) | [Beauty](pucker-anger-0-Beauty.jpg) | [Clay](pucker-anger-0-Clay.jpg) | [Beauty](pucker-anger-47-Beauty.jpg) | [Clay](pucker-anger-85-Clay.jpg) |
| pucker → compress | [Steps](pucker-compress-motion.jpg) | [Beauty](pucker-compress-0-Beauty.jpg) | [Clay](pucker-compress-0-Clay.jpg) | [Beauty](pucker-compress-47-Beauty.jpg) | [Clay](pucker-compress-85-Clay.jpg) |
| anger → compress | [Steps](anger-compress-motion.jpg) | [Beauty](anger-compress-0-Beauty.jpg) | [Clay](anger-compress-0-Clay.jpg) | [Beauty](anger-compress-47-Beauty.jpg) | [Clay](anger-compress-85-Clay.jpg) |
| anger → M | [Steps](anger-M-motion.jpg) | [Beauty](anger-M-0-Beauty.jpg) | [Clay](anger-M-0-Clay.jpg) | [Beauty](anger-M-47-Beauty.jpg) | [Clay](anger-M-85-Clay.jpg) |
| compress → M | [Steps](compress-M-motion.jpg) | [Beauty](compress-M-0-Beauty.jpg) | [Clay](compress-M-0-Clay.jpg) | [Beauty](compress-M-47-Beauty.jpg) | [Clay](compress-M-85-Clay.jpg) |
