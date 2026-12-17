# Reproduction and acceptance checks

Run the commands from the project root using the [development environment](../README.md). Local replay uses the saved captures. The following steps need no paid requests. A new concept needs its own [capture set](build.md).

## Reuse and visual checks

The [four-character comparison](../proof/60-photographic/README.md) includes one compact and three fully captured rigs. Rebuild them with the saved observations using the two commands below. Each character has its own check directory under `exports/ID/checks`.

```sh
python thrum.py create orla --offline --basic --hair recipe --hair-study --max-images 0 --max-studio-jobs 0 --jobs 2 --render
python thrum.py create mara ren ivar --offline --hair recipe --max-images 0 --max-studio-jobs 0 --jobs 2 --render
```

In each level's occlusion report, `corners` evaluates 322 poses at 12 angles. It checks for a second opening before trimming the projected silhouette. On the specified open poses, examine the backing on both sides of the last 2.4 mm and the return of the near lip in profile. The contact report checks the moving inner cheek against other surfaces throughout sampled motion intervals. The surface report covers an additional 93 speech paths. Use `scripts/compare_corners.py` with the earlier and rebuilt occlusion reports for the same subject and level. The registered side measures against lateral masks where available. The opposite side reflects that target. Compact fits use an estimate on both sides.

Review the same cameras with `scripts/mouth_sequence.py --camera-from EARLIER_DIRECTORY`. Compare neutral, rising jaw, full smile, laugh, vowels and transitions. Inspect both profiles for a hole, a visible edge of the inner cheek or a hard crease. Check that the corner moves with the lips. A passing contact test cannot establish a convincing smile.

Use a fresh ID without the original settings to separate recipe dependencies from input quality. The clean-room test copies only the permitted original observations into an isolated folder and runs the normal offline creation and publication steps. Each run validates the guide, captures and style. Include fitted scalp studies only when they were made on that exact head. Replaying a renamed capture cannot establish quality on unseen hairstyles.

```sh
python tests/clean_room.py ren --hair reference --hair-roots --jobs 2
python tests/clean_room.py ren --hair reference --hair-study-rgb --hair-roots --jobs 2
python tests/clean_room.py mara ivar --hair reference --jobs 2
python tests/verify_hair.py mara ren ivar
python thrum.py hair-review mara ren ivar
```

The last command needs the local viewer and creates a separate art review under `.cache/hair-review`. The fitted silhouette, direction and loose-hair scores diagnose mismatches. They cannot approve a likeness. The replay check also verifies both binary hair buffers and the effect of a guide edit and a saved trim.

## Local build

For characters with [hair](hair.md), add `--hair recipe` to the rebuild. Run `python thrum.py hair ivar mara ren --verify` to recheck the published grooms. Standard `verify` and the private verification step of `create` also check the primary groom for head and ear crossings across all three levels. Look under `checks/hair/<id>/` for neutral, expression and, when included, Blender samples. An intersection, a root on the ear, or a failed attachment check stops publication. The extended [hair checks](hair.md#outputs-and-checks) cover editing, saved cuts, style changes, wind and full playback in Blender and Chrome. The [example review](../proof/58-hair/README.md) includes paired ear cameras and the measurements for the bundled characters.

```sh
npm test
python thrum.py rebuild ivar mara ren --hair recipe --render
python thrum.py verify ivar mara ren --jobs 3
python scripts/projection_study.py ivar mara ren --from-bake --out proof/50-acceptance
python scripts/measure_views.py ivar mara ren --plate proof/50-acceptance/oblique-color.jpg
npm run build
```

`rebuild` fits a common cage independently to each capture, bakes the maps, builds three levels, exports a portable portrait and reimports the portraits in Blender. The Blender report compares sampled animation weights with the GLB and records the maximum difference. `verify` runs the Node and Python tests, Khronos glTF validation and the following checks on the actual exports. Lower `--jobs` to avoid overlapping memory use on smaller machines.

| Report in `exports/checks` | Check per subject and level unless stated |
| --- | --- |
| `gltf.json` | All 12 GLBs, including the three portable portraits |
| `asset-audit.json` | SHA-256, triangle counts, texture dimensions, joint counts, standard animation channels, shape motion, wrinkle signal, lip chart support and dental origin |
| `surface*.json` | 1,448 sampled skin poses plus 666 intervals between 18 starting studies and the rounded U |
| `margins*.json` | 991 checks of lip margins and closure, plus 7,067 swept intervals across expression blends |
| `contacts*.json` | 991 poses checked with Blender triangle BVHs on the arches, tongue, face and gingiva. Also 555 swept intervals on expression blends, 108 for tongue extension with the jaw relaxed and open, and 80 around the F sounds |
| `occlusion*.json` | 827 frontal projections for oral visibility plus 154 oblique cheek samples across the two 47° views |
| `eye-coverage*.json` | 1,024 samples of visible eye surface, 1,776 intervals across moving lid margins and 48 far-eye outline measurements |
| `jaw*.json` | 139 jaw and neck states, including chin profile, throat, edge strain and neck seam checks |
| `eye-alpha.json` | 300 WebGL samples testing the socket for transparency |
| `views.json` | Fine contrast and median colour distance for six registered patches per subject. See [the texture study](faces.md) |
| `skin-seam.json` | Visible boundary of the head and neck materials at four angles. Compares unlit colour with three light directions for each view |
| `folds-front.json`, `folds-oblique.json` | Matched outer-corner and lower-lid contrast for the full smile and laugh |
| `skin-front.json` | Matched frontal skin samples for neutral, smile, jaw and laugh including four moving regions from the nose to the upper lip |
| `portrait-scale.json` | 16 front-view regions on independently rendered 416, 832 and 1664 pixel-wide portraits. Includes neutral and full smile in albedo and final light |
| `ear-shadows.json` | Both ears under three light directions, each paired with a render at zero key-shadow strength |
| `switching.json` | Neutral, albedo, smile and speech after repeated switches, both detail-level returns and a deliberately stale mouth map |
| `capture-rehearsal.json` | Simulated provider responses in a clean workspace. Checks interruption, resumption and reconstruction of local measurements |
| `benchmark.json` | Actual frame times and rendering device on the compiled viewer |

The sweep tests subdivide time between resolved blendshape samples. They check the linear path of the actual triangles. An interval too close to resolve is flagged. The sampled curves do not cover every possible simultaneous control or an external player's interpolation. Check new mocap against the shots where it will be used. Distances are in model millimetres and depend on the assumed eye spacing and synthetic camera alignment.

### Expression blends

On fitted heads, `verify` mixes all 171 pairs of the 19 public studies and resolves each sample through the live driver. Each pair gets 37 intervals. Ten closed-mouth pairs repeat at 50% and 80% effort. Look under `blends` for flagged intervals and the largest projected opening on each closed path. A large slit can hide a collision by pulling the lips apart, so inspect the opening alongside the intersection count. The contact check also sweeps the tongue against the face and both dental arches and the face against the teeth and gums on the ten full-strength closed paths and five releases.

To inspect a change visually, run `npm run dev -- --port 5189 --strictPort` and use the local development viewer. The capture script accepts any fitted IDs and takes the paths as pairs of study names. Omit `--names` to use the available cast. For a paired comparison, add `--before` with the path to a trusted earlier copy of `web/poses.js`.

```sh
python scripts/blend_plates.py --url http://127.0.0.1:5189/ --steps 32 --out .cache/blend-plates
```

Inspect the motion sheets and matched front, three-quarter and profile views. The [three-character comparison](../proof/59-expression-blends/README.md) includes an additional stress test with unequal left and right controls.

## Browser tests

Run `npm run preview -- --port 5190 --strictPort` in one terminal. The test scripts use an installed Google Chrome and disposable browser contexts. Run the benchmark alone, without film capture, encoding or rebuilds in progress.

```sh
python scripts/check_cast.py --url http://127.0.0.1:5190/ --require-fit --out .cache/cast
python scripts/check_switching.py --url http://127.0.0.1:5190/
python scripts/check_scalp.py --url http://127.0.0.1:5190/ --names ivar mara ren --keys left88 right88 --mode Beauty Tangent Albedo --probe-shadows --width 520 --out .cache/pinna
python scripts/check_pinna.py .cache/pinna --subjects ivar mara ren --shadow-out exports/checks/ear-shadows.json
python scripts/check_pair.py --url http://127.0.0.1:5190/ --out .cache/pair
python scripts/check_viewer.py --url http://127.0.0.1:5190/ --out .cache/ui
python scripts/check_process.py --url http://127.0.0.1:5190/ --out .cache/process-ui
python scripts/check_fitting.py --url http://127.0.0.1:5190/ --out .cache/fit-ui
python scripts/check_socket.py --url http://127.0.0.1:5190/ --levels 0 1 2 --out exports/checks/eye-alpha.json
python thrum.py review ivar mara ren --url http://127.0.0.1:5190/ --checks exports/checks
python scripts/check_skin_seam.py --url http://127.0.0.1:5190/ --save .cache/seam
python scripts/portrait_scale.py --url http://127.0.0.1:5190/
python scripts/benchmark.py --url http://127.0.0.1:5190/ --rotate --out exports/checks/benchmark.json
```

The F check uses the nearest lower-lip surface to the edge of the upper incisors at up to 15 positions across the central 14 model mm. Run `python scripts/check_labiodental.py ren mara ivar --lod 0` for the individual readings. It measures the F study and both F keys taken directly from the speech timeline. Around each key, 20 intervals on each side check the piecewise-linear motion of the skin against both dental rows and the gingiva. The report asks for visual review if the median separation exceeds 1 mm, median lower-tooth visibility exceeds 0.5 mm, or median upper-tooth visibility falls below 0.6 mm. These are inspection thresholds for this presentation. An unusual bite can merit a different artistic choice. The original source measurements stay available in the fitting inspector.

The cheek check measures the projected strip of skin between visible enamel and the background at the registered three-quarter angles. It checks gentle smile, full smile, laugh, stretch, jaw opening and three transition paths. A missing tooth observation is recorded as `null`. It never counts as a positive clearance. A non-positive band across several scan lines is a failure. Teeth can legitimately contribute to the silhouette nearer to profile. Run `python scripts/check_cheeks.py ren mara ivar --all --lod 0` for the individual readings in `.cache/cheek-check.json`.

The ear test projects the ear and surrounding skin from the exported mesh. It excludes the silhouette and immediate contact area, then subtracts otherwise identical lit and shadow-free frames. A band-pass between 0.30 and 1.04 model mm finds extra edges. The test also checks that the shadow has enough strength to measure. A flag is a request to inspect that view. New faces can have different skin contrast or ear projection. The matched review captures those pairs along with the colour and tangent checks.

The switching test uses a fixed camera and frozen poses. It compares all RGB channels with a fresh load and records peak and mean differences. In a separate browser context it substitutes a same-size lip colour file for the lip normal map once, checks that the viewer requested a second copy, and compares the frame again. All substitutions are local to the test page.

The cast check selects each actor, exercises expression playback, switches between portrait, eye and mouth shots, opens the study panels and loads all three detail levels. Layout probes cover widths from 320 to 1,512 pixels. The pair check drives two identities with the same controls. Use the Face preset, hero detail and a rotating key to reproduce the frame-time benchmark. The film and benchmark drivers hash the GLB bytes actually received by the browser. The review page generator requires these hashes and all six motion reports to match the shipped levels. Each benchmark run has a two-second warm-up followed by 19.2 seconds at 1920 × 1080 with a device pixel ratio of 1. The benchmark counts intervals with actual indexed WebGL draws and checks the active motion names and light angles. The frame-time percentiles describe animation callbacks. The final GPU drain is reported separately. This is a one-character browser measurement. Crowds, other hardware and game engines need their own budgets.

The portrait check uses the same registered reference at three scales. Each smaller reference is area resampled. The viewer renders each size directly. The fine band is the difference between luminance and a 0.29 model mm Gaussian blur. The medium band spans 0.29 to 1.05 model mm. Each ratio compares the standard deviations of the two bands in one patch. Inspect individual regions before interpreting a median. A value near 1 does not indicate matching features or colour.

The `perioral` block reports each sample count and mean pixelwise CIE76 distance after a 1.52 model mm Gaussian blur. It follows the posed nostril rims and upper lip. A null value means the region was empty. These distances combine differences in geometry, pigment, camera registration and light. Compare the same camera and light across bakes.

The seam check uses two temporary material masks to locate the shared visible edge, extrapolates luminance from each side and measures the residual jump in 8-bit levels. `patch90` is the 90th percentile after averaging along the edge in a 41-pixel window. Check large jumps against the unlit pass to separate pigment and reflected light. Abrupt changes in stubble can produce genuine local contrast.

### Side lighting

The Performance comparison starts the soft Study rig at the registered camera yaw for oblique and profile photos. A free orbit then leaves the lamps in place. Front comparisons keep the source key direction. The two-character comparison keeps a common Studio rig. In the main viewer select **Study** and rotate the key manually to examine the light response.

The calibration fits a single set of lamp parameters across the neutral side references. It changes no material maps. Run the following to obtain a proposal and check it against the full smiles, which were excluded from the fit.

```sh
python scripts/fit_lighting.py --url http://127.0.0.1:5190/ --names ivar mara ren --cameras oblique profile --steps 10 --out .cache/lighting
python scripts/matched.py --url http://127.0.0.1:5190/ --names ivar mara ren --reference profile --key 90 --lighting Study --poses neutral full --views face --width 830 --height 1038 --out .cache/profile
python scripts/skin_stats.py .cache/profile --camera profile --subjects ivar mara ren
```

For the 47° study use `--reference oblique --key 47` and `--camera oblique`. The two camera families use synthetic views with their own lighting. Treat colour differences as evidence for inspecting material and exposure together.

### Presenter controls

Open **Making of** from the viewer, press **P** or hold the Thrum symbol. The guided route shows the local scripts, provider responsibilities, skill instructions and plan. Use `?c=ren&process=pipeline&stage=hair` for the groom, `?c=ivar&process=pipeline&stage=hair-roots` for the scalp or **Studies** to explore the evidence directly. Run `python scripts/check_pipeline.py` against the local viewer to check the published stages, controls and responsive layout. Start with `?c=ren&process=concept`, `?c=ren&process=projection`, `?c=ren&process=lighting` or `?c=ren&process=wrinkles`. The projection overlay indicates which regions received usable camera samples. In **Lighting**, select Ear, Face or Shade and drag Light to turn the panel. Switch On and Off or press **W** to isolate the response from skin thickness, curvature and occlusion at a fixed angle. The ear plate shows relative transmission in amber. The face plate distinguishes convex ridges in orange and concave areas in blue. The Shade plate shows parts of the nose and mouth that receive less fill light in orange. All three images come from the exported high-detail mesh. Switch from one actor to another to inspect the same plate and settings when available. The location bar keeps the plate, display, input side and light or pose slider. For example, `?c=ren&process=lighting&plate=occlusion&pcValue=-56` opens Ren’s nose and mouth with the light turned to −56°. The live preview follows the selected detail level. The wrinkle diagram displays four channels of signed relief in false colour. These pages use the actual build's inputs and outputs, reduced for display by `pipeline/presenter.py`.

### Creation workflow checks

```sh
python -m unittest discover -s tests -p 'test_*.py'
python thrum.py create ren --fitted --plan
python tests/rehearse_capture.py ren
```

The creation tests cover cost previews, source ID conflicts, offline refusal, partial writes, interrupted jobs, handoff state, concurrent writers and publication rollback. The optional capture rehearsal uses the saved face-only recordings and a detector previously cached by the landmark stage. It starts with the concept under a fresh ID. The image provider and Studio file boundaries return recorded outputs. It deliberately interrupts a transfer, reruns the real crop, camera, UV, detector and measurement code, and checks for duplicate requests and premature publication. The report lists any changed prompts and input hashes. These differences identify which provider requests would have changed. This is a wiring and cache test. It cannot establish the quality or determinism of new cloud generations.

### Clean-room and replay checks

```sh
python tests/clean_room.py ren mara ivar --verify --jobs 3 --url http://127.0.0.1:5190/ --out exports/checks/clean-room.json
```

This creates new IDs and starts from the stock portrait recipe. It omits the original wardrobe settings, overrides, maps, solver outputs, caches and viewer data. It reuses the saved views. Ren's first run was the independent concept test. Replaying a known image set tests repeatability.

## Capture stills and films

`plate.py`, `matched.py`, `arch_plate.py`, `fit_lighting.py` and `acceptance.py` use the selected replay roster or the local viewer catalog when the subject list is omitted. Pass `--names` to select specific faces. `acceptance.py` also writes a separate `ID-identity.jpg` for each fitted character. These local review defaults do not change the distribution roster.

```sh
python scripts/plate.py --out .cache/captures
python scripts/matched.py --url http://127.0.0.1:5190/ --out .cache/matched --names ivar mara ren --reference front --views face --width 830 --height 1038 --poses neutral full jaw laugh --mode Beauty Clay Albedo --match-background
python scripts/skin_stats.py .cache/matched --subjects ivar mara ren --poses neutral full jaw laugh --perioral --out exports/checks/skin-front.json
python scripts/eye_stats.py .cache/matched --subjects ivar mara ren --out exports/checks/folds-front.json
python scripts/matched.py --url http://127.0.0.1:5190/ --out .cache/matched-oblique --names ivar mara ren --reference oblique --views face --width 830 --height 1038 --poses full laugh --mode Beauty --key 47 --lighting Study --match-background
python scripts/eye_stats.py .cache/matched-oblique --camera oblique --subjects ivar mara ren --out exports/checks/folds-oblique.json
python scripts/check_textures.py --url http://127.0.0.1:5190/ --names ivar mara ren --maps Original DirectUV Projection FirstTripo Tripo Bare --degrees 0 -45 90 138 180 --out .cache/angles
python scripts/inspect_facial.py --url http://127.0.0.1:5190/ --names ivar mara ren --out .cache/inspection
python scripts/acceptance.py --shots .cache/angles --matched .cache/matched --inspection .cache/inspection
python scripts/reel.py --url http://127.0.0.1:5190/ --names ivar mara ren --width 780 --height 992 --zoom .571 --lighting Capture --same-input --out proof/51-films
python scripts/reel.py --url http://127.0.0.1:5190/ --names ivar mara ren --width 780 --height 992 --zoom .571 --debug Clay --move 0 --same-input --out proof/51-films/clay
python scripts/reel.py --url http://127.0.0.1:5190/ --names ivar mara ren --width 780 --height 992 --turntable --mode Idle --move 0 --seconds 12 --out proof/51-films
python scripts/study_film.py --url http://127.0.0.1:5190/ --names ivar mara ren --out proof/51-films/study.mp4
```

**Reading the eye reports.** For each exported level, `eye-coverage*.json` records the projected far-eye outline with the meniscus and globe at 43°, 47° and 51° in eight held poses on each side. The local notch is the largest inward deviation from a chord sampled 1.48 model mm above and below each point, after a 0.24 mm smoothing pass. This is a geometric diagnostic. Some natural eyes have a deep outer corner. Only missing or non-finite readings fail this portion of the publication check.

Blink contact is checked directly on the exported outer wet rim. The upper and lower polylines have different vertex counts. They are compared at the union of their normalized arc-length positions. A peak separation above 0.005 model mm or an estimated strip above 0.20 mm² is a failure, even if the cheek hides it. A nearly horizontal subpixel seam can fall on a whole row of centres in the ordinary 8 px/mm coverage test. For a closed result above 0.10 mm², the report records the original sample plus independent rasters at 31 and 32 px/mm. Both fine samples must satisfy the 0.20 mm² limit. Swept facet collisions and disconnected exposures are checked separately.

The fold reports measure contrast along coherent lines. They use the RMS of differences between smoothed log luminance images, multiplied by 100. In the mid band, the blurs have standard deviations of 0.13 and 1.08 model mm. Match camera, resolution and lighting before comparing versions. A similar score can hide a misplaced crease, so inspect the image beside the reference. The three-quarter comparison uses the visible near eye.

The silent films are frame-stepped WebGL captures at 30 samples per second. Compare the weight digests in both `controls.json` files to verify identical input. The skin comparison uses FFmpeg with `drawtext`. The first rotation compares the two Tripo passes against the combined material. The second compares the single UV image and six projections with the combined material.

## Distribution

Use archives you just built yourself. The replay check executes code from the distribution. It reuses the installed dependencies and reconstructs the GLBs offline without account credentials. The replay also compares the portable and browser skin maps byte for byte and checks the rig settings, material descriptors, contacts and identity measurements as canonical JSON. The viewer check serves an extracted copy on a temporary loopback port and rejects requests to other hosts. The gallery check opens local files directly, including each film, image, report and phone layout.

```sh
python scripts/package.py
python tests/verify_replay.py --jobs 3
python tests/verify_viewer.py
python scripts/proof_manifest.py
python proof/package_review.py
python tests/verify_gallery.py --archive exports/thrum-review.zip
(cd exports && shasum -a 256 thrum-*.zip > SHA256SUMS && shasum -a 256 -c SHA256SUMS)
```

See `exports/checks/replay.json` for archive and GLB digests and `exports/checks/viewer-archive.json` for the static viewer checks. The review ZIP opens at `index.html` after extraction. Each distribution contains its own `SHA256SUMS`. The project checksum list covers the final ZIP files.
