# Hair authoring and delivery

The editable asset is a set of scalp-bound 3D guides. A single local solve generates individually rooted child curves for the Blender scene and the close-up viewer. Level 0 draws these strands with a root shadow. The three web levels also contain animated cards for lighter playback. The scan is a fitting reference and never appears as the finished hair.

See the [three-character comparison and regression results](../proof/61-hair-grooms/README.md) for before-and-after views, expression checks and the outfit test.

## Try it locally

Start the [viewer](../README.md#inspect-the-characters), then open [Ren's low knot](http://127.0.0.1:5189/?c=ren&shot=Portrait&hair=1), [Ivar's short sweep](http://127.0.0.1:5189/?c=ivar&shot=Portrait&hair=1) or [Mara's curls](http://127.0.0.1:5189/?c=mara&shot=Portrait&hair=1&wind=1).

- Published grooms open automatically. Switch **Inspect → Hair** off to inspect bare skin. The link keeps that choice as `hair=0`. Select a style in the dropdown and choose the entry marked **Original** to restore the primary groom. **Reset** returns to the original style with hair on. Automation using `test=1` still requires `hair=1` for a groomed render.
- Use **Strands** at level 0 to switch between individual hairs and cards. **Traces** highlights the loose hairs reconstructed from image evidence. Its count covers that subset. The two lighter levels use cards and a root shadow. **Full detail · LOD 0** restores the strands without changing cameras.
- **Wind** changes signed airflow. **Inertia** adds a damped response to head turns. **Length** hides the tips to preview a shorter cut. Try the rear and profile cameras with playback running, then pause or orbit to inspect a fixed pose.
- **Left ear** and **Right ear** centre the actual ear landmarks. [Roots](http://127.0.0.1:5189/?c=mara&shot=LeftEar&hair=1&roots=1&wind=0) hides the moving locks. Each cyan dot marks an actual child attachment. Compare the sparser **Guide roots** and **Card pins** using the selector at level 0. Only card pins are available at the lighter levels. The root shading shows the fitted growth area. Marker positions have a small display offset to avoid flicker.
- [Crown](http://127.0.0.1:5189/?c=mara&shot=Crown&hair=1&wind=0) looks down at the back of the part. Toggle **Roots** and **Strands** to check how the roots fan into locks. Orbit to check the part from the front. Under strong lighting look for shiny areas on the scalp between groups of curls.
- **Making of → Pipeline** follows a [character build](http://127.0.0.1:5189/?c=ren&process=pipeline&stage=init). Each stage separates scripts, service requests and agent review. Open **Details** for the files, skill and plan command. The displayed budget is for a fresh equivalent build. It does not report money spent. **Studies** opens the underlying image collection.
- Compare the [Tripo reconstruction](http://127.0.0.1:5189/?c=mara&process=pipeline&stage=hair-volume), [scalp mask](http://127.0.0.1:5189/?c=ivar&process=pipeline&stage=hair-roots) and [measured ends](http://127.0.0.1:5189/?c=ren&process=pipeline&stage=hair). Switch between **Groom**, **Traces**, **Roots**, **Guides**, **Pins** and **Cards** where available. Closing the walkthrough restores your style and playback settings.
- Use [Temple](http://127.0.0.1:5189/?c=ren&shot=Temple&hair=1&wind=0) and [Nape](http://127.0.0.1:5189/?c=ren&shot=Nape&hair=1&wind=0) to inspect loose hair. [Tie](http://127.0.0.1:5189/?c=ren&shot=Gather&hair=1&wind=0) appears if multiple views confirm a narrow gathering point.
- The player hides the separate accessory in face comparisons. Legacy wardrobe hair remains available on characters without a new groom. The facial rig and original portrait GLB stay independently usable.

Build from a completed head without calling either service. Run these commands from the project root using the [development environment](../README.md#rebuild-from-local-captures).

```sh
python thrum.py hair mara --plan
python thrum.py hair mara --render
python thrum.py hair mara --verify
```

`--render` adds a Cycles portrait. Omit it for an editable scene alone. Use `--no-blend` for guides and web assets. A matching existing Blender project can be retained during a card refresh. Each build replaces the generated hair directories. Save artist copies elsewhere. The build rejects extra or modified files in the local generated folder.

## Refit the same cut to another outfit

The procedural solve and Blender edits produce a head-local `master.npz` before wardrobe contact. The builder groups nearby guides with similar paths into locks, preserving their roots, short fine hairs, measured loose ends and released sections. The `clump` control changes how strongly the remaining hairs follow the curl. Inspect the group counts in `locks` in the build report.

After changing a matching body's neck or collar meshes, refit from the stored master and effective recipe. The primary refit also works with a style override or custom recipe used for the last build. Regenerate the alternate styles if they are in use.

```sh
python thrum.py hair june --refit --render
python thrum.py hair june --variants
python thrum.py hair june --verify
python scripts/hair_outfit.py june --variants
```

The refit refuses a changed portrait, source profile, observations or master. Rebuild from source for a new head. The existing face topology, scale and attachment points must still match. The viewer needs the updated head hashes for each level.

The fitted copy in `guides.npz` slides or lifts obstructed ends over the upper envelope of the neck and collar. A bounded cut-back handles an infeasible bend. The `drape` report counts these outcomes and measures the aggregate length saved against trimming at first contact. Additional span corrections catch thin geometry between samples. These measurements precede the final child and card safety checks. The untouched master remains available for a lower collar.

The contact layer reads the exported mesh names in [hair_contact.py](../pipeline/hair_contact.py). Extend the layer list for new garment components. A bare neck supplies no information about a future garment. The fit assumes a fixed bind pose. Moving shoulders and deforming cloth need their own tests.

## Start a new character

Start with the concept, a hair-only turnaround, the Studio volume and fitted scalp studies. This first command only prints the plan. An unused ID and `--hair recipe` let the observations determine the hairstyle.

```sh
python thrum.py create june --image ./portrait.png --fitted --hair recipe --hair-study-rgb --hair-roots --plan
```

A fresh face-only build with fitted studies and retexture has these request budgets before retries.

| Choice | Nano Banana image outputs | Tripo Studio jobs |
| --- | ---: | ---: |
| Standard face or face with a local `--hair crop` | 128 | 2 |
| `--hair recipe --hair-study-rgb` | 129 | 3 |
| `--hair recipe --hair-study-rgb --hair-roots` | 131 | 3 |
| `--hair recipe --hair-study` | 137 | 3 |
| `--hair curls --hair-roots` | 130 | 2 |
| Combine `--hair-study` and `--hair-roots` | 139 | 3 |
| Include the frontal concept `--hair-mask` as well | 140 | 3 |

`--hair-study-rgb` adds one 4K sheet and one unrigged four-view reconstruction. It reads colour from the lossless sheet. `--hair-study` additionally requests four pairs of 2K depth and normal estimates. Choose one option. `--hair-roots` sends a locally rendered four-camera sheet of the fitted head plus the concept for a close-cut study, then sends that study for a scalp mask. A separate `--hair-mask` can help the portrait fit, especially on light hair. The dressed route already requests that mask and a fabric reference. Plan the actual subject to see the effects of stored evidence or skipping the face retexture.

The following command submits missing requests on a [configured host](build.md). It can incur charges. Use an image you can send to the configured providers.

```sh
python thrum.py create june --image ./portrait.png --fitted --hair recipe --hair-study-rgb --hair-roots --adapter pipeline/studio_codex.mjs --render
```

Repeat the same command after an interruption. If no hair profile exists, `create` writes the selected style and study flags to `sources/june/hair.json`. It leaves an existing artist profile intact. For an existing profile with the study switched off, `--hair-study` enables the study for that run. For later recipe-only runs set `volume` to true and `maps` to the chosen mode. Existing profiles are preserved. Use `--hair-study-rgb` explicitly when opting out of previously selected dense maps.

After capture, rebuild the full character privately and promote it after checks with `python thrum.py create june --offline --fitted --hair recipe --jobs 2`. Use `THRUM_OFFLINE=1` to disable provider access across commands. Include `--hair recipe` when rebuilding the complete character with its groom. A face-only publication can replace the web directory. The lower-level `python thrum.py rebuild june --hair recipe` is intended for local development.

### Optional staged capture

On an existing portrait, generate the fitted base views locally. The second command requests up to two paid 4K outputs. Run it with the original concept and fitted head available. Each completed image is cached. Omitting `--mask` from the paid call allows review of the close cut first.

```sh
python thrum.py hair-roots june
python thrum.py hair-roots june --capture --mask
python thrum.py hair june --render
python scripts/hair_roots.py june
```

Inspect `proof/58-hair/reference/june/scalp-{base,buzz,mask}.jpg`. In `proof/58-hair/ear-fit/roots.jpg`, yellow outlines the raw proposal and cyan shows individual strand attachments. Add `--guides` to plot editable guide roots instead. Red fill shows where the mask includes ear-region triangles. A red circle marks a sampled guide intersection and a solid red dot marks a forbidden root. A mask can be slightly misplaced even when the head silhouette looks exact. Check the temple corners against the original concept and inspect both ear attachments and the nape.

An available scalp mask activates the fit automatically. Set `"growth": false` to use only the local landmark fit. Set `"growth": true` to require the registered studies. The mask belongs to the head across all styles. The pipeline checks the concept, input chain, fitted head geometry, and camera frame. A changed fit needs a corresponding new study or the local fallback. Keep the old capture and receipts together.

For an existing portrait, choose the style in `sources/june/hair.json` or allow the reference prompt. Inspect the sheet before the Studio request. The middle command adds the optional depth and normals and can be omitted.

```sh
python thrum.py hair-views june --capture
python thrum.py hair-views june --capture --maps face west back east
python thrum.py studio june --stage hair --adapter pipeline/studio_codex.mjs
```

Without `--capture`, `hair-views` can prepare missing crops from a saved sheet locally. Without `--adapter`, `studio` prints the four-view handoff. Save the default textured binary glTF to `sources/june/hair/volume.glb` and repeat `python thrum.py studio june --stage hair` to record that file against the four inputs. This records the supplied artifact locally. Keep the original Studio job and account evidence separately. The automatic path checkpoints the accepted task, export and image hashes. A mismatch requires restoring the matching files or starting a separate study.

Check that both profiles agree on the part and length, that the face opening is empty, the tips are in frame and the correct profile is on each side. Set `"style": "reference"` and `"volume": true` once the study is complete. Set `"maps": true` only when all eight estimates are available. The original face depth maps infer skin underneath the hair and are unsuitable for tracing locks.

## Choose a style or cut

Run `python thrum.py hair ren --variants` after building the primary groom to add the remaining local presets to **Inspect → Hair**. The player loads one active style at the selected level. The URL remembers your choice, for example [Ren with curls](http://127.0.0.1:5189/?c=ren&shot=Portrait&hair=1&style=curls). Alternative recipes preserve the subject's pigment and density, reset the regional cut and omit the original hairstyle's scan. They live in sibling `hair-styles/<style>/` directories. Rerun after changing the primary recipe or republishing a full character.

Use `python scripts/hair_styles.py ren` with the local viewer running to try all four styles privately. Add `--published` to photograph the current menu without rebuilding. Use `--styles curls trim --cut .72` on a curly subject to compare the original length with a shorter version in private. The script writes the front, profile and exact recipe for each trial under `proof/58-hair/styles/<id>/`. Run `python thrum.py hair ren --config path/to/recipe.json --render` to publish one. For a permanent selection, save that recipe as `sources/ren/hair.json`.

A recipe is a partial JSON object. The omitted settings use [these defaults and bounds](../pipeline/hair_config.py).

```json
{
  "style": "curls",
  "volume": true,
  "maps": true,
  "growth": true,
  "part": 0.39,
  "tuck": 0.95,
  "guides": 3300,
  "children": 23,
  "cut": 0.9,
  "color": "#281811",
  "diameterUm": 73,
  "wind": 0.42
}
```

| Control | Effect |
| --- | --- |
| `style` | `reference` uses the observed volume. `swept`, `crop`, `curls` and `knot` work locally without a study. A different `--style` disables the original volume and maps. The measured solver uses no preset comb. |
| `growth` | Use four-view segmentation and measured darkening to refine the root area. The mesh ear exclusion applies either way. |
| `seed`, `guides`, `children` | Random seed, guide count and child budget. Density, spacing and measured flyaways determine the final count. Each child has its own scalp binding. |
| `cut`, `sides`, `nape` | Retained arc-length fractions. The regional controls multiply the global cut. Reducing the length of a tied style can remove its knot. Choose a loose style to restyle it. |
| `hairlineMm`, `part`, `tuck` | Hairline height adjustment in mm. The part and tuck control the preset comb. The multiview solve follows the observed flow. Positive X points right in a frontal view. |
| `temples` | Optional, 0 to 1. Trust the portrait's own hair edge at the temples down to the sideburns when the side studies place it further back. Use it only for hair combed off the face. |
| `lift`, `curl`, `clump` | Preset lift and curl amplitude, plus child convergence within locks. |
| `flyaways`, `frizz` | Probability of fine strays and strength of smaller deviations. |
| `color`, `silver`, `roughness` | With a reference volume, `auto` samples the interior of all four isolated views. A six-digit sRGB hex colour fixes the base. Set `silver` to a fraction from 0 to 1 to control the second pigment. Roughness controls highlight spread. |
| `diameterUm`, `wind` | Nominal Blender fibre diameter in micrometres and initial air strength. Runtime fibre width is adjusted for screen visibility. |

## Groom in Blender

1. Open `exports/<id>/hair/hair.blend` in Blender 5.3. The file includes the portable head, packed textures, lights, camera and the 12 original performance actions. Play the Reel to check the head attachment.
2. Select **Render Strands**. In the **Groom • cut and motion** modifier, adjust **Length**, **Wind**, **Gust speed** and **Sway**. Keyframe these for a shot. The browser also computes inertial sway from the actual pose.
3. Unhide **Groom Guides** in the Outliner. These are the undressed master guides. Sculpt with Comb or Snake Hook. Keep the original curve order, point counts and roots fixed. The live modifier transfers each guide's edit to its children. The scene stores the root triangle binding, surface UVs and rest positions.
4. Save a separate copy such as `art/june-look.blend`. Rebuild the groom and the three web levels with `python thrum.py hair june --from-blend art/june-look.blend --render`. Use the same head and source recipe. The importer takes the guide positions and saved Length setting. It excludes animated wind, material changes and arbitrary modifiers. Embedded scripts are disabled.
5. Keep the artist copy with the recipe. A fresh procedural build without `--from-blend` regenerates the source guides. Recheck clearance after any manual comb, substantial trim or wardrobe change.

## How the evidence is used

- **Registration** uses the original portrait and sculpt landmarks, the Tripo head, pupil distance and optional mask. The final Face triangles supply the exact barycentric roots. The reference volume is registered in the same eye-centred frame.
- **Root placement** uses the head template's pinna and attachment vertices. A surface distance walk crosses UV seams and keeps both guide and child roots out of the ear region. The four camera masks and the observed darkening of the clipped scalp are combined in a continuous scalp chart. The final footprint retains concave temple edges. The local fallback places the sideburns relative to each ear. Each lower detail level binds again on its own skin mesh.
- **Shape** starts with the registered hair-only Tripo surface. The original portrait, growth area and exposed silhouettes refine its alignment. Fourteen projections of the scan give surface evidence. A depth buffer rejects hidden parts of the fitted head. Local image gradients vote for directions in a common 3D frame. The solver follows both signs of each direction, selects a scalp end and assigns the resulting paths to the sampled roots.
- **Loose ends** come from thin dark ridges outside the solid hair in the four photos and visible paths near the temples in the concept. Compatible observations in two views estimate depth. A short single-view path can continue the tangent of an existing lock. The solver rejects unsupported long paths and fits follower counts to the opacity outside the main shape. Each accepted end still belongs to a strand attached to skin.
- **Gathered hair** needs a supported narrowing near a separate mass. When the evidence agrees, the solver routes guides through the tie, measures transverse wrapping, follows the flow over the outer turns and fits projecting tufts. The fitted release point limits motion near the tie. A missing study means that feature was not established.
- **Optional depth and normals** contribute orientation only where the picture has little texture and both gradients agree. Generated depth disagrees with the registered surface, especially at wisps. It is never treated as a measured distance in the groom. Use `python pipeline/hair_volume.py june` to derive aligned colour, normals and 16-bit depth from a single visibility buffer. Depth zero is uncovered. Subtract 32768 and divide by 100 for millimetres.
- **Motion** uses a travelling gust, lock-specific phase, length-dependent stiffness and a bounded lateral response. The build checks the neutral head, neck and available collar meshes along the direction of travel. It limits movement, bends or shortens obstructed ends and narrows card edges locally. This is a conservative approximation for the reference outfit. It does not simulate strand-to-strand friction, cloth changes, wetness, or arbitrary contact during performance.
- **Contact** uses actual exported head triangles. Two-sided segment tests catch crossings between control points. The swept area of a moving edge is a trapezoid along the wind axis. The builder checks it, the card faces at both extremes, the reconstructed instanced fibres and subdivided Blender curves. A conservative envelope allows for jaw travel and local expression changes. Blender also gives shallow render strands an outward launch from the plane of the root triangle. This avoids a short inward bend between the root and the first subdivision.

## Keep the roots on the moving skin

The Head joint supplies the rigid transform. A brow raise can also move the skin beneath the temple by over a millimetre. The groom samples the local displacement of the fitted Face mesh before applying the wind and trim. Both vertices of a card receive the same translation. The undercoat follows the skin and retains its 0.16 mm offset. Nearby sections of hair follow the skin less as they leave the scalp. A curl returning close to a temple picks up the local deformation again.

- In Blender the modifier reads the evaluated Face vertices in the strand object's coordinate system. It subtracts their stored neutral positions and interpolates the difference onto render curves. The editable guide cage stays in its rest pose. Keep its topology and the Face topology unchanged.
- In the viewer, `_SCALP` on Locks and Undercoat is an unnormalised unsigned short vector of four values. The first is a triangle number in the Face index buffer of this exact detail level. The remaining values are its three barycentric weights multiplied by the local follow strength and 65,535, then rounded. For a sum of 65,534 to 65,536, divide by the sum. Otherwise divide by 65,535. The vertex buffer is recomputed from rest for each changed set of shape weights. Filaments, shadows and the root inspection overlay use the same positions.
- For another renderer, bind the matching Face and Hair together before any index reordering. Preserve or remap triangle indices through import, optimisation and LOD changes. The example uses a rigidly skinned scalp. Port the [binding logic](../pipeline/hair_skin.py) and [viewer follower](../web/hair.js) if you need facial deformation in another engine.

## Review a new groom

With the viewer running, use `python thrum.py hair-review june`. This local check reads the published files, validates the head and strand hashes, captures the actual WebGL model and writes `.cache/hair-review/june/`. Use the [hair review skill](../.agents/skills/thrum-hair-review/SKILL.md) with the [face review skill](../.agents/skills/thrum-face-review/SKILL.md).

1. Compare `actor.jpg` with the concept. Check the part, silhouette, colour, sideburns, ear openings and curl pattern. In `registered.jpg`, the pupils determine roll and scale. The overlay in `difference.jpg` shows missing hair in teal and excess hair in coral. Dim areas were excluded. Without a concept mask this is a partial crown and temple measurement. A missing detector cache or ambiguous foreground is reported explicitly.
2. On measured grooms, compare `turnaround.jpg` and the four source projections. `review.json` identifies where the contour, visible flow or fine hair diverge most. Angle errors ignore direction reversal. Fine hair recall and precision measure opacity near observed wisps within a 1.8 mm tolerance. The silhouette score uses the area of overlap divided by the combined area. Both images are seen through estimated cameras and the source pictures were also used to fit the groom.
3. Check both ears and the nape in motion, then check the intended outfit. Inspect the most divergent views and record an art decision separately. A high score can still hide a uniform bun, broken ringlet or over-bright part. A failed geometry check always needs a repair.
4. To evaluate the optional maps, run `python scripts/hair_fields.py june --render` with a full map set. The test reuses identical RGB pixels, projection, scalp and mesh, checks both sets of root bindings, then captures both strand builds privately. The comparison measures consistency with the supplied views. A different head or hairstyle still needs independent review.

## Outputs and checks

| Location | Contents |
| --- | --- |
| `sources/<id>/hair/` | Optional isolated reference sheet, tiles, dense observations, Studio volume and receipts. Keep private job records out of the web build. |
| `exports/<id>/hair/master.npz` | Reusable cut on the fitted head before outfit contact. Same bindings and units as the worn guides. |
| `exports/<id>/hair/guides.npz` | Outfit-specific neutral samples in millimetres, X right, Y up, Z forward, relative to the eyes. Includes root triangle, barycentric weights, fine and fringe flags, phase, mobility, measured child counts and release fractions. |
| `exports/<id>/hair/hair.json` | Effective recipe, eye and Head offsets in metres, source hashes, registration, measured guide ranges, checks, validation and output hashes. |
| `exports/<id>/hair/` | Packed Blender file and optional portrait, 2048² transparent fibre atlas and 2048² projected root shadow. |
| `web/public/characters/<id>/hair/` | `manifest.json`, `roots.bin`, `strands.bin` and `lod0.glb` through `lod2.glb`. Attach the Hair node to the matching Head joint with identity local transform. All vertex data is in metres. |
| `web/public/characters/<id>/hair/study/` | Named JPEG previews for the Hair chapter. Only these previews are copied to the viewer. Keep the original inputs and receipts in the private project. |
| `exports/<id>/hair-styles/<style>/` and `web/public/characters/<id>/hair-styles/<style>/` | Alternate procedural guides, recipe, textures and browser assets produced by `--variants`. Build a style as primary for an editable Blender scene. |

At level 0, `roots.bin` stores guide bindings followed by all child bindings, one triangle index and three normalised 16-bit weights per root. `strands.bin` stores per-strand traits, quantised controls, wind and lighting fields, and a sparse set of moving-skin bindings. [The writer](../pipeline/hair_strands.py) and [the shader](../web/strands.js) define the layout. Card strips cast shadows while the individual strands are visible. The same packed positions are checked for intersections after decoding.

The GLBs include the undercoat, card material, `_FLOW` tangent, three morph bases and **Sea breeze** clip. Level 0 stores `_GROOM` with the available lift, density and lateral spread per vertex. [The web renderer](../web/hair.js) adds two directional highlights, instanced close-up detail and the length preview. Other engines need equivalent shader and animation logic. Check the manifest's head hashes before combining assets.

### Check the pigment

Strand format 2 adds one signed little-endian float per hair after the four-float trait block. The magnitude drives variation and a negative sign selects the silver pigment. The reader also supports format 1. A seeded field at scalp roots varies neighbouring locks and favours the temples when a silver fraction is present. The same assignments feed Blender and the full-detail viewer. Cards approximate the regional tint. The viewer varies highlight width with the recipe roughness and lights the strand edges from behind. Compare the three representations in similar lighting. Their material models differ.


When both colour settings are omitted, a measured style derives the base colour and estimates how many hairs should be pale. The solver excludes white edges and looks for bright, weakly saturated pixels in at least three views. A concept mask can refine the base. See `reference.palette` in `exports/<id>/hair/hair.json` for the estimates by view. The numeric result is in `runtime.color` and `runtime.silver`. Alternative styles created with `--variants` inherit those values.

An explicit base colour defaults to zero silver unless the recipe also supplies a fraction or `"silver": "auto"`. Local presets without a hair study use the concept sample or a fallback brown and default to zero silver. Check mixed, blond, dyed and highly reflective hair against the original portrait. Consistent highlights in the source can resemble grey strands. With light hair, include `--hair-mask` when planning a face-only build. A dark contrast estimate can miss the pale sides and bias both the fit and its score.

### Run the extended review

Start the local viewer and install the browser dependencies first. With all four styles published on the three example characters, run the following from the project root.

```sh
python scripts/hair_audit.py mara ren ivar --all-reels
python scripts/hair_audit.py mara ren ivar --all-reels --collect
```

The first command verifies the assets, captures browser motion, checks every style against the face and reopens the three primary Blender scenes. It saves reports under `.cache/hair-audit/`. The second command rechecks completeness, hashes and measurements from those reports without taking new captures. Use `--out` to choose another folder. Use `--variants` in place of `--all-reels` for pose checks on alternatives and full playback only on primary grooms. Omit both flags to check one groom per head. Use `--web-only` on web builds without native scenes. Read `summary.json` only after a successful run. A full pass across all characters, alternatives and authored curves can take hours.

### Run individual checks

```sh
python thrum.py hair ren ivar mara --verify
python tests/verify_hair.py ren ivar mara
python scripts/hair_clearance.py ren ivar mara --blender
python scripts/hair_outfit.py ren ivar mara --variants
python scripts/hair_intersections.py mara ren ivar --blender --fibres --loads 0 -1.62 -1 -.5 .5 1 1.62 --strict --cubic
python scripts/hair_motion.py mara ren ivar --peaks 3 --isolated --fibres --loads 0 gust -1.62 1.62 --strict
python scripts/hair_blend_motion.py mara ren ivar --all-frames --strict --cubic
python scripts/hair_roots.py mara ren ivar
python scripts/hair_compare.py mara ren ivar --ear --size 760 --out proof/58-hair/ear-fit/after
python scripts/hair_compare.py mara ren ivar --crown --angles 3.1416 2.45 0 -1.7 --out .cache/crown
python scripts/hair_gallery.py mara ren ivar
python scripts/hair_observations.py ren ivar mara
python scripts/hair_fields.py ren ivar mara
python scripts/check_hair.py ren ivar mara
python scripts/check_hair_pins.py ren ivar mara --variants
python scripts/hair_playback.py mara ren ivar --wind 1 --fibres --strict
python scripts/benchmark.py --names mara ren ivar --hair fibres --shot Portrait --out .cache/hair-fps.json
python scripts/reel.py --hair --names ren ivar mara --turntable --wind 1 --width 864 --height 864 --seconds 10 --fps 30 --out proof/58-hair/turntable
```

The replay test compares guides, both textures, studies, bindings, individual strands and all three web meshes byte for byte, refits from the master, then reimports a Blender brush edit and a length change. Use it on procedural grooms with the same environment. The Blender file itself contains application metadata and is checked after reopening.

The outfit test intersects the fitted guide curves, decoded web strand segments and all three levels of card geometry with the actual neck and garment triangles. It checks seven signed wind loads for web geometry. Master crossings are informational. Fitted crossings fail the test.

The clearance test checks approximate head and clothing envelopes. The radial head estimate can bridge a hollow at the nape. For flagged points, inspect `nearestTriangles` for the distance to the actual mesh, with positive values on the outside. The intersection test reads all exported ribbons and, with both options, all saved Blender strands and the centre lines of the close-up fibres reconstructed on the CPU. It excludes the first 0.01 mm of intentional root contact. It measures the specified signed wind coefficients against the neutral head.

Use `--cubic` for final checks. The solver intersects each Catmull-Rom span with candidate triangle planes and tests the resulting points against the triangles. The neutral Blender check also bounds wind motion over the entire interval, including overshoot from neighbouring controls. A flagged span in this conservative bound needs inspection even when no individual load crossed the surface. Without `--cubic` the test samples four straight pieces per span by default. This can miss a short excursion between samples.

The motion test scores the displacement at every stored expression key. With `--peaks 3` it tests collisions in the most displaced pose from each third of each action. `--isolated` also tests the public morphs affecting scalp pins, one at a time. Use `--rigid` without `--strict` to measure how much the roots would drift from head rotation alone. For alternate styles, use `--layer hair-styles/crop` or the corresponding folder with both tests, omit `--blender` and specify a separate `--out`. The Blender motion test reopens the authored file, evaluates the modifier and tests all render strands against the moving face. Use `--frames 0 121 457 458` for a short pass.

The live pin check compares all individual root bindings at level 0 and both card root vertices against Three.js's skinned, morphed Face in the running browser. It also checks undercoat offsets, the root markers and the return to rest. The playback test records the viewer's facial and wind weights over a full Reel, hashes the matching GLBs and reconstructs every frame locally for contact testing. Supply the same `--seconds`, `--fps` and `--wind` as your Reel capture. Default duration is 19.2 seconds at 30 frames per second. The gallery needs a set of baseline frames from the same ear camera, supplied with `--before`. Use `--shot LeftEar`, `--shot RightEar` or `--shot Hairline` in place of `--turntable` to record close-ups.

These are sampled checks. They exclude rendered fibre thickness, full cloth motion and arbitrary simultaneous controls. Inspect in-between motion and silhouette in the intended camera and engine before accepting an asset. The camera, viewer and reel checks need the local viewer, Chrome and Playwright. Video capture also requires FFmpeg.
