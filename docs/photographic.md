# From selected portraits to a cast

Orla uses a compact face fit and an observed groom. Every person gets a fresh sculpt, face registration, textures, eye and mouth geometry, skin response and hair. The reusable template supplies a common control layout and estimates any missing expression targets on the compact route.

## Plan a batch

Start with the [local installation](../README.md#rebuild-from-local-captures). For casting, generate independent text-only candidates in ImageGen. Describe one adult in ordinary broad window light, a level gaze, relaxed lips and a plain background. Specify the face proportions, hair, eye colour and any distinctive features. Leave room above the crown, on both sides and under the chin. Choose once at native size. Inspect the lids, individual lashes, hairline, skin and mouth. Repeating an edit can change the skin pattern. Keep the chosen file and prompt together. The build takes one approved portrait per ID. The casting tool has no role in the offline replay.

Copy [the sample](../examples/photographic.json) next to a directory named `portraits`. Paths are relative to the manifest. Each ID is unique. An optional `recipe` path points to a complete recipe based on `templates/recipe.json`. Set the intended age and puppet scale there when known. A resumed subject can use just its ID.

```json
{
  "subjects": [
    {"id": "june", "image": "portraits/june.png"},
    {"id": "kit", "image": "portraits/kit.png"}
  ]
}
```

Check the proposed work with no writes, secrets or provider calls.

```sh
python thrum.py create --manifest cast.json --photographic --basic --hair recipe --hair-study --plan
```

| Fresh photographic head including retexture | Images | Studio jobs | Evidence |
| --- | ---: | ---: | --- |
| `--basic --hair recipe --hair-study-rgb` | 26 | 3 | Four captured poses and an isolated hair sheet |
| `--basic --hair recipe --hair-study` | 34 | 3 | Orla's route adds eight hair fields |
| Same plus `--hair-roots` | 36 | 3 | Two more images for a fitted growth area |
| `--fitted --hair recipe --hair-study --hair-roots` | 139 | 3 | Full camera, expression, oral and scalp studies |

These are requested outputs before retries. Casting and optional validation views are separate. The compact route uses 13 foundation captures, a hair mask, six colour views, five normal fields and nine isolated hair outputs. Each Studio job supplies the sculpt, its retexture or the hair volume. Use `--fitted` when close dialogue, an unusual dental profile or a signature expression needs individual evidence.

After authorizing the paid capture and setting up the [provider handoff](build.md), run the chosen plan. For the two compact portraits above the planned ceiling is 68 images and six Studio jobs.

```sh
python thrum.py create --manifest cast.json --photographic --basic --hair recipe --hair-study --adapter pipeline/studio_codex.mjs --max-images 68 --max-studio-jobs 6 --jobs 2 --render
```

The limits apply to missing planned outputs before the batch starts. They cannot limit charges for retries or requests already in flight. A provider spending pause interrupts the image queue. Inspect the run journal, outstanding plan and account status before resuming. Use the same command after an interruption. Add a subject ID after `create` to select one manifest entry. A changed portrait requires a new ID. Each completed ID is validated and published independently. The batch stops at a failure and retains the last published assets. The next run reuses valid recorded captures. `--jobs` controls concurrent level checks.

## Protect the original face

1. **Keep the chosen portrait.** A text-only four-up sheet can change the face. The capture stage uses the chosen image for identity, with separate neutral and expression evidence. A second-generation sheet never replaces the casting original.
2. **Register each angle.** Nano Banana supplies the neutral head, colour views, eyes, mouth and field images. The fitted cameras and occlusion tests determine where to use each view. The photographic profile projects the supported pixels into UV space locally. Weak coverage falls back to the existing atlas. See `pipeline/registered_atlas.py`.
3. **Separate freckles from shape.** Align landmarks and intersect the skin masks before transferring local colour detail. The transfer suppresses high contrast borders, distorted triangles, lighting shifts and hair. Depth and measured normals supply the relief. This avoids applying two extra colour-gradient normal passes to the same freckles. See `pipeline/portrait_pigment.py` and `pipeline/skin_relief.py`.
4. **Fit motion with evidence labels.** The compact fit uses seven registration views and four actual pose studies. For the other fifteen targets the common template contains median changes relative to neutral in pupil coordinates, lip curves and anatomy estimates. The rig fits those changes to the current face. The estimated poses have zero photographic confidence. The strain atlas uses the captured stretch and compression. Record both sets in `compact-fit.json`, the runtime and the review. The full route keeps the original nineteen-pose requirement.
5. **Build the groom.** Use the visible silhouette when a portrait crops the crown. Cross-check the back and profiles in the isolated views. Project the strongest asymmetric locks only where the evidence supports them. Check unsupported paths passing over the eyes against both frontal images. The solver estimates colour from interior hair pixels and bounds the glint correction. With no scalp study, growth is estimated on the fitted head. See the [hair guide](hair.md).
6. **Check the exported rig.** Run the same contact, eyelid, self-intersection, dental, sweep and asset checks on all three levels. Check the Blender round trip, hair bindings, wind and expression motion. Inspect the linked review against clay and colour renders. An `inspect` report lists uncertain observations. Preserve it until each is resolved. A failed geometry check blocks publication. Change the shared script or collect better evidence and rerun the batch before considering any local exception.

## Read the depth and normals

[Google's dense visual perception guide](https://aistudio.google.com/docs/image-generation#promptable-dense-visual-perception) describes the colour-encoded depth and camera normals. The source PNGs are kept intact. The registration solver calibrates each view's depth scale, offset and normal orientation. It reduces large outliers, compares multiple views and bounds the fitted displacement. A single-image estimate cannot establish physical millimetre accuracy.

```sh
python scripts/pixel_fields.py orla
```

The command exports `exports/fields/orla/front/fields.npz` at input resolution, a comparison image and a JSON report. Use `numpy.load(path, allow_pickle=False)`. Read `depthMeters` for the nominal provider palette distance and `depthMm` for the calibrated camera coordinate on the model. The latter increases towards the camera. `normal` has three calibrated unit components. Compare `meshDepthMm` and `meshNormal` only over `overlap`. Missing values are NaN. `depthAgreement` is a confidence weight. Compact captures have a paired field on the front and supplementary normal views. A full capture can export additional paired views using `--views`.

## Rebuild and review offline

From a replay archive with its inputs installed, the first command verifies the inventory. Remove `--plan` to run the batch. The remaining commands target the fourth example. Browser checks need the [local viewer](../README.md#inspect-the-characters).

```sh
python thrum.py create --manifest examples/replay.json --hair recipe --offline --max-images 0 --max-studio-jobs 0 --jobs 2 --render --plan
python thrum.py create orla --basic --hair recipe --hair-study --offline --max-images 0 --max-studio-jobs 0 --jobs 2 --render
python thrum.py review orla --checks exports/orla/checks --url http://127.0.0.1:5189/
python thrum.py hair orla --verify
python thrum.py hair-review orla
```

Read `exports/ID/run.json`, `published.json` and `review/review.json` alongside the head and groom. Keep the hashes. Only the poses with images can support a direct visual comparison. Test the estimated poses in motion and flag implausible transitions. A visually plausible model can still deviate from a particular person's performance.

For regression work, `python tests/rehearse_capture.py orla` replays recorded responses with a deliberate interruption. `python tests/compact_replay.py ivar mara ren --work .cache/compact-trial --jobs 2` builds anonymous copies with the reduced evidence. The three subjects also contributed to the motion prior, so these checks measure compatibility. Use new subjects to evaluate generalization. Regenerate the shared prior with `python scripts/motion_prior.py ivar mara ren --out .cache/motion-prior.json` and compare against the pinned file before adopting changes.
