# Creating and replaying a character

For the fourth character, start with the [photographic workflow and batch manifest](photographic.md). The standard fitted route below uses a separate generated UV proposal. The photographic route builds that proposal locally and can recover a compact rig from the foundation studies.

Work at the repository root with the Python environment active and Node packages installed as in the [README](../README.md). Local examples can be rebuilt with the cached inputs. Use `python thrum.py --help` and `python thrum.py status` for command and capture inventory. A cached build does not invoke generative services.

## Create from one image

For [editable hair](hair.md), add `--hair recipe --hair-study-rgb --hair-roots` to the plan and execution commands. On a new ID this selects the reference solver. It requests a hair-only turnaround, a Tripo Studio volume and two fitted scalp images. Use `--hair-study` instead of `--hair-study-rgb` if depth and normal estimates are also wanted. Local presets `--hair swept`, `--hair crop`, `--hair curls` and `--hair knot` need no extra provider outputs. Keep `--hair recipe` on offline rebuilds so the head and groom are published together.

Use a lowercase subject ID beginning with a letter. The ID stays in filenames and links. The display name, role and styling can change. Replace `june` and the example path with your own inputs. The command below decodes the image header, checks the recipe and reports the missing stages as JSON. It does not create the subject, read provider secrets or make requests.

```sh
python thrum.py create june --image /path/to/portrait.png --fitted --plan
```

To execute that plan on an authorised host with both providers configured, run the next command. It incurs charges for missing image and Studio jobs. The default recipe is `templates/recipe.json`. Supply `--recipe my-recipe.json` if you already have different template priors. Keep that file with the same portrait on subsequent runs.

```sh
python thrum.py create june --image /path/to/portrait.png --fitted --adapter pipeline/studio_codex.mjs --render
```

A completed run registers the character in the local viewer. Reload an open development viewer and use `?c=june&shot=Portrait`. Build the static viewer again before distributing it. All the plates, lighting tools and expression comparisons read the same character catalog.

### Resume and inspect

- Rerun the same command to reuse complete inputs. The original source digest or the prepared concept digest must match. A new picture needs a new ID. Supplying `--image` or `--recipe` is optional after initialisation.
- Use `python thrum.py create june --fitted --plan` to see outstanding image outputs, local derivatives and Studio stages. The run record carries the fitted or basic choice and the retexture setting across a handoff. A pending Studio stage may resume an existing service task. The total is an inventory before retries, never a currency quote.
- Use `python thrum.py create june --fitted --offline --jobs 3` after all observations are available. Cloud calls are disabled. The local preparation stage can regenerate missing labels and crops from complete stored images. The command also honours `THRUM_OFFLINE=1`. Add `--skip-retexture` when a second Studio pass was deliberately omitted. The flag skips a request and keeps any already saved texture.
- To build several staged IDs, use `python thrum.py create june sol --fitted --offline`. Every input is checked before work starts. Each ID has an independent run record and catalog entry. The jobs setting parallelises validation across detail levels within one build.
- The request inventory is recalculated from files. Each rerun bakes and verifies the local outputs again. A stopped provider task can still have a cost. Review uncertain Studio submissions in the authorised host before submitting a replacement.

| Result | Where to look |
| --- | --- |
| Active or failed | `exports/june/run.json` records the stage and state. A failed geometry check leaves diagnostics under `exports/june/failed-*/`. The preceding published viewer stays available. |
| Studio handoff | Exit code 3 and `state=handoff` mean the requested Studio GLB is needed. Complete the handoff below and rerun. |
| Published | `exports/june/published.json` identifies the last accepted asset, its hashes, level budgets and viewer path. `exports/june/checks/` contains the reports. |
| Visual questions | `exports/june/review/review.json` and the image sheets explain each finding. `inspect` leaves visual judgement open. A blocked or incomplete fitted review stops publication. |

The `create` command builds into a private work directory and promotes verified assets. The source folder retains editable maps, measurements and the fitted identity during a run. Keep source files under your own version control. When a build omits an earlier Blender file or preview, the older copy moves under `exports/june/history/`. The lower-level `rebuild` command writes directly to the local viewer for development. Use `create` for guarded publication. A normal exception during promotion restores the previous files. Keep backups for power loss or a forced process termination.

## Prepare a subject manually

1. Choose a well-resolved portrait with visible features and a usable licence. Provide an original or authorised likeness. A near-frontal image with neutral lips and readable brows is easiest to fit. The process reconstructs hidden anatomy from references and assumptions. It supports human proportions.
2. Run `python thrum.py init june /path/to/portrait.png`. This stores an sRGB 2048-square concept with aspect-preserving borders, its hash and `sources/june/recipe.json`. It refuses to overwrite a subject. Use a new ID when changing the concept. Passing `--recipe /path/to/my.json` copies a preset at import time.
3. The default recipe builds a portrait with a capped neck. You can leave the defaults intact. To steer the body prior, edit the display name, role, height in metres, age in years, normalised age and build controls. `frame` and `macro` select the CC0 base morphs using their original asset keys. The macro weights sum to one. The operator chooses these priors. `pupilSpanMm` sets the assumed pupil spacing for registration. `style` can retain its default for face studies.
4. Save `GEMINI_API_KEY` in a private `.env` using the layout of `.env.example`, or supply it in the process environment. Only capture commands require it. Keep paid Studio access in the authorised MCP host. The scripts do not extract browser credentials.

For a public cast subtitle, save one short line in `sources/june/role.txt`. The catalog uses at most 64 characters. This label is independent of the fit and display name. Run the normal build to publish it.

### Paid stages and the Studio handoff

The fitted workflow used for the showcase requests up to **128 image outputs before retries** for a fresh face-only portrait. These comprise 13 foundation outputs, 12 additional camera and UV outputs and 103 fitted observations. The supplied concept is separate. There is one Tripo Studio reconstruction job and an optional second retexture job. Counts describe outputs, not currency, and retries can add cost. The following sequence generates missing images and may incur Google and Studio charges. It sends the supplied concept and the derived reference images to the configured services. Inspect each stage before submitting it if identity, privacy or cost matters. Run one stage at a time for a hands-on build.

```sh
python thrum.py capture june
python thrum.py studio june --stage target
# Complete the Studio handoff described below.
python thrum.py angles june
python thrum.py studio june --stage retexture
# Complete the optional second Studio handoff.
python thrum.py fit-capture june --plan
python thrum.py fit-capture june
# Remaining stages run locally.
python thrum.py rebuild june --render
python thrum.py verify june --out exports/checks/june
python thrum.py review june --checks exports/checks/june
```

`capture` requests the flat-lit bald portrait, four-panel turnaround, closed lids, Compress and Stretch, camera normals, segmentation, depth reference, iris study and mouth references. The landmark stage downloads and checks the pinned MediaPipe detector on its first measurement. Its 478-point results are cached with image hashes. A failed sheet cut or an undetected face needs inspection of the image. Reading a depth estimate as measured geometry would introduce false precision. The actual shape fit uses landmarks, sculpt depth and silhouette constraints.

Without `--adapter`, `studio` prints a plan with the tool, paths and parameters. The stage waits at the file boundary. The **target** uses the connected paid Studio account's multiview reconstruction tool. The input files are `face.jpg`, `west.jpg`, `back.jpg` and `east.jpg` in `sources/june`. Keep the order **front, left-facing, rear, right-facing**. Use the specified 4K GLB export at the model's original orientation. Save it as `sources/june/target.glb`. For a subsequent automated retexture, store the successful model ID in `target.json` using the following structure.

```json
{"task":{"model_ids":["STUDIO_MODEL_ID"]}}
```

`angles` renders calibrated camera guides from this sculpt, makes the original frontal bake, then requests six individual 2K views, the side normals and the proposed 4K UV atlas. The **retexture** stage uses the same Studio model ID and four new images with the same names under `sources/june/scan/`. Save that GLB as `sources/june/retexture.glb`. The obliques are used by the local projection stage. They are separate from the four cardinal images submitted to Studio.

Both Studio jobs for each example were performed through the connected Studio tools. Their request configurations are preserved. For a new host, `pipeline/studio.mjs` exposes a tested adapter contract. It requires an authorised MCP client. An example module wrapping an already authenticated client is shown below.

```js
import {client} from './my-authorized-studio-client.mjs'
export async function callTool(name, args) {
  return client.callTool({name, arguments: args})
}
```

Pass only trusted local code. The adapter receives Studio upload grants and export URLs in memory. The included `pipeline/studio_codex.mjs` adapter uses a local Codex installation with an authenticated `tripo` MCP connection. It ran the target and retexture jobs for Ren. To run the full sequence on a configured host, use `python thrum.py create june --adapter pipeline/studio_codex.mjs --fitted --render`. Omitting `--fitted` selects a basic build without the measured pose studies and Fit panel. Without an adapter, repeat `create` after saving each requested GLB. Add `--skip-retexture` to omit the second Studio job. The authenticated client implementation belongs to the host. Mock responses exercise interruption and retry behavior without additional service requests.

`studio.mjs` checkpoints accepted task IDs under `.cache/<id>` and resumes polling on retry. It blocks automatic resubmission when admission is uncertain. Check the original task in Studio before starting another job. Preserve the checkpoint until the outcome is known. Capture jobs return cached files if the destination already exists. Regeneration is a new creative result and can change identity. Use separate IDs for experiments.

## Local build and art direction

`python thrum.py rebuild june --render` bakes all three levels and the portable head, constructs the editable master and performs a Blender reimport check. Omit `--render` to skip preview renders. `--jobs 3` on `verify` checks the detail levels in parallel. Use the default one worker on a memory-limited machine. `--no-blend` skips authoring the editable projects. The Blender Python package is still used for distance mesh reduction.

A complete `fit-capture` adds the other neutral cameras, expression plates, profiles, masks, dental arches, luminosity and surface fields, ear studies and crown. Inspect `fit-capture june --plan` before starting or resuming. It reports absent fitted outputs and separately lists missing foundation files. Finish the earlier stages first. `fit june` repeats only the offline identity solve. A regular `rebuild` repeats that solve before baking.

### Review a new groom

With the viewer running, `python thrum.py hair-review june` captures the published groom beside the concept and, when available, the four registered hair images. Review the results with the [hair skill](../.agents/skills/thrum-hair-review/SKILL.md). The geometry checks run before a staged publication. The camera comparison is a separate local review. See [the review guide](hair.md#review-a-new-groom) for diagnosis, partial coverage and interpreting the metrics.

### Review a new face

Use `npm run dev -- --port 5189 --strictPort` in a second terminal and open [June's portrait](http://127.0.0.1:5189/?c=june&shot=Portrait). The catalog is generated from completed characters. Three subjects have visible tabs. A longer cast uses a selector. The **Fit** panel shows the reference alongside a matched pose. Compare the same gesture with another character in Clay to separate shape from appearance. **Making of → Pipeline** follows the planned stages. Select **Details** for the local scripts, skill and request budget. **Studies** opens the full image collection. A fresh plan is a projection from the workflow, separate from the history of the individual capture. The viewer can serve completed characters offline.

```sh
python thrum.py review june --checks exports/checks/june --url http://127.0.0.1:5189/
```

Read `exports/june/review/review.json` and the accompanying contact sheets. The URL enables local browser screenshots. Without it, review works from disk. Review uses evidence hashes and never changes the rig. The [project skill](../.agents/skills/thrum-face-review/SKILL.md) covers the limited visual judgment step. It describes the decision format, the observations to compare and when to leave a question open. A reported depth value or inferred jaw hinge is a model estimate. The two 47° views are reserved from the extra neutral optimization. The initial sculpt, paint passes and some feature studies share their source identity.

For a suspect fitted capture, preview the dependency chain and stage a separate candidate.

```sh
python thrum.py retry june performance/full.png
python thrum.py retry june performance/full.png --stage june_alt
python thrum.py fit-capture june_alt --plan
```

These commands are offline. Running `fit-capture june_alt` without `--plan` requests the listed missing images. A staged candidate keeps unaffected observations, omits stale measurements and leaves the parent intact. Keep the original receipts and avoid editing captures in place. A speech crop belongs to the source sheet listed by `retry`.

### Edit anatomy

The generated `sources/june/identity.json` records the evidence, units, confidence and editable bounds of measured controls. `neutral-fit.json` stores the corresponding template vertex changes. To adjust a supported control, put a JSON object such as `{"teeth.anteriorAdvance": 5.2}` in `sources/june/overrides.json` and rebuild. This value is an example in model millimetres. Use the actual subject's measured value as your starting point. The reference build uses no such overrides. The stock template and anatomy solve handle Ren without a bespoke recipe. A template prior stands in for regions that no photograph can establish.

## Replay and distribution

The archive tools use a list of IDs to avoid bundling unrelated projects. Choose the IDs explicitly when distributing your own cast. Prepare the viewer with `npm run build`. To distribute Blender previews, use `--render` when rebuilding first.

```sh
python scripts/package.py replay faces viewer --subjects june --out exports/june-kits
python tests/verify_replay.py --archive exports/june-kits/thrum-replay.zip --out exports/june-kits/replay-check.json
```

`subjects.json` in each character archive names the selected roster. The replay verifier checks the manifest, rebuilds with cloud access disabled in the orchestration, then compares the hashes of all four GLBs per selected subject. Only execute replay archives built from trusted code.

Keep the recipe, concept, source images and receipts, landmark JSONs, Studio binaries, original shot order, calibration files and `scan/original.jpg`. The latter is the baseline texture for the comparison viewer. Derived maps, meshes and Blender projects can be recreated. The separate `tests/clean_room.py` test copies the cached observations into an empty working directory under new IDs with the same default template for each. It omits original recipes, overrides, maps, identities, API keys and prior build caches. Add `--verify` for all levels of geometric verification and `--url http://127.0.0.1:5189/` to test the renamed subjects through the real viewer.
