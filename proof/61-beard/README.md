# Arun · First beard study

[Open the interactive study](study/arun/index.html) · [Casting portrait](arun.png) · [Turnaround](../../sources/arun/views.png) · [Observed density and direction](study/arun.jpg)

Arun is a fictional 38-year-old Indian sound recordist. The [text-only prompt](prompt.txt) produced the casting photo. His [recipe](recipe.json) uses the stock head and dental settings. No hand-painted mask, edited portrait, mesh fix or person-specific threshold went into the build. The earlier motion prior is unchanged. The four-character [checkpoint](../60-photographic/README.md) remains in the main viewer.

## What to inspect

Toggle **Strands** against the photographic base, rotate to either side, and use **Clay** to see where individual hairs attach. The hair layer adds the visible ends of a short beard above the existing volume. The first frontal projection stretches under the jaw and misses some of the hair near the ears. The open mouth has no interior in this diagnostic mesh. The smile and jaw sliders use initial template motion. The published rig still needs its own registration, scalp hair, materials and validation.

The shared [beard detector and binder](../../pipeline/beard.py) looks for oriented contrast and relative darkening in the neutral capture. The subject's cheeks provide the local exposure reference. The gate requires support on both cheeks and the chin. A border protects the nose, lips and mouth corners. This initial detector targets short, dark, full beards. It may miss light, patchy, long or isolated facial hair. The original stubble path remains available separately.

The high-detail WebGL viewer reads a mesh-bound stream. Each root follows a face triangle. The tangent rotates with the deformed triangle and the shaft tapers towards its tip. The loose ends are a viewer layer. The portable GLB, Blender and lower levels retain the captured surface texture. The detector [activated on Arun only](study/support.json). The study generated 10,035 roots. The [attachment test](study/arun/attachments.json) compares the rendered roots against independently skinned positions through neutral and all 52 controls individually, including head rotation. Maximum drift was under 0.00001 model mm. This measures root attachment only. Shaft collisions, mixed expressions and final likeness need further checks. A second offline build produced byte-identical mesh and strand files.

## Repeat the offline study

From the repository root with the Python environment active and Node packages installed, run the following. Chrome is required for verification.

```sh
THRUM_OFFLINE=1 python scripts/beard_study.py arun ivar mara ren orla --out proof/61-beard/study --preview
node scripts/beard_preview.mjs proof/61-beard/study/arun
python tests/verify_beard.py proof/61-beard/study/arun
```

## Capture checkpoint

Google paused image generation at the project spending limit and the retry returned the same limit. The portrait, 10 generated images, their receipts, local landmarks, first Tripo Studio sculpt, registered guide cameras and UV template are saved. The [remaining plan](remaining.json) lists 24 planned images and two Studio jobs. The [original plan](plan.json) covers 34 images and three Studio jobs before retries. The next missing output is the compression normal map.

Review the plan offline with the command below. Once provider capacity is available, removing `--plan` resumes paid work using the saved receipts. Inspect the new plan if files change. No billing settings were changed.

```sh
.venv/bin/python -u thrum.py create --manifest proof/61-beard/cast.json --photographic --basic --hair recipe --hair-study --adapter pipeline/studio_codex.mjs --max-images 24 --max-studio-jobs 2 --jobs 2 --render --plan
```
