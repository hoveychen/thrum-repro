# Thrum Character Lab

Create a real-time facial rig from one character concept. All subjects share a CC0 deformation cage, 52 public facial controls and a common player. Each fit measures its own skull outline, eyelid opening, visible teeth, jaw travel, performance and skin response. A paid capture pass supplies the missing views. The local rebuild works offline.

[Open Ren](http://127.0.0.1:5189/?c=ren&shot=Portrait) · [Compare a smile with the reference](http://127.0.0.1:5189/?c=ren&fit=match&study=full&frame=face) · [Compare two rigs in clay](http://127.0.0.1:5189/?c=ren&fit=match&study=full&compare=with-mara&material=Clay) · [Follow the bake](http://127.0.0.1:5189/?c=ren&process=projection) · [Test the backlight](http://127.0.0.1:5189/?c=ren&process=lighting) · [Examine lip shading](http://127.0.0.1:5189/?c=ren&process=lighting&plate=occlusion&pcValue=26) · [Check the F sound](http://127.0.0.1:5189/?c=ren&fit=match&study=F&frame=mouth)

![Ivar, Mara, Ren and Orla in the same real-time player](proof/60-photographic/cast.jpg)

[Open Orla](http://127.0.0.1:5189/?c=orla&shot=Portrait&hair=1) · [Follow her build](http://127.0.0.1:5189/?c=orla&process=pipeline&stage=init) · [Build a batch from portraits](docs/photographic.md)

Orla is the fourth example. Her selected text-only ImageGen portrait supplies the casting and skin detail. The photographic profile uses registered colour, Nano Banana depth and normals, and a fitted moving groom. Her compact rig measures neutral, closed eyes, stretch and compression. It estimates fifteen other targets from the first three characters and keeps their origin visible in review. All four rigs share the same 52 controls.

Ren tests a short, broad face, hooded eyes and a slightly uneven smile. She was initialized with the stock recipe and a new concept. Mara and Ivar are the earlier development characters, with authored recipes. Use the same-input comparison to tell a change in facial anatomy from a change in acting.

[Four-character checkpoint](proof/60-photographic/README.md) · [Fifth character and beard study](proof/61-beard/README.md)

## Create a character

After [installing the local tools](#rebuild-from-local-captures), give `create` a new ID and a portrait. This first command prints a JSON inventory without writing files or contacting either service.

```sh
python thrum.py create june --image ./portrait.png --fitted --plan
```

On a host configured for Nano Banana and a paid Tripo Studio account, the following command submits the missing requests. A fresh portrait with the full fit uses **128 image outputs and two Studio jobs** before retries. See the [build guide](docs/build.md) for a manual Studio handoff, capture stages and review.

```sh
python thrum.py create june --image ./portrait.png --fitted --adapter pipeline/studio_codex.mjs --render
```

Repeat the same command after an interruption. To rebuild with complete stored observations and cloud stages disabled, run `python thrum.py create june --fitted --offline --jobs 3`. Use fewer jobs on machines with less memory. The entry point validates a private build before it updates the viewer catalog. Check `exports/june/published.json` for model hashes and `exports/june/review/review.json` for remaining visual questions. With the viewer running, open [June's portrait](http://127.0.0.1:5189/?c=june&shot=Portrait).

## Hair

Open [Ren's low knot](http://127.0.0.1:5189/?c=ren), [Ivar's short sweep](http://127.0.0.1:5189/?c=ivar) or [Mara's curly bob](http://127.0.0.1:5189/?c=mara&wind=1). A character with a published groom opens in Portrait with hair enabled. Choose **Inspect → Hair** to compare styles, individual strands, cards, wind, inertia and a shorter cut. Choose **Full detail · LOD 0** from a lighter level to inspect individual fibres.

For a new character use the portrait to drive the style. Start with a local plan.

```sh
python thrum.py create june --image ./portrait.png --fitted --hair recipe --hair-study-rgb --hair-roots --plan
```

This route adds three Nano Banana images and one Tripo Studio job to the face build. The turnaround provides the hair shape and flow. A close-cut study and a mask locate growth on the fitted head. A fresh fitted face with retexture totals 131 images and three Studio jobs before retries. Use `--hair-study` in place of `--hair-study-rgb` for eight additional depth and normal estimates. Local presets such as `--hair curls` need no dedicated hair captures. See the [hair guide](docs/hair.md) for execution, offline replay, safe edits and motion checks.

Open [Mara's ear camera](http://127.0.0.1:5189/?c=mara&shot=LeftEar&hair=1&roots=1&wind=0). Under **Inspect**, use **Roots** for all individual strand attachments. Select guides or card pins to see the sparser controls. Use **Left ear** and **Right ear** to check both profiles. Scrub the performance with wind at zero to see the roots follow the skin during expressions. See the [hair review](proof/58-hair/README.md) for before and after images and collision tests.

[Making of → Pipeline](http://127.0.0.1:5189/?c=ren&process=pipeline&stage=init) walks through the actual stages, scripts, review skills and third-party services. Open **Details** for a fresh plan. In [Groom & motion](http://127.0.0.1:5189/?c=ren&process=pipeline&stage=hair), compare the projected loose ends with **Traces**, then inspect the [tie](http://127.0.0.1:5189/?c=ren&hair=1&shot=Gather&wind=0).

With the character and study already available, run `python thrum.py hair mara --render` offline to rebuild just the groom. Use `python thrum.py hair mara --variants` for the other local styles and `python thrum.py hair mara --verify` to check the saved assets. With the viewer running, `python thrum.py hair-review mara` compares the actual groom with the portrait and registered views. Review the most divergent views before signing off.

## Inspect the characters

From the repository root, use a current Node.js installation. The tested host used Node 26 and Apple silicon. The existing models need no cloud accounts for playback.

```sh
npm ci
npm run dev -- --port 5189 --strictPort
```

Select an actor in the top bar. **Fit → Performance** shows reference and live mesh at the same pose. Choose another actor there to apply identical controls to both rigs. **Fit → Registration** shows camera and surface evidence. **Fit → Anatomy** exposes the moving mouth and jaw. **Making of** steps through the concept, generated evidence, projection coverage, skin lighting and expression wrinkles. Switch actors within a step to keep the current plate, light angle and strength when supported. Copy the browser address to reopen the same study.

Drag to orbit, scroll to zoom, or use the camera rail. Pause in **Speech** to examine the lower teeth and inner lip. Compare **Compress** and **Stretch** with the crease switch off and on. **Inspect → Albedo** swaps the head colour only. In split view the two selectors set the left and right maps and the divider moves with the pointer or arrow keys. The neck and eye materials stay fixed so a raw map may show an edge at the neck.

| Key | Action |
| --- | --- |
| Space | Play or pause |
| O | Toggle the 360° turntable. Drag to resume free orbit |
| S | Compare albedos on the same shaded geometry |
| T | Alternate the selected study and the combined result |
| W | Toggle wrinkle relief |
| L | Rotate the lighting |
| R | Show the reference image |
| P | Open Making of |
| H | Hide or restore controls |

Use `?c=orla`, `?c=ren`, `?c=ivar` or `?c=mara`, `shot=Portrait`, `Face`, `Eyes`, `Brow`, `Mouth`, `Profile` or `Rear`, `lod=0` through `2`, and `lens=110` (millimetres, 24 mm vertical gate). Named albedo values are `combined`, `original`, `direct`, `views`, `first` and `tripo`. Use `npm run build` to assemble **web/dist** for serving over HTTP from a site root. The static viewer has no API or credential dependency.

## What's in the project

| Location | Contents |
| --- | --- |
| `exports/<id>/face.glb` | Portable, animated head with a capped neck. Metres, four joints, 52 public facial morphs, fitted correctives, 12 clips and PBR textures |
| `exports/<id>/face.blend` | Editable Blender look development file with packed images, actions, lights and preview camera |
| `exports/<id>/hair/` | Optional editable Blender groom on the same head, guide data, texture atlas, projected roots and checks |
| `web/public/characters/<id>/hair/` | Root and strand buffers plus three head-local card levels with scalp triangle attachments, textures and wind targets |
| `exports/<id>/face.json` and companion PNGs | Driver data, corneal response, lip and eye atlases, strain, crease masks and blink textures |
| `templates/master.blend` | Reusable HM08 control cage with facial targets, eyes, mouth parts and deformation skeleton |
| `web/public/characters/<id>/` | Three character GLBs, viewing manifest, reference stills, alternate colour bakes and animated skin textures |
| `sources/<id>/` | Concept, capture receipts, original generated views, Tripo sculpts, landmark data and recipe. Private build inputs stay out of the web distribution |
| `exports/<id>/review/` | Reference comparisons, coverage and checks linked to specific input and asset hashes |
| `.agents/skills/thrum-face-review/` | A repeatable visual review for uncertain or contradictory evidence |
| `pipeline/`, `web/`, `scripts/` and `tests/` | MIT implementation, real-time shaders, verification tools and regression tests |
| `proof/` and `exports/checks/` | Development comparisons, acceptance images and machine-readable checks |

See the [build guide](docs/build.md), [texture experiment and integration notes](docs/faces.md), [checks](docs/verification.md) and [source and licence register](docs/provenance.md). The MIT licence covers the original implementation. CC0 asset data and generated artwork have separate terms.

## Rebuild from local captures

Use CPython 3.13, a C++17 compiler available as `c++`, and the Node dependencies above. The tested platform is macOS with Command Line Tools. The build imports Blender through the `bpy` wheel. Blender libraries are used for authoring and mesh checks. Chrome and FFmpeg are used for the optional visual tests.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python thrum.py status
python thrum.py create --manifest examples/replay.json --offline --hair recipe --jobs 2 --render --max-images 0 --max-studio-jobs 0
```

Rebuild and verify run offline after setup. A code-only checkout needs captures before it can build an example. Use the replay package or [start a new character](docs/build.md) with one image. All paid capture stages are separate from the offline build. A supplied concept, a recipe and an authenticated Studio handoff are needed for a new subject.

## Scope of this pass

The default presentation concentrates on facial animation and the complete head texture. The 3D heads are reconstructions from synthetic evidence. Hidden geometry, teeth and expression detail require artistic choices. Screen-space and geometry tests cover defined views and pose samples. They cannot establish production sign-off, perfect identity, exact physical skin or unrestricted performance on other hardware. Dynamic wrinkles, lid shading, the corneal response and soft skin lighting need the included shader logic or a port. A stock glTF player can play the baked shape and joint curves. The delivered interchange format is glTF 2.0. Hair uses bounded secondary motion and a reference-pose clothing check. Each new outfit or animation still needs visual inspection. VRM conversion and wardrobe finishing remain outside this pass.
