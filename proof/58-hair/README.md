# Hair review

Use the fitted route for a new character, then review the result against the concept and an independent camera or pose. The three examples are development references. Replaying them with fresh IDs tests the workflow, and cannot predict acceptance on a fourth hairstyle.

[Open Ren](http://127.0.0.1:5189/?c=ren&hair=1&shot=Portrait) · [Watch the three heads turn](turntable/orbit.mp4) · [Follow the build](http://127.0.0.1:5189/?c=ren&process=pipeline&stage=init) · [Read the authoring guide](../../docs/hair.md)

![Concepts on the left, early grooms in the middle and published grooms on the right. The eyes set the scale and roll.](review/comparison.jpg)

## Inspect the three looks

Each row links to the current in-character views, the isolated source comparison and a local report. Silhouette is the mean intersection over union of the four isolated views. Flow error is the average of their median unsigned direction errors. These measurements describe the fit to observations used by the solver. A tight-looking bun can score well despite missing loose locks.

| Character | Guides | Individual strands | Silhouette | Flow error | Check first |
| --- | ---: | ---: | ---: | ---: | --- |
| [Ren](review/ren/actor.jpg) | 3,250 | 66,892 | 85.2% | 9.6° | Check both [profiles](review/ren/turnaround.jpg), the [temple](viewer/ren-temple.png) and the [wrap](viewer/ren-tie.png). The bun is rounder and tighter than the reference. [Report](review/ren/review.json) |
| [Mara](review/mara/actor.jpg) | 3,300 | 64,547 | 85.3% | 17.5° | The [reverse profile](review/mara/turnaround.jpg) has the largest contour and direction errors. The ends lose some curl definition. [Report](review/mara/review.json) |
| [Ivar](review/ivar/actor.jpg) | 3,400 | 78,909 | 87.2% | 10.5° | Compare the [lift and flow](review/ivar/turnaround.jpg) above the forehead and the colour at the temples. [Report](review/ivar/review.json) |

[Blender portraits](portraits.jpg) · [Actual measured ends](viewer/ren-traces.png) · [Blender guide edit and trim](replay.json) · [Review skill](../../.agents/skills/thrum-hair-review/SKILL.md)

## Roots, contact and motion

The [complete audit](verified/summary.json) checked all four hairstyles on each of the three characters at three detail levels. Across the 36 combinations, the replay covered 20,736 frames and the expression tests covered 8,132 pose and wind combinations. No tested hair path crossed the head or ears. The audit verified the saved evidence against the published assets after the short-crop playback was resumed. The figures below describe the three main looks in more detail.

[Both sides of the head](ear-fit/roots.jpg) show the proposed mask boundary in yellow. Red patches mark a proposal overlapping an ear. Cyan dots mark child strand attachments. The [guide comparison](ear-fit/guides.jpg) uses the smaller population that artists edit. Compare the [ear camera](ear-fit/compare.jpg) and [reverse angle](ear-fit/reverse.jpg) before and after the fit. The rows are Mara, Ren and Ivar.

- The [root audit](ear-fit/roots.json) found no child attachments on ears. Minimum estimated strand root margins were 5.14 mm on Mara, 5.21 mm on Ren and 5.70 mm on Ivar. The [browser checks](verified/viewer-pins.json) compare bindings with the deformed face through the four styles and three levels per character.
- The [neutral check](verified/intersections.json) covered seven wind settings and bounded 13,462,272 cubic spans across the three main grooms over the full signed interval. No span was flagged. [Selected expressions](verified/animation.json) covered 2,348 pose and load combinations. [Full Reel playback](verified/playback.json) covered 5,184 frames across the three main styles and three detail levels. No tested pose had a head or ear crossing.
- The actual Blender scene was reopened and evaluated at frames 0 through 576 on [Ren](verified/blender-ren.json), [Mara](verified/blender-mara.json) and [Ivar](verified/blender-ivar.json). There were no crossings in those 1,731 evaluations. The [edit test](replay.json) also moved one guide tip by 3 mm and reapplied a 74% length setting.
- The checks exclude the first 0.01 mm of intentional scalp contact. Individual strand tests use centre lines. Rendered width, hair against hair, cloth motion, new outfits and arbitrary combined controls still need review in the intended scene.

## What a new character needs

Start with the [request plan](new-character-plan.json) and [creation instructions](../../docs/hair.md#start-a-new-character). The RGB route adds a Nano Banana hair sheet and one Tripo Studio volume. Adding fitted growth studies costs two further Nano Banana outputs. The example plan totals 131 images and three Studio jobs for a fitted face including its hair, before retries. The plan itself is local.

1. Inspect the part, face opening, profile directions and framing in the [turnaround](pipeline/viewer/ren-hair-views.jpg) before requesting the [volume](pipeline/viewer/ren-hair-volume.jpg). Reject fused faces, mirrored parts and clipped tips.
2. Check the [fitted mask](pipeline/viewer/ivar-hair-roots.jpg) against the head, especially behind each ear. A fitted growth study is specific to the mesh and cameras. An optional frontal concept mask provides separate evidence for light hair.
3. Review the [guide solve](pipeline/viewer/ren-hair.jpg) and [publish step](pipeline/viewer/ren-publish.jpg). The live guide describes the scripts, the agent's review decisions and each provider handoff. [Walkthrough validation](pipeline/viewer/guide.json) covers the three published builds.

### How much the extra maps helped

The [Ren](scan/ablation/ren/turnaround.jpg), [Mara](scan/ablation/mara/turnaround.jpg) and [Ivar](scan/ablation/ivar/turnaround.jpg) comparisons use identical RGB observations, head, geometry, scalp attachments and cameras. The second solve adds estimated depth and normals to the direction field. The captures use a fixed comparison camera. Small differences from the table above are expected because the review camera allows extra space for long hair.

Across 12 views, those eight additional outputs per character improved mean silhouette overlap by 0.18 percentage points and reduced average median flow error by 0.14°. Start with RGB. Request maps when a particular direction is ambiguous. The [alignment test](reference/mara/alignment.json) shows that small median edge errors can coexist with larger local offsets. The generated images do not establish metric depth.

The paired tests verify equal root bindings and compare the resulting strand buffers against the published assets. See the [Ren](scan/ablation/ren/field.json), [Mara](scan/ablation/mara/field.json) and [Ivar](scan/ablation/ivar/field.json) measurements.

### What transferred without the saved settings

The [stock Ren run](pipeline/stock-ren.json) and [RGB-only run](pipeline/stock-rgb.json) completed 14 stages using a new ID, a default recipe and no previous guides. The [RGB-only result](stock/rgb/portrait1/actor.jpg) found the low bun from the reference. [Mara and Ivar](pipeline/stock-mara-ivar.json) also completed end to end without existing hair settings. Their stock heads differed from the original fitted meshes, so the tests omitted those head-specific growth studies. All four builds requested visual review.

These runs exposed a pigment error on silver hair. The original contrast sample missed light strands. A [separate comparison](stock/colour/registered.jpg) on exactly the same fresh Ivar head shows the subsequent four-view estimate. It recovered a silver population and looks brighter than the concept. The previous stock runs record the earlier colour policy. The three published grooms retain their reviewed colours. Use the [colour guidance](../../docs/hair.md#check-the-pigment) when evaluating similar inputs.

Use [the repeatable checks](../../docs/verification.md) to review future characters. Earlier trial folders capture intermediate work. Use the linked comparisons and verify their hashes against the current release before relying on them.

## Local release

The [packaged viewer](../../exports/hair-release/thrum-viewer.zip) passed the [offline browser test](viewer-archive.json) with all three characters and no external requests. Extract it and follow `START.md`. The archive is about 1 GiB. The [authoring files](../../exports/hair-release/thrum-faces.zip) and [pipeline tools](../../exports/hair-release/thrum-tools.zip) are separate. The tools include the colour estimator and both review skills. These bundles remain local.

### Scope of reproducibility

The [full offline rebuild](archive-replay27.json) completed for all three heads. Its strict byte comparison **failed**. Of 63 hair files, all 60 guides, textures, study plates, strand buffers, root buffers and level meshes matched. The remaining three files are the manifests that identify the exact head files. The archive was cut before the final automatic colour update. The published examples have explicit pigments.

Ten of the twelve head GLBs had different hashes. A [comparison of every buffer](replay-heads.json) against independently rebuilt files with those exact hashes located all changes in tongue morph positions, normals and their accessor bounds. The greatest position change was 0.47 mm. All other buffers, including scalp, ear and animation data, matched. The six changed metadata files contain updated asset or evidence hashes. The [expression work](../59-expression-blends/README.md) records the tongue changes. The published heads were left intact.

A [second isolated solve](replay-bindings.json) used the final hair code with the exact rebuilt heads. All 60 groom files matched again. The only changes in all three manifests were `heads` and `lod0`. Both sets of references matched the hashes of their own head files.

Keep a groom with its corresponding head and manifest. If the character rig changes, rebuild the groom with that head, rerun verification and distribute the matched set. The strict comparison remains useful for identifying changes to the complete character.
