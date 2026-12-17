# Four-character checkpoint

[Open the camera comparison](index.html) · [Watch the cast](cast-reel/reel.mp4) · [Orla speaking](performance/orla-reel.mp4) · [Orla turning](turn/orla-orbit.mp4)

Start at [Mara’s profile](index.html#c=mara&view=Mouth&pose=full&angle=90&layout=Study). Compare the smile, jaw and vowels from both sides. The earlier capture in this viewer predates the shared fixes. The [original report](../54-anatomy/lining.jpg) that prompted the corner investigation is older still. The poses in the comparison use fixed camera coordinates and lighting. Study images are available only for captured observations.

## What changed on rerun

The camera, skin projection and iris fit preserve more of the selected portrait. [Compare the face at matching pupil scale](likeness/aligned.jpg). The hair renderer keeps the ribbon layer under the fine strands. The groom solver redistributes unsupported locks and steers them with the original photo. The measured locks and roots stay pinned. The face solver registers the teeth and rolls the lip back towards the cheek. The moving inner cheek closes the side opening during jaw, smile and speech motion.

| Subject | Earlier flagged corner views by level | Rebuilt | High-detail gap error in model mm, earlier → rebuilt | Evidence for gap |
| --- | --- | --- | --- | --- |
| Mara | 34 / 32 / 32 | 0 / 0 / 0 | 0.824 → 0.380 | Lateral masks |
| Ivar | 0 / 0 / 0 | 0 / 0 / 0 | 1.234 → 0.871 | Lateral masks |
| Ren | 1 / 1 / 1 | 0 / 0 / 0 | 0.961 → 0.643 | Lateral masks |
| Orla | 0 / 0 / 0 | 0 / 0 / 0 | 1.207 → 0.629 | Shared estimate |

Each level has 3,864 angle and pose checks. Counts refer to disconnected holes revealing the background. The gap number is the mean absolute deviation of the opening sampled inward from the corner on the registered side. The reverse side uses a reflected target. The tests also check the return of the near lip, backing at the end of the opening, continuous surface contacts and 93 speech paths. They cannot rule out odd creases between sampled poses. The release excludes stronger corrections that introduced contact.

The [dental comparison](corners/teeth.json) measures overlap with the original stretch masks. Orla's upper and lower teeth improve from 0.779 and 0.126 to 0.832 and 0.610. Lower tooth overlap drops slightly on Mara (0.799 to 0.786) and Ren (0.705 to 0.678). Keep these as regression cases. Orla's full smile and spoken vowels are inferred, with sparse lip evidence. Her four actual poses are neutral, blink, stretch and compression. Review flags remain in each export. Retain the current observations for the compact build.

At full detail, wind 0.42, 160 mm lens, the left and right side regions in the frontal hair test transmit 0.67% and 0.29% of the background on Orla, down from 9.53% and 16.08%. Mara changes from 9.63% and 11.13% to 0.15% and 0.23%. The [edge comparison](hair/edges.json) documents where the portrait measuring method lacks support. Orla's [turnaround](hair/turnaround.jpg) still has softer, less distinct waves at the back. [Playback](hair/playback.json), [forward](hair/forward.json) and [reverse](hair/reverse.json) cover 576 frames per level at the three wind settings.

## Scope and reproduction

[Rebuild instructions](../../docs/verification.md) · [Batch capture](../../docs/photographic.md) · [Depth and normals](fields/comparison.jpg) · [Corner evidence](corners/checkpoint.json)

The extra 30° study stayed outside the fit. Across the compact replays and Orla, outline error in model mm changed from 2.83 to 2.61 on Ivar, 1.32 to 0.92 on Mara, 1.31 to 1.27 on Ren and 1.30 to 1.16 on Orla. These are guided views used in development. They cannot establish accuracy on new faces. Orla's full capture and fitted scalp observations remain deferred.

Run the following command against the matching published meshes. It compares the hashes, checks all levels against the archived evidence and rejects incomplete or failed releases.

```sh
python scripts/cast_checkpoint.py orla mara ivar ren --dir proof/60-photographic/corners
```

The live assets and these comparisons form this checkpoint. Earlier distribution archives and historical experiments are separate.
