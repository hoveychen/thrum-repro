# Hair fit and expression review

Ivar, Mara and Ren · 16 December 2026

[Front and back](comparison.jpg) · [Both profiles](profiles.jpg) · [Expressions](expressions.jpg) · [All four styles](styles.jpg) · [Blender](blender.jpg)

![Front and back comparison of the previous and current grooms on the same three heads](comparison.jpg)

## What changed

The same solver handles all three heads. It saves the editable cut before contact, groups guides by the paths they follow, and fits a copy to the current neck and collar. Blender and the full-detail viewer share seeded per-strand colour choices. Cards use a regional tint and a root-to-tip gradient. See the [authoring guide](../../docs/hair.md) for the refit command and file formats.

- **Ivar** keeps the swept outline and visible ear openings. Silver strands break up the temple and the top of the sweep. The rear still looks denser and more uniformly combed than the source, particularly near the nape. [Four views](review/ivar/turnaround.jpg)
- **Mara** shows the clearest change. The lower curls extend over the collar and vary more in length. The rear contour follows the source more closely. The east profile still has a straighter fall and less separation between curls than the reference. [Four views](review/mara/turnaround.jpg)
- **Ren** retains the low knot, loose strands and clear ear openings. The highlight makes the direction into the knot easier to follow. The gathered region reads denser and darker than the isolated reference. [Four views](review/ren/turnaround.jpg)

The [detail views](detail.jpg) show the hairlines, crowns, temples and napes. The [root views](roots.jpg) show attachments around each ear and a mobile portrait. [Card levels](levels.jpg) keep the overall silhouette, with fewer isolated tips and less depth in the curls at distance. At portrait size the [previous and current distance meshes](distance.jpg) both show angular curls and gaps above Mara’s crown. Use level 0 strands for portraits. The Cycles portraits use the standalone heads and their own lighting. They differ in brightness from the dressed viewer.

## Measured likeness

Averages across the four registered hair-only views. Higher silhouette overlap and lower median direction error are better. Each camera contributes equally. The references also informed the solve. These measurements describe the three examples and cannot establish how an unseen hairstyle will fit.

| Character | Silhouette overlap, previous → current | Direction error, previous → current |
| --- | ---: | ---: |
| Ivar | 87.16% → 87.10% | 10.50° → 10.17° |
| Mara | 85.29% → 85.92% | 17.51° → 17.65° |
| Ren | 85.18% → 85.49% | 9.59° → 9.54° |

Mara's rear contour error at the 90th percentile fell from 12.48 to 8.75 mm. The small loss in profile direction accuracy is a tradeoff. Ivar's silhouette changed by less than a tenth of a percentage point. The viewer fits the turn camera to the groom, so framing can shift slightly with hair length. The registered views supply the quantitative comparison. [Measurements](comparison.json) and [previous review](../58-hair/review/)

## Reuse and contact

For Mara's primary curls the envelope identified 576 guides that would otherwise be cut back. The solver bent 567 and used a conservative trim for nine. It recovered 96.6% of the aggregate length at risk at this stage. Child fibres and card widths have their own final safety checks.

The [side and rear views at levels 0 and 2](collars.jpg) show the three combinations where the mesh checks found crossings during development. The [outfit test](outfit.json) checks actual neck and available collar triangles. The untouched masters can pass through an outfit. Before fitting, 332 of Mara's curl guides crossed a triangle. After fitting, all twelve cuts cleared the tested geometry, including the web strand centres and three levels of card strips at seven signed wind loads. An earlier build exposed coarse card crossings on Mara's curls and Ivar's curls and knot. Those cases now receive explicit between-sample and ribbon checks.

A [separate refit experiment](wardrobe.json) kept the neck active, omitted collar layers and then restored them. That changed 570 guides on Mara's primary cut. All 12 saved guide sets were reproduced exactly on restoration. Ren has no collar, so this also tests an unchanged control. [Envelope checks](clearance.json) include sampled Blender children. These checks cover fixed garments in bind pose. Moving shoulders and deforming clothing remain future work.

## Regression results

- The [extended audit](verified/summary.json) checks 12 grooms at 36 detail levels, 60,400 card attachments and 817,261 individual web strands. All 20,736 Reel frames and 8,132 expression and load cases passed. No tested centre line or ribbon crossed the face. Maximum measured live card pin drift was 0.0003472 mm.
- Reopened Blender scenes passed 577 frames each, including frame zero, for 210,348 render strands across the three primary grooms. Maximum measured root drift was 0.000126 mm.
- The [round trips](replay.json) compare a fresh procedural build and an unchanged-outfit refit, then import a 3 mm guide-tip edit and a saved length adjustment. The knot's section, wrap and coil diagrams survive refitting. They can also be regenerated offline after removing the old viewer directory.
- All 18 face geometry reports across the three levels matched the previous reports byte for byte. They cover skin, lip margins, bite, occlusion, jaw and eyes. The three portrait GLBs and all nine character GLBs stayed unchanged. The fresh matched renders reproduce every earlier inspection note with no new findings. See [the face comparison](comparison.json).
- The offline suite passed 146 Python and 36 JavaScript tests. The production viewer built successfully. The bundler still warns about the size of the main JavaScript chunk.

To verify the saved motion evidence against the local assets, run the following from the project root.

```sh
python thrum.py hair ivar mara ren --verify
python scripts/hair_audit.py ivar mara ren --all-reels --collect --out proof/61-hair-grooms/verified
python scripts/hair_outfit.py ivar mara ren --variants
```


- [Ivar matched face renders](faces/ivar/matched/ba1ca37dbe500ed3fb59427fd597d4f3573485065463286f63db4968e9ad9e7e/front/ivar-face-comparison.jpg) · [17 prior inspection notes](faces/ivar/review.json)
- [Mara matched face renders](faces/mara/matched/a1f544c226bb69833d9fbfd99998797c966d8adbf5b08d1eeaf172801f0d8522/front/mara-face-comparison.jpg) · [6 prior inspection notes](faces/mara/review.json)
- [Ren matched face renders](faces/ren/matched/bc652556c1255424db0df6fbc6cbb0b8b5c86e021cbe0146f911e23c694c1a80/front/ren-face-comparison.jpg) · [7 prior inspection notes](faces/ren/review.json)
