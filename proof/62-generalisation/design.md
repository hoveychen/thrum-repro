# Comparison design

Starting point saved before any solver or renderer changes on 17 December 2026. A local copy of the code, templates, originals, published builds and previous evidence is under `.cache/frozen-62/`. The digest list covers that snapshot. Keep historical proof 60 and 61 unchanged. Use the same input pixels, camera, lights, pose controls and frame times on both sides. A full rig and a first sculpt are different comparisons.

Use Arun, Ivar, Orla and Mara for development. Arun informed the original beard prototype. The original three fitted heads contributed to the motion prior. Keep that prior fixed. Reserve Ren from tuning in this pass. Her prior results are known. Compare her after design choices are fixed. Reserve ±37° and ±68° views of the rebuilt heads, mixed motion with a head turn and a changing speech blend, and a second collection of synthetic textures with independent seeds and lighting for final evaluation. Do not select settings on these checks. If a failure requires further development, label that evidence accordingly.

Compare the casting image, the neutral observation and the fitted face separately. A measured improvement against a training view is a fit check. A missing reference is unavailable. Neither implies likeness on another person. Report earlier defects, suspected regressions and coverage gaps even when geometric checks pass. No individual override, source change or new paid portrait is part of this test.

## Changes to the split during development

The first rerun exposed a nostril fold on Ren. Her motion and both sides of her chin were used to reproduce and correct failures. Treat her as a regression case for those changes. The original three performances contributed to the motion prior and cannot establish independent predictive accuracy.

The first 80 new synthetic images (seed 20261217) exposed a false positive on a highlight and a drop in precision around the edges of dense growth. They became development data. The additional 75 glare and stubble draws used during diagnosis are development data too. Reserve nine draws per class using seed 920371 for the final test. These are fresh lighting, sampling scales and stroke positions in existing families. They provide no information about new human identities. Run both versions with the same input digests, the original 0.14 mask cutoff and the same lip guard. Report false attachments, region precision and recall and actual root placement separately.

The requested profile and near-front views, playful smile and new scalp comparisons are development views. Retain the oblique angles and mixed turn described above for the final round. The check on the repeated build uses saved inputs with every paid quota set to zero.
