# Generalise character creation and add facial hair

Use Arun, our fifth character, to find and fix assumptions in Thrum’s character creation scripts. We want to generate convincing, distinct, animated people in bulk from a chosen portrait and a standard recipe. Implement the improvements in the shared pipeline so rerunning an older character benefits from them and a sixth person can use the same process without new code.

## What should transfer

Start from the [four-character checkpoint](../proof/60-photographic/README.md) and [Arun’s first study](../proof/61-beard/README.md). Preserve an unchanged baseline before tuning. Use Arun’s chosen portrait for likeness. Check where his appearance first drifts through capture, fitting, materials and animation. Look beyond the beard, especially at the shape of the face, skin detail, hair silhouette, lips, mouth corners and visible teeth. Fix the earliest shared cause you can demonstrate.

Drive decisions from observable features and the quality of the available evidence. Avoid character IDs, demographic shortcuts, per-person constants and hand-edited assets. A shared threshold chosen to fit one face can still overfit. Demonstrate why each meaningful change should transfer, including a case where it should leave the result alone. Preserve the differences between people, distinguish measured and inferred poses, and keep the existing publication checks intact.

## Facial hair

Make facial hair part of the ordinary creation and replay process. The current [detector](../pipeline/beard.py) and [viewer layer](../web/beard.js) cover a short dark beard on the first sculpt. Arun’s side views show stretching under the jaw and weak coverage near the ears. Root attachment has been tested on individual controls. What happens to the hairs between those poses is still open.

Aim for believable transitions between skin, stubble, moustache, beard and sideburns. Keep the lip edges and corners readable through speech, smiling and jaw movement. Check the actual hairs for clipping, sliding and flicker in motion. Preserve Ivar’s lighter stubble and avoid introducing strands on clean-shaven faces. Exercise partial growth, lighter hair and misleading shadows with controlled test cases where the cast lacks examples. Explain what each viewer detail level, portable GLB and Blender actually supports.

## Evidence and stopping point

Use the [batch workflow](photographic.md) to rebuild the original four from saved inputs and take Arun through the normal showcase checks when his captures are available. Compare the same cameras, lighting and motion before and after. Keep some views or cases outside tuning and identify them in the results. Arun has already informed the beard prototype, so a good result on him alone cannot establish generalisation. Check repeatability and add automated regression tests for the failures you find.

Save a new comparison under `proof/` with matched renders, a short motion review, per-character results, commands and actual check outputs. Keep the previous evidence intact. Flag regressions even when averages improve. Show how to run the process on a new portrait. Publish only validated builds.

Arun’s compact capture was approved for 34 image outputs and three Studio jobs before retries. Google paused it at the project spending limit after ten images and one sculpt. Check the current plan in the [capture checkpoint](../proof/61-beard/README.md) and reuse completed work. Resume only the approved remainder when capacity permits. Leave billing settings and Orla’s separate upgrade alone. If a provider remains blocked, finish the independent offline work, preserve the last validated cast and record the precise remaining step. Keep partial previews clearly labelled.
