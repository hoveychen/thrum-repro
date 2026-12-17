---
name: thrum-hair-review
description: Review Thrum hair turnarounds, scalp masks and moving grooms. Use when deciding whether a hairline, part, ear fit or clipping report calls for a new observation, a grooming change or a renderer fix.
---

# Thrum hair review

Start with the intended style, subject ID and available evidence. Work from the project root and replace `ID` with that subject. Use the [hair guide](../../../docs/hair.md) for builds, controls and test scope.

## Identify the evidence

- Inspect `sources/ID/hair.json` when present and `exports/ID/hair/hair.json` for the effective recipe. The primary style can differ from the body recipe. Alternate styles live in `hair-styles/STYLE` and may omit the original hairstyle's scan.
- Run `.venv/bin/python thrum.py hair ID --verify` for a completed groom. A stale head, changed file or loose root needs a compatible build. Preserve artist edits outside the generated directories before a rebuild. A review alone needs no paid calls, publication or edits.
- With the local viewer running, use `.venv/bin/python thrum.py hair-review ID`. Start with `.cache/hair-review/ID/actor.jpg`. Use `turnaround.jpg` and `review.json` when the character has a registered hair study. Check that the input hashes match the subject and that the same camera and detail level are used. Inspect the views listed under `inspectFirst`, then check the other views too. For a preset with no measured views, compare the concept and groom directly.
- In **Making of → Hair**, compare the original concept with the front, profiles and back of the isolated hair. Check the side of the part, temple recession, tucked locks, nape and overall volume. Compare the reconstructed shape with at least two available views. A merged clump in the scan can still give a usable silhouette. Treat normal and depth images as weak orientation hints in low contrast. Keep metric placement tied to the fitted mesh. A close silhouette match can still hide a reversed part, tangled highlights, missing flyaways or wrong curl size.
- Read the portrait scope before comparing numbers. Without a concept mask, a contrast estimate covers only the crown and temples. In `difference.jpg` teal marks missing hair, coral marks excess and dim areas fall outside the measurement. Check the visible ends in the actual photos. Never compare two mask scores with different scopes as a ranking. These are fitted references, so agreement alone cannot establish generalisation.

## Diagnose the visible defect

1. Use **Left ear**, **Right ear** and **Crown** with wind at zero. Compare **Roots**, **Guides**, **Pins**, **Cards** and **Groom** in Making of from the same camera. Use full detail for the individual strands. Yellow on the ear study outlines the proposed growth area. Red fill marks overlap with excluded ear geometry. Cyan shows the individual strand roots. In the live view gold marks the sparser editable guides and blue marks the card pins. On lower levels only card pins are available. A red patch alone does not establish a misplaced root. Follow the actual strand from its attachment.
2. Compare the hairline, part and nape from above and in profile. Use **Temple** and **Nape**. For a detected gather, inspect **Tie** and the wrap and turn studies where available. Switch **Traces** on to isolate the measured loose ends, then off to judge density, length and colour. A lock passing in front of an ear can be intentional. Check from the reverse side for a path entering skin. Compare the bare head if a line persists. A defect isolated to one lighting angle, detail level or layer may come from shadows, root shading, card width or fibre interpolation.
3. Play the Reel with the intended cut and style. Check both wind directions and a head turn, blink and open jaw. Inspect a frame on each side of a possible crossing. Use the closest level for fine fibres and check lower levels at their intended distance. For a Blender delivery compare the saved scene. State which surfaces and frames you could check. Separate a brief in-viewer inspection from a replay verified against every recorded frame. Do not waive a failed geometry check or assume an accepted face review covers hair.
4. Read `exports/ID/checks/hair/ID/` or the specified verification directory. Use the [extended checks](../../../docs/hair.md#run-the-extended-review) when investigating movement. A near miss against a radial estimate can be a hollow at the nape. Consult actual triangle contacts and the saved file hashes. Rendered width, new clothing and untested actions can still reveal problems. A good still cannot waive a measured crossing.

## Report the decision

Name the subject, style, detail level, camera, frame or wind setting and link the paired images or report. Describe the visible difference, remaining uncertainty and the smallest supported action. Check the view order and crop for a source mismatch, the growth area for a root error, the projected guides for a flow error and the rendering layers for a lighting defect. Retain consistent evidence. Recommend replacing a particular study if it disagrees with the other views. Escalate ambiguous coverage or an unresolved art choice. If several heads fail in the same way, reproduce it in the shared guide, binding or shading code before suggesting a character-specific edit.

Keep the observation and the repair separate. Use the existing authorization boundary for any paid retry. Preserve the source and compare a candidate with the same cameras before promotion. Report open defects even when every automated check passes.
