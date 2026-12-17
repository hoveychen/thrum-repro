# Source and licence register

Original review on 15 December 2026. Fourth character added 16 December 2026. Preserve the source receipts and a record of the subscription in effect when each Studio job was submitted. This register documents the origin of the assets. It does not certify exclusivity, copyrightability or clearance of likenesses and third-party rights.

## Software and reusable assets

| Component | Origin and licence | How it is used |
| --- | --- | --- |
| Thrum | [MIT](../LICENSE) | Original orchestrator, template fitting and material code, viewer, tests, scripts, shaders and native projection code |
| HM08 template data | [MPFB2, pinned revision, licence section C](https://github.com/makehumancommunity/mpfb2/blob/0bf1118c5918b60c6f86c7ad7f05fa3cf1012613/LICENSE.md), [CC0 1.0 text](../templates/LICENSE.ASSETS.md) | Base geometry, macro targets, template rig, weights, helper data and attachment points. The MakeHuman files named `rig.mixamo.json` and `weights.mixamo.json` describe a compatible bone layout. No downloaded Adobe character or animation is included |
| Face deformation data | [MakeHuman faceunits01 asset pack](https://static.makehumancommunity.org/assets/assetpacks/faceunits01.html), [asset pack licences](https://static.makehumancommunity.org/assets/assetpacks.html) | CC0 face unit deltas by Mika Suominen, retained under `templates/targets/faceunits`. The 52 input names follow the ARKit convention |
| System assets | [MakeHuman system assets](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html), [licence explanation](https://static.makehumancommunity.org/about/license.html) | CC0 attachments for the source cage and body studies, including mouth geometry, hands and garments. The two fitted dental arches and irises use local procedural geometry and generated study images |
| Three.js | [MIT](https://github.com/mrdoob/three.js/blob/r184/LICENSE) | Runtime renderer, glTF loading, orbit and decoding helpers. The browser build carries the distribution notice |
| Vite and validator | [Vite MIT](https://github.com/vitejs/vite/blob/main/LICENSE.md), [Khronos validator Apache 2.0](https://github.com/KhronosGroup/glTF-Validator/blob/main/LICENSE) | Development server, bundling and offline format checks. Exact package versions and integrity records are in `package-lock.json` |

The MPFB add-on code and its interface are separate from the CC0 asset data. This project imports the data directly. The editable master is reconstructed from that data by `pipeline/blender_master.py`. The reusable master asset is provided under [CC0 1.0](../templates/LICENSE.ASSETS.md). The licences of Blender, authoring dependencies and service implementations remain with their respective projects.

The downloaded MakeHuman archive SHA-256 digests are recorded below. Only the required asset subset is retained in the templates directory.

| Archive | SHA-256 |
| --- | --- |
| MakeHuman system assets | `b542127a8e25547c7c29c19f2d1d2adb9a664c80396ecd694095dbc8028a0107` |
| faceunits01 | `d113107bd7eb59f3af4df6fc0ec29bfcc593f496d0b336aec14f086a80ce7146` |

## Generated artwork

Orla's selected fictional portrait was created from text with OpenAI ImageGen and imported as the original concept. The text-only comparison sheet and a separate guided 30° study are outside the build. Her 34 Nano Banana outputs include 13 foundation images, one portrait hair mask, six colour views, five normal fields and nine isolated hair studies. Tripo Studio supplied the head, retexture and hair volume. The UV projection, pigment transfer, growth area and groom are local computations. Her motion estimates use the aggregate of neutral-relative observations from Ivar, Mara and Ren. A replay includes the aggregate in `templates/motion-prior.json`. No additional identities, scalp images or expression photographs are implied by that file.

For Ivar, Mara and Ren, Nano Banana 3 produced an isolated 4K hair sheet and eight dense images per subject. Four tiles from each sheet supplied a separate Tripo Studio reconstruction. A further two 4K outputs per subject estimate the growth boundary. The first uses a locally rendered four-camera sheet and the original concept to infer a close cut. The second segments that generated sheet. The editable strands, texture atlas, card levels, root shading and wind animation are built locally. The replay archive includes the required hair images and sanitized Studio evidence. The viewer receives derived accessories, downsampled review sheets and public stage metadata. Keep the original observations, private job identifiers, transfer URLs and credentials out of the viewer. For subsequent characters the optional RGB route uses the turnaround directly and omits the eight generated dense images. Hair curves and animation remain local in both routes.

The first three fictional briefs are in `pipeline/banana.py`. Their concept images and related captures were produced with Nano Banana 3 through the configured Gemini API. The [Gemini API additional terms, Use of Generated Content](https://ai.google.dev/gemini-api/terms#use-generated) explain Google's position on generated content and the user's responsibilities. Outputs can be similar across users. A project's use of a private image or likeness requires permission for the chosen service and the resulting work.

The three original multiview heads and their three detailed retextures were produced through the connected personal Tripo Studio account. The account holder confirmed an active paid Studio plan. [Tripo terms, section 5.2.2](https://www.tripo3d.ai/terms) grant paid content commercial use rights subject to the applicable terms and third-party rights. The generating account and the status of each job at creation matter. A later upgrade does not automatically change the status of an earlier free output. The account confirmation is the evidence available here. The project did not independently audit billing.

The MIT and CC0 notices do not relicense individual character images, captures, Tripo sculpts, baked portraits or performances assembled with that artwork. Keep those under the account holder's applicable rights. The source and face packages are separated for that reason. The local receipts for each image record inputs, prompts, model IDs and digests. Studio receipts in the workspace retain task and export history. Portable replay packages omit account references.

## Build-only tools

* The landmark pass uses the [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) to measure reference points. [Project maintainer clarification on the model licence](https://github.com/google-ai-edge/mediapipe-samples/issues/407) covers the Google-hosted task weights. `pipeline/landmarks.py` verifies the model digest. The exported character and playback code contain no detector weights.
* [Blender](https://www.blender.org/about/license/) is used through its separately installed Python distribution for mesh work, editable files, BVH checks and Cycles previews. The glTF writer and web runtime are standalone. No Blender executable is shipped in the kits.
* The Python packages in `requirements.txt`, local C++ toolchain, Chrome and optional FFmpeg installation are build or review tools. Their binaries are excluded from the downloadable kits. No non-commercial research checkpoint, MetaHuman rig, restricted base mesh or proprietary engine runtime was used.

Use the [runtime notices](../web/public/THIRD_PARTY.txt) when distributing the viewer. Keep the implementation licence in source distributions. Check the terms applicable to each new input and service account before commercial release.
