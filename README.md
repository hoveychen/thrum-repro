# thrum-repro

从一张正面肖像，做出能实时渲染、能做表情和说话的 3D 人头。

这是 [ryannel/thrum-characters](https://github.com/ryannel/thrum-characters)（MIT）的复现：流程沿用上游，把它依赖的付费服务换成了 gpt-image、Pixal3D 和几个开源视觉模型，并做出了一个完整角色 `vese`。肖像是 AI 生成的虚构人物。

*English: a reproduction of ryannel/thrum-characters that turns one portrait into an animated real-time 3D head, using substitute services. The upstream English README is at the bottom of this page.*

## 成品预览

| 输入：一张肖像 | 输出：表情 | 输出：说话 |
|:---:|:---:|:---:|
| <img src="repro/img/preview-portrait.jpg" width="260" alt="输入肖像"> | <img src="repro/img/preview-reel.webp" width="260" alt="带头发的 vese 依次做微笑、皱眉、说话、大笑等表情"> | <img src="repro/img/preview-speech.webp" width="260" alt="带头发的 vese 在说话"> |

![中性、微笑、皱眉、说话、闭眼皱脸、大笑](repro/img/preview-expressions.jpg)

高清视频：[表情](https://github.com/hoveychen/thrum-repro/releases/download/vese-v1/vese-hair-reel.mp4) · [说话](https://github.com/hoveychen/thrum-repro/releases/download/vese-v1/vese-hair-speech.mp4)。以上都是查看器的实时渲染画面。

## 你想做什么？

| 目的 | 需要 | 看哪里 |
|---|---|---|
| 在浏览器里看成品、玩表情 | Node.js | [用法一](#用法一在浏览器里看成品) |
| 把人头放进自己的引擎或 Blender | 只要下载文件 | [用法二](#用法二把模型拿去用) |
| 用自己的肖像做一个新角色 | Python 3.13、生图服务、NVIDIA GPU，以及不少耐心 | [用法三](#用法三用自己的肖像做新角色) |
| 了解效果、缺陷和踩过的坑 | 无 | [repro/](repro/README.md) |

## 用法一：在浏览器里看成品

```sh
git clone https://github.com/hoveychen/thrum-repro.git
cd thrum-repro
npm ci

# 下载并解压角色资源（约 190 MB）
curl -LO https://github.com/hoveychen/thrum-repro/releases/download/vese-v1/vese-viewer.zip
unzip vese-viewer.zip -d web/public/characters

npm run dev -- --port 5189 --strictPort
```

打开 <http://127.0.0.1:5189/?c=vese&shot=Portrait&hair=1>。

![浏览器查看器里的 vese](repro/img/viewer.jpg)

- 右侧 **Motion**：播放微笑、大笑、惊讶、说话等动画。
- 右侧 **ARKit**：逐个拖动 52 个表情控制。
- 底部按钮切换机位；拖动旋转，滚轮缩放，按 `H` 隐藏面板。
- **Hair** 开关头发，**Lighting** 换灯光。

不需要账号，也不需要 Python。页面打开后没有角色，多半是资源没解压到位：应当存在 `web/public/characters/catalog.json`。

## 用法二：把模型拿去用

从 [Releases](https://github.com/hoveychen/thrum-repro/releases) 的 `vese-v1` 下载：

| 文件 | 用途 |
|---|---|
| `face.glb` | 光头。标准 glTF 2.0，不依赖扩展，可导入支持 morph target 的引擎或工具 |
| `face.blend` | 光头的 Blender 工程（用 Blender 5.3 保存） |
| `hair.blend` | 带头发的 Blender 工程 |
| `vese-viewer.zip` | 查看器资源；头发网格是里面的 `vese/hair/lod0.glb` 到 `lod2.glb` |

`face.glb` 里有：

- **表情控制**：morph target 使用 ARKit 命名，例如 `jawOpen`、`mouthSmileLeft`、`eyeBlinkRight`。脸、牙、舌、睫毛是分开的网格，**同名控制要在所有网格上一起设置**，否则张嘴时牙齿不会跟着动。名字以 `__` 开头的是修正形状，由查看器的代码驱动。
- **动画**：12 段，`Idle`、`Blink`、`Smile`、`Frown`、`Speech`、`Compress`、`Stretch`、`Soft`、`Laugh`、`Surprise`、`Pucker`、`Reel`。

直接导入后的观感会比查看器差一些：动态皱纹、皮肤光照、眼球反光和发丝运动是查看器用着色器和代码实现的，不在 GLB 里。要移植请看 [docs/faces.md](docs/faces.md)。

## 用法三：用自己的肖像做新角色

**先了解代价**：一个角色要约 128 张图（生图加深度、法线、分割），外加一次 3D 重建。这套替代方案是半自动的，出图和重建要你自己完成再放回来。只想要全自动，请用上游的付费服务，见下方上游 README。

肖像要求：正面、中性表情、嘴闭合、双耳和眉毛可见，并且你有权使用。

### 1. 安装

在 Apple 芯片的 Mac 上测过。需要 CPython 3.13、Node.js 和 C++17 编译器。

```sh
npm ci
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt   # 含 Blender，体积较大
```

### 2. 先看清单，不产生任何请求

```sh
python thrum.py create june --image ./portrait.png --fitted --skip-retexture --plan
```

`june` 是角色 ID，自己取，小写字母开头。

### 3. 反复执行「运行 → 出图 → 放回」

```sh
# 运行。缺图时会把请求排进队列，然后报 BridgePending 退出。这是正常的，不是故障
python thrum.py create june --image ./portrait.png --fitted --skip-retexture

# 查看排队的请求：每条有 prompt、参考图路径、像素尺寸和目标路径 dest
python pipeline/banana.py pending --subject june

# 用任意生图工具按 prompt 和参考图出图，再放回去
python pipeline/banana.py fulfil sources/june/front.png ./my-front.png --source my-tool
```

放回后重新运行第一条命令，它会接着往下走，已有的图不会重做。尺寸和请求不一致时会自动缩放。

`pending` 里 `kind` 是 `perception` 的请求（深度、法线、分割），可以这样处理：

- **有 GPU 主机**：运行 `THRUM_GPU_HOST=<ssh 名> python scripts/fleet_perception.py --subject june`，会自动跑完并放回。需要先在那台机器上准备 `/root/thrum-perception/.venv` 和模型权重，路径和模型名见 [`scripts/fleet_perception_remote.py`](scripts/fleet_perception_remote.py) 开头。
- **口腔、牙齿的分割图**：上面的脚本会跳过，要用生图工具按 prompt 画，放回时加 `--raw-png`。

如果你有 Gemini API key，可以设 `THRUM_IMAGE_PROVIDER=gemini` 和 `GEMINI_API_KEY`，图片会自动生成（付费），不用手工循环。

### 4. 做 3D 重建

基础图齐了以后，流程会停下来等 `sources/june/target.glb`。用 Tripo Studio 做，或者用 [Pixal3D](repro/pixal3d/)：

```sh
# 本机：准备四视图
python repro/pixal3d/prep.py sources/june ./views --four

# GPU 主机（实测显存峰值约 26 GB）：先设好 PIXAL3D_REPO、PIXAL3D_WEIGHTS、
# PIXAL3D_DINOV3、PIXAL3D_TORCH_HOME 四个路径。参数必须是绝对路径
python run_mv.py /path/to/views /path/to/raw.glb

# 本机：转成流程要求的朝向和格式（另需 pip install trimesh）
python repro/pixal3d/convert_v2.py raw.glb sources/june/target.glb
```

然后回到第 3 步继续，直到 `python thrum.py status june` 里没有必需的缺项。

### 5. 构建和查看

图齐以后，构建全程在本地，不联网。同类角色在 24 GB 内存的 Mac 上用了约 11 到 16 分钟。

```sh
python thrum.py rebuild june
npm run dev -- --port 5189 --strictPort    # 打开 http://127.0.0.1:5189/?c=june&shot=Portrait
```

成品在 `exports/june/face.glb` 和 `face.blend`。这里用 `rebuild` 而不是 `create`，是因为 `create` 只发布通过全部几何检查的结果，而 `vese` 就没有全部通过。想看检查结果，运行 `python thrum.py verify june`。

头发是可选的，做法见 [docs/hair.md](docs/hair.md)。

## 已知问题

`vese` 能用，但**没有通过上游的全部验收**：surface、margins、eyes、occlusion 仍然失败，bite 只在最高精度通过。看得见的差距是：额头比肖像略宽、发际中央偏高，说话时口腔偏暗，发 O 时嘴没有收圆。详情见 [repro/README.md](repro/README.md)。

## 许可

代码是 [MIT](LICENSE)，版权归上游作者及贡献者。生成的图片和模型不在 MIT 范围内，见 [docs/provenance.md](docs/provenance.md)。

---

<details>
<summary><b>上游 README（英文原文）</b></summary>

# Thrum Characters

I’m building [Thrum](https://github.com/ryannel/Thrum), a 3D game engine in Rust, and I need characters to put in it. How far could I get with a single portrait and no sculpting? That’s what I’m trying to find out here.

<img src="docs/images/orla-turn.jpg" width="49%" alt="Orla in three-quarter view, with light catching the loose curls beside her cheek"> <img src="docs/images/orla-smile.jpg" width="49%" alt="Orla smiling at the camera, with raised cheeks and creases under her eyes">

*Orla, two frames from the real-time viewer. The first is from a turntable. The second catches her mid-smile.*

**[Try the characters in your browser and read how I made them](https://ryannel.dev/projects/thrum-characters/)**

## From a portrait to a performance

A portrait tells me very little about the shape of an ear hidden behind hair, or what happens to someone’s cheeks when they laugh. I use Nano Banana to generate extra views and expressions, and Tripo Studio to get a first pass at the 3D shape. Those views are guesses. Turning the head and watching it move is how I find out where they disagree.

I fit the same mesh to each face, then project the skin onto it and attach the hair to the scalp. Every rig has 52 facial controls. That gives me a useful test. I can play the same animation on different faces and see whether each person still looks like themselves.

<img src="docs/images/ivar-smile.jpg" width="32%" alt="Ivar smiling in a mustard jacket"> <img src="docs/images/mara-smile.jpg" width="32%" alt="Mara smiling beneath a dark curly bob"> <img src="docs/images/ren-smile.jpg" width="32%" alt="Close-up of Ren smiling">

*Ivar, Mara and Ren at the same frame of the same performance. Look at how the lower eyelids lift and the corners of each mouth pull back.*

## Where Thrum fits in

I’m working on heads first. The pipeline exports an animated head as a **glTF 2.0** file at `exports/<id>/face.glb` and an editable Blender project at `exports/<id>/face.blend`. The images above come from the browser viewer. Bringing the full result into Thrum is still a separate step.

The GLB carries joint and facial animation. To match the viewer’s dynamic wrinkles, eye reflections, skin lighting and hair motion, an engine also needs the companion data and equivalent rendering and simulation code. See the [integration notes](docs/faces.md) and [hair guide](docs/hair.md).

## Getting started

The public checkout includes the tools, templates and viewer source. **The example captures and built characters are separate.** The localhost links below work after you build the corresponding characters and start the local server.

- **Have a portrait?** Install the tools below and [plan a character](#create-a-character) for free. Running the capture plan uses paid services.
- **Have saved captures?** [Rebuild offline](#rebuild-from-local-captures) without contacting the providers.
- **Have a published character in your local viewer folder?** [Start the viewer](#inspect-the-characters) to inspect the rig.

### Install the tools

From the repository root, use CPython 3.13, a C++17 compiler available as `c++`, and Node.js. The tested setup uses Node 26 on Apple silicon with macOS Command Line Tools. Python installs Blender’s `bpy` module for authoring and mesh checks. Optional visual tests use Chrome and FFmpeg.

```sh
npm ci
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python thrum.py status
```

## Create a character

After [installing the local tools](#install-the-tools), give `create` a new ID and a portrait. This first command prints a JSON inventory without writing files or contacting either service.

```sh
python thrum.py create june --image ./portrait.png --fitted --plan
```

On a host configured for Nano Banana and a paid Tripo Studio account, the following command submits the missing requests. A fresh portrait with the full fit uses **128 image outputs and two Studio jobs** before retries. See the [build guide](docs/build.md) for a manual Studio handoff, capture stages and review.

```sh
python thrum.py create june --image ./portrait.png --fitted --adapter pipeline/studio_codex.mjs --render
```

Repeat the same command after an interruption. To rebuild with complete stored observations and cloud stages disabled, run `python thrum.py create june --fitted --offline --jobs 3`. Use fewer jobs on machines with less memory. The entry point validates a private build before it updates the viewer catalog. Check `exports/june/published.json` for model hashes and `exports/june/review/review.json` for remaining visual questions. With the viewer running, open [June's portrait](http://127.0.0.1:5189/?c=june&shot=Portrait).

## Rebuild from local captures

[Install the tools](#install-the-tools) and restore the corresponding inputs under `sources/<id>/`. For one complete fitted capture, run `python thrum.py create june --fitted --offline --jobs 3`, replacing `june` with the saved ID. For the [example batch](examples/replay.json), restore all its inputs first.

```sh
python thrum.py create --manifest examples/replay.json --offline --hair recipe --jobs 2 --render --max-images 0 --max-studio-jobs 0
```

See the [photographic workflow](docs/photographic.md) for Orla’s compact rig and batch instructions.

## Inspect the characters

Once you have a local build under `web/public/characters/`, start the viewer from the repository root. Playback needs no cloud account. Skip `npm ci` if you already installed the dependencies.

```sh
npm ci
npm run dev -- --port 5189 --strictPort
```

Open [the viewer](http://127.0.0.1:5189/). Select an actor in the top bar. **Fit → Performance** shows reference and live mesh at the same pose. Choose another actor there to apply identical controls to both rigs. **Fit → Registration** shows camera and surface evidence. **Fit → Anatomy** exposes the moving mouth and jaw. **Making of** steps through the concept, generated evidence, projection coverage, skin lighting and expression wrinkles. Switch actors within a step to keep the current plate, light angle and strength when supported. Copy the browser address to reopen the same study.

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

<details>
<summary>Local example scenes and development notes</summary>


[Open Ren](http://127.0.0.1:5189/?c=ren&shot=Portrait) · [Compare a smile with the reference](http://127.0.0.1:5189/?c=ren&fit=match&study=full&frame=face) · [Compare two rigs in clay](http://127.0.0.1:5189/?c=ren&fit=match&study=full&compare=with-mara&material=Clay) · [Follow the bake](http://127.0.0.1:5189/?c=ren&process=projection) · [Test the backlight](http://127.0.0.1:5189/?c=ren&process=lighting) · [Examine lip shading](http://127.0.0.1:5189/?c=ren&process=lighting&plate=occlusion&pcValue=26) · [Check the F sound](http://127.0.0.1:5189/?c=ren&fit=match&study=F&frame=mouth)

[Open Orla](http://127.0.0.1:5189/?c=orla&shot=Portrait&hair=1) · [Follow her build](http://127.0.0.1:5189/?c=orla&process=pipeline&stage=init) · [Build a batch from portraits](docs/photographic.md)

Orla is the fourth example. Her selected text-only ImageGen portrait supplies the casting and skin detail. The photographic profile uses registered colour, Nano Banana depth and normals, and a fitted moving groom. Her compact rig measures neutral, closed eyes, stretch and compression. It estimates fifteen other targets from the first three characters and keeps their origin visible in review. All four rigs share the same 52 controls.

Ren tests a short, broad face, hooded eyes and a slightly uneven smile. She was initialized with the stock recipe and a new concept. Mara and Ivar are the earlier development characters, with authored recipes. Use the same-input comparison to tell a change in facial anatomy from a change in acting.

[Four-character checkpoint](proof/60-photographic/README.md) · [Fifth character and beard study](proof/61-beard/README.md)

</details>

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

See the [build guide](docs/build.md), [texture experiment and integration notes](docs/faces.md), [checks](docs/verification.md) and [source and licence register](docs/provenance.md).

## Licence

The [MIT licence](LICENSE) covers the original implementation. CC0 asset data and generated artwork have separate terms.

## Current limits

I can check the fit against the captured views and test how the mesh moves through a set of poses. A single portrait still leaves plenty to interpret, especially the teeth, the back of the head and expressions I haven’t seen. I review those by eye. Hair motion also needs a fresh collision check whenever the outfit or animation changes.

The current export focuses on the head and neck. Full wardrobes and VRM export are outside the current scope.

</details>
