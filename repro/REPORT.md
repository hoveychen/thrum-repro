# thrum-characters 复刻总报告：用替代服务从肖像出可动 3D 头

日期：2026-12-19（头发一节 2026-12-20 补，第三轮改代码同日更新）。上游：<https://github.com/ryannel/thrum-characters>。
角色 ID：`vesd`（另有 vesa/vesb/vesc 三个中间试验 ID）。文中相对路径以 `thrum-repro/` 为根，`TC/` = `thrum-characters/`。

---

## 1. 一句话结论

整条管线已用替代服务跑通：从一张肖像走到可实时渲染、带 19 个表情驱动的 `face.glb` 和 `face.blend`，查看器里能正常播放表情和说话动画。现在是第三版，颅顶尖锥已修好，嘟嘴时的嘴角暗斑也已在查看器着色器里修掉。之后又做了可选的头发：按肖像参考路线（gpt-image 头发四视图 + Pixal3D 体积）出发型，再改三轮 pipeline 代码，项目负责人已定第三轮版本，独立复审仍判「不能交付」，遗留问题见第 9 节。但原版的 `verify` 还有 4 项没过（surface、margins、occlusion、eyes），`review` 处于 blocked 状态，所以不能算通过原版验收。产物在 `TC/exports/vesd/`。

---

## 2. 最终成品：vesd 第三版

### 2.1 产物
| 文件 | 大小 | 备注 |
|---|---|---|
| `TC/exports/vesd/face.glb` | 59,658,192 B（约 59.7 MB），sha256 `f55f9d0a61330fea…` | 15:01 写出（`attempts/LOG.md` vesd-crownfix 耗时表）。大小和 sha 是本次 `ls`/`shasum` 实测 |
| `TC/exports/vesd/face.blend` | 25,047,124 B（约 25.0 MB） | 本次实测 |
| `TC/web/public/characters/vesd/lod0/1/2.glb` | 59.9 / 23.5 / 17.8 MB | 本次实测 |
| v1、v2 备份 | `attempts/vesd/build-v1/`、`attempts/vesd/build-v2/` | |

- 拓扑：3814 顶点，19 个表情（`attempts/LOG.md` vesd-build 一节，fit 行）。
- 构建全程离线（`THRUM_OFFLINE=1`），在本机 M 系 Mac（24 GB）上完成。

### 2.2 查看器演示
- 启动方式：`npm run dev -- --port 5189`，用 `review/vesd-viewer/shoot.py` 按固定驱动权重截 14 张图。三版截图用的驱动权重完全一致，可以直接对比。
- 14 个画面：
  - 中性：正面、45°、侧面；
  - 表情：laugh、smile、surprise、pucker、anger、compress、stretch、speech；
  - 补充角度：laugh 45°、surprise 45°、pucker 侧面。
- 另有 Reel 和 Speech 两段视频。v1 各 19.2 s（`review/vesd-viewer/vesd-reel.mp4`、`vesd-speech.mp4`）。v3 同样两段，各 19.2 s、760×960、24 fps（`review/vesd-viewer-v3/vesd-reel.mp4`、`vesd-speech.mp4`，ffprobe 实测），另有 gif 和 8 帧抽帧条 `vesd-reel-strip.jpg`、`vesd-speech-strip.jpg`。抽帧条由统筹亲自看过：颅顶是圆顶，表情和口型都在动。
- 关键截图（发布时由统筹处理图片）：
  - v3 中性正面：`review/vesd-viewer-v3/01-neutral-front.png`
  - v2 与 v3 全图对比：`review/vesd-viewer-v3/compare.jpg`
  - v2 与 v3 口部对比：`review/vesd-viewer-v3/compare-mouth.jpg`
  - 颅顶 v2 与 v3 对比：`attempts/vesd/crownfix/crown-v2-v3.jpg`
  - v3 嘟嘴（嘴角暗斑仍在）：`review/vesd-viewer-v3/07-pucker.png`
  - v1 与 v2 对比：`review/vesd-viewer-v2/compare.jpg`、`compare-mouth.jpg`

### 2.3 verify 和 review 现状（v3，LOD0；LOD1/2 结果同型）
出处：`attempts/LOG.md` vesd-crownfix 的「verify 逐项」，以及 `attempts/vesd/crownfix/review-diff.txt`。

| 检查 | 结果 | 原因 |
|---|---|---|
| jaw / vault / audit | 通过 | |
| bite | **通过**（v1、v2 都失败） | F 帧下唇到上门齿 0.29 mm；swept 80 个区间，0 个标记 |
| surface | 失败，76 个标记 | 全部在嘴部自交：pucker→anger 27 段；新增 neutral→pucker 7、pucker→blink 7、sweep.pucker 3、mouthUpperUp 2。最坏的一段是 pucker-anger.27 |
| margins | 失败，crossings 13 | 峰值在 manual.mouthUpperUpBoth（13）和 sweep.pucker.9（4） |
| occlusion | 失败 | fit.stretch 在 +90° 缺 gapMm |
| eyes | 失败 | wink 74° 有卫星块，面积 0.562（v2 是 0.375） |
| 原版 test | node 46/46、unittest 351 OK | 这是 v1 的数字（vesd-build 一节）。修嘴角暗斑后重跑 node 测试：48/48 通过（比 v1 记录多 2 项，差异未深究）；unittest 没重跑 |

- review：state=blocked，共 25 条，其中 15 条 blocked、10 条 inspect（实测 `TC/exports/vesd/review/review.json`）。blocked 都来自上表 4 项失败乘以 3 个 LOD，再加上 contacts-lod0/1/2。
- `thrum.py create vesd` 不能一条命令出产物：create 在候选目录里构建，verify 不过就整包丢弃，而 surface 必然失败。v3 因此白跑了约 28 分钟，之后改成分步构建（`attempts/vesd/crownfix/build_v3.sh`）。

### 2.4 第三版独立视觉复审
复审子代理只拿到 v3 的 14 张截图、两条抽帧条和 front.png，结论原样存档在 `review/vesd-viewer-v3/review.md`，与第一版的对照在 `review-diff.md`。

- **总评：有条件通过**（第一版是「不建议通过」）。
- **同一人把握度约 75%**。扣分在虹膜偏暖（橄榄色，参考是灰绿；查看器暖光可能有影响，没做同光照对比）、眉毛偏稀、下脸略宽。
- **头型：未见异常**，颅顶是均匀圆顶。第一版的 D1 尖锥、D2 颅顶偏斜都已消失（统筹亲自看过抽帧条和 `compare.jpg`）。
- **核实属实、仍在的缺陷：**
  - 嘟嘴时原嘴角两侧的红褐色斑（中等，比第一版略淡，现在最显眼）。统筹放大 `07-pucker.png` 亲眼确认两侧都在。**复审之后已在查看器着色器里修掉**，见第 5 节 #1。
  - 说话口型下牙「悬空」：下牙与下唇之间露出大片红色口腔底，下磨牙发灰。第一版截图同样有，当时只记成「泛白」。
  - 45° 惊讶时口腔边缘锯齿、下牙偏位。
  - 侧面耳甲有深色污迹，耳下到颈侧的贴图被拉糊（第一版就有）。
  - 轻微：下后牙发灰、抬眉时眉毛拉丝、45° 大笑舌头右侧伸出一块薄片（唯一一条轻度变差）、下牙叠层、嘟嘴唇缘糊、唇珠压入两颗中切牙之间。
- **画面属实但不算模型缺陷**：`10-stretch` 不像嘴角横拉、`09-compress` 不像抿嘴。查看器的 Stretch/Compress 是全脸驱动模式，`shots.json` 里的控制量是「大笑加扬眉」「闭眼加皱鼻」，三版完全相同，是截图文件名的含义问题。这条判断是子任务依据 shots.json 做的，没查原版文档。
- **基本消失**：第一版的上牙龈红斑。但 v3 上唇更低、盖住的牙龈更多，不能排除只是被遮住了。
- **未核实**：生气时嘴部偏弱；抽帧条上左右眼闭合不一（分辨率太低看不清）。

---

## 3. 各替代方案的效果和问题

### 3.1 Nano Banana → gpt-image（Fleet `fleet__image`，ChatGPT 套餐，`gpt-image-2.5-flare`）

**用法**
- `pipeline/banana.py` 默认走 Fleet 桥接。管线缺图时写请求单并抛 `BridgePending`；操作会话出图后，用 `banana.py fulfil` 落盘并写 receipt。机制见第 7 节。
- 选型时同一张肖像跑了两套 capture：vesa 用 agy，vesb 用 gpt-image。项目负责人选了 gpt-image（`review/gate-report.md`）。

**效果（数字）**
| 指标 | agy（vesa） | gpt-image（vesb） | 出处 |
|---|---|---|---|
| 形状偏差（front / face / stretch，越小越像） | 0.013 / 0.008 / 0.063 | 0.026 / 0.030 / 0.107 | `review/gate-report.md` |
| 面颊肤色 ΔE（front / face） | 4.5 / 5.8 | 1.4 / 4.5 | 同上 |
| 交付尺寸（请求 2048²） | 1024² | 1254² | 同上 |

- vesd 全程用 gpt-image。各版本的通过情况和最终几何见第 4 节。
- 引导图到出图：
  - directUV 与模板岛的 mask IoU 0.994（`attempts/LOG.md` vesd-angles）；
  - 新视角出图后的投影轮廓 IoU 0.986 / 0.985（vesd-resize 验证）。

**踩过的坑**
1. **尺寸不可控。**
   - 套餐对 2K 方图固定交付 1254²，四宫格交付 1914×822（请求 4096×1755），speech 拼图交付 2172×724。
   - 管线有几处写死了 2048 坐标，最直接的是 `bite_views` 用 `calibration(size=2048)` 投影裁切框，结果 rim plate 只裁到下巴（`review/vesd-fit-rim-plates-broken.jpg`）。
   - 修法是在桥接层把交付图放大到请求尺寸，契约见第 7 节。放大后的验证：
     - 176 张图里尺寸不符 0 张；
     - landmarks 前后拟合比例 1.630–1.637，理论值 1.6332（LOG vesd-resize「验证」）。
   - 放大只解决坐标问题，补不回细节。上限仍是 1254² 的信息量（推断）。
2. **多帧拼图守不住其他帧。**
   - vesd-fix 重出 speech0 时，prompt 写明只改中间的 E 帧、另两帧不变，模型没有遵守：
     - O 帧口裂 13.25→16.76 mm，露齿 0→2.55；
     - A 帧口裂 26.42→29.57。
   - 这直接带来 surface 新增 16 段 pucker→O 自交。v3 把旧的 A/O 帧回填后，这 16 段归零，因果已由实验确认（`review/crownfix/FINDINGS-crownfix.md` §4、§6）。
   - 结论：拼图类的图只能整张接受，或者在本地按格拼接。
   - gpt 重画整张 lips-0-mask 时也一样，其余 5 格有 0.9–3.2% 的像素被改。
3. **正面照带透视，是颅顶尖锥的根因。**
   - 管线把 front 当正交相机（`TC/pipeline/multifit.py:83`），prompt 也要求「orthographic reference photo」。但 gpt 画的正面带近距离透视：
     - 脸平面上与 Pixal3D 外形对齐；
     - 离脸平面越远差得越多：颧、颞、耳差 10%，颅顶差 13%；
     - 透视模型在相机距离约 800 mm 时，轮廓 IoU 0.862→0.946。
   - 两份轮廓之间差 12 mm，`cranial_shell.fit_shell` 把这个矛盾折中成了尖顶（`review/rootcause/FINDINGS-crown.md`）。
   - 修法：给 gpt 两张参考图，以 sculpt 正交引导图为几何引导、旧 front 为外观参考，重画正面（b1）。修后与引导图的轮廓 IoU 从 0.856 升到 0.974（FINDINGS-crownfix §5）。
4. **张口幅度偏大。**
   - laugh 正面口裂 37.44 mm，是原版 motion-prior 中位数 18.41 mm 的 2.03 倍；jaw、A、surprise 约 1.5 倍（`review/rootcause/occlusion/REPORT.md` 关键数值表）。
   - 用 landmark 独立测量也一样，所以确实是图里画出来的幅度，不是测量误差。
   - 这是 laugh/stretch 的 occlusion 失败的主因，也是 v1 舌头穿牙龈的背景。
   - 重出 laugh 后降到 25.79 mm（v2）/ 26.45 mm（v3），目标是 ≤25。
   - prompt 里原文写着「very extreme」，追加的措辞压不住（LOG vesc stretch 一行）。
5. **气质漂移。** vesb 的 stretch 显老约 10 岁、漫画化；早期版本带寸头发茬，违反 Pixal3D 光头的要求。在 prompt 里追加「同龄、不漫画、光头无茬」后，vesc/vesd 基本压住了（gate-report、LOG vesc/vesd）。

**对最终质量的影响**
- 颅顶尖锥：已修。
- 张口偏大：间接导致 occlusion 失败，以及 surprise、speech 下齿外露偏多。
- 拼图帧漂移：已用回填规避。
- 1254² 的分辨率上限：推断是皮肤细节偏少的原因之一。

**和原版的差距**
- 本地没有任何原版角色可对照（`TC/README.md:29`：示例 capture 和已构建角色不随公开仓库发布）。
- 「Nano Banana 不会张这么大」「Nano Banana 不会带透视」都是**推断**。唯一的对照是 `templates/motion-prior.json` 里 3 个原版训练角色的中位数（n=3）。

### 3.2 perception → GPU 主机上的 Sapiens-2B normal、Depth Pro、SegFormer face-parsing

**用法**
- `scripts/fleet_perception.py` ssh 到 GPU 主机，批量推理后编码成管线约定的格式，再 fulfil 落盘。
- 远端执行脚本是 `scripts/fleet_perception_remote.py`。

**效果**
- 速度：单张 0.1–1.5 s；整批远端墙钟 10–89 s（LOG 各节）。
- 分割：投影到放大后的 scan 图，与 face-parsing mask 的轮廓 IoU 0.986 / 0.985。
- 法线：没发现由它引起的问题。

**Depth Pro 的问题**
1. **起伏约 2 倍。**
   - 鼻尖到脸缘 186–249 mm，常人约 100 mm（gate-report）。
   - 几何上起作用的消费点几乎都先经过 `multifit.depth_scale` 做逐视角仿射标定。
   - 实验：把 29 张 depth 的起伏全部减半后重跑 fit，嘴部顶点变化 < 0.011 mm，depthConfidence 变化 ≤ 0.03（`review/rootcause/occlusion/REPORT.md` §2，实验证实）。
   - 影响有限。build 阶段的几个消费点只做了代码推断，没有重建验证。
2. **白底被解码成 50 m，这是真问题。**
   - 后果：above 视角的 depthConfidence 归零；commissure 的 depth 项 sigma 顶到上限，等于失效。
   - 修法：在本地做边缘延拓（`scripts/depth_extend_local.py`，29 张全处理），以后远端产出时直接延拓（`extend_background()`）。
   - 结果：above 置信度 0.0→0.86（v2）→0.94（v3）。
3. **侧面深度置信度下降。** 换正面后，侧视 depthConfidence 普遍下降，right60 只有 0.33，低于 inspect 阈值 0.55（见第 5 节）。
4. **环境比较脆弱。**
   - 远端复用了 GPU 机上别的项目的 torch venv。
   - 第一次 ssh/scp 出现瞬时 255 错误，重试成功。

**和原版的差距**
- `pinna_relief.py:38` 的 `a>240` 门槛说明，原版预期的深度起伏本来就比公制夸张 4 倍以上，所以「2 倍」相对原版预期不算异常（**推断**）。
- 原版 depth 图的背景是不是纯白，没有对照证据。

### 3.3 口腔分割类标签 → gpt-image 画

**用法**
- 本地没有能分逐颗牙、牙龈、舌的模型，于是让 gpt-image 在原图上画 8 色标签图，用 `--raw-png` 落盘、最近邻放大，receipt 里注明了来源。
- 涉及的图：mouth-mask、arches-mask、lips-0/1/2-mask、rim-oblique/profile-mask。

**效果**
- 叠图轮廓对齐良好（`review/vesd-mouthmask-overlay.jpg`、`review/vesd-fit-*-mask-overlay.jpg`）。
- bite 调查确认：标签测到的宽度、开口与 landmark 一致，不是嘴角「量窄」的原因（occlusion REPORT 结论 2）。

**问题**
- 颜色不是严格的 8 色，有抗锯齿和 JPG 噪点，没有做颜色吸附（gate-report）。
- arches-mask 右上格的牙位颜色分类不一致。它对牙宽、弧线的定量影响没有查。
- 一张 rim-profile-mask 在空白 plate 上凭空画出了嘴（坏 plate 时期，已作废）。gpt 不会拒绝错误输入。
- 舌标签偏低 30–40 px：这是独立复审给出的，我们没有逐条复核。

**和原版的差距**：原版用的是 Nano Banana 还是专用模型，本地无从对照，属于推断。

### 3.4 Tripo → GPU 主机上的 Pixal3D（docker，TRELLIS.2 主干，多视图推理）

**用法**
- 从 capture 四宫格切出 face/west/back/east 四张图，作为 Pixal3D 的 front/azim090/back/azim270 输入（`review/pixal3d/prep.py --four`）。
- 推理分辨率 1536，seed 42。
- 输出经 `convert_v2.py` 转成管线要求的 Tripo 原始朝向：单 node、内嵌 JPEG 贴图、Y 向上、脸朝 +X。

**效果**
- 推理 160 s，显存峰值 26.3 GB。
- 四视图轮廓 IoU：face 0.979、west 0.971、back 0.977、east 0.967（LOG「vesd Pixal3D」）。
- 侧面剪影的鼻尖、颏前点与输入一致到 1%（FINDINGS-crown）。

**四图版与正背两图版的对比**（vesc；Pixal3D 子任务的汇报）
| 版本 | 正面 IoU | 侧面 IoU | 后脑贴图 |
|---|---|---|---|
| 只喂正面 + 背面 | 0.990 | 0.82 | 枕部透出一张淡淡的鬼脸，侧面有鬼影耳朵和眉毛 |
| 四视图（采用） | 0.973 | 0.964 | 干净 |

- 两图版缺前后深度约束：后颅偏浅、颈部前倾，正面特征在融合时还会穿透到背面。vesb 上换 seed、换分辨率都一样。
- 项目负责人原定「正面加背面」，我们改用四视图，这一点已报统筹拍板。

**踩过的坑**
- 导出时脸朝 -Z，第一次按 glTF 惯例猜成 +Z，叠图里成了双面人。
- 容器里没有 `python`，只有 `python3`，第一次因此 RC=127。
- 贴图偏橙：来自 Pixal3D 贴图本身。用 LUT 校色后，皮肤 ΔE 从 8.6–11.3 降到 0.5–1.9。
- **眼周贴图问题**：
  - Pixal3D 贴图的 alpha 落点每次都不一样：vesc 的灰白圈 alpha≈0；vesd 眼周的灰紫褐睑缘带和下睑袋 alpha=255，是 Pixal3D 自己画的内容，转换阶段修不了。
  - 这些瑕疵会进到 sculpt.png 和引导图。不过 gpt 按引导图出图时没有把它们带进去，5 个视角的眼周都干净（LOG vesd-angles）。
  - 另外修了 1,460 个孤立的 alpha=0 暗点。
  - 想换 seed=7 对比眼部，但 GPU 主机被别的任务占着，没跑。
- sculpt.png 眼部坏掉（虹膜缩成小黑点）。最初怀疑它导致虹膜定标偏 10.7%，后来被更正为透视问题，见 3.1 第 3 点。

**对最终质量的影响**
- 外形本身忠实。
- 贴图只用于引导和测点，最终皮肤来自 capture 照片烘焙，Pixal3D 贴图瑕疵对成品的直接影响小（推断）。

**和原版的差距**：仓库里没有真 Tripo 的样本 GLB，朝向和尺度约定全部是从代码反推的。

### 3.5 agy（Google Antigravity 生图）

- 质量：形状和肤色贴肖像，见 3.1 的表。
- 问题：
  - 尺寸小：1024²，最宽只到 16:9，四宫格每个头只有约 290 px 宽，底部 1/4 留白，前后栏还带肩膀。
  - 一次调用内部会自出 2–3 版再自选，一次通过率要打折。
  - 表情偏弱。
  - 后脑有 V 形暗斑，前后头皮有色差接缝。
- **配额**：
  - mouth-study 一张报 429 配额耗尽，等了约 3 小时才重试成功；
  - 补 mouth-mask 时又遇到一次 503 无容量；
  - stroma 一张工具 300 s 超时（LOG vesa、gate-report）。
- 结论：可以作为备选，不适合 vesd 这种一个角色要出 100 多张图的量。

### 3.6 跳过的部分
- Studio retexture：跳过，因为 `create --skip-retexture`、status 显示该项为 optional。
- 头发：未做，项目负责人说可选、放最后。

---

## 4. 三个版本的演进

- **v1（vesd-build）**：第一次完整生成成功。
  - 主要问题：颅顶尖锥、大张口时舌尖穿下牙龈、E 帧门齿咬合（缺 `__lining_E` 内颊轨）、laugh/stretch 嘴角量不到 gapMm、嘟嘴嘴角暗斑。
  - 之后做了 4 路根因调查（`review/rootcause/`）。
- **v2（vesd-fix）**：四项低成本修复，pipeline/web 没改。
  1. `overrides.json` 设 `tongue.setback=7.65`；
  2. depth 白底做边缘延拓；
  3. 重出 speech0，让 E 帧门齿留出间隙；
  4. 重出 laugh，降低张口。
  
  共出图 7 张。
- **v3（vesd-crownfix）**：
  - 换成按 sculpt 引导重画的正面 b1，修颅顶尖锥；
  - 最小连带：重切 lips-0 和 eyes，重出 3 张 gpt 图、6 张 perception，speech0 回填旧的 A/O 帧，relink 33 个 receipt。

### 指标表
出处：`attempts/LOG.md` 的 vesd-build、vesd-fix（v1→v2）和 vesd-crownfix（v2→v3）三节；review 条数为本次实测各版 `review.json`。

| 指标 | v1 | v2 | v3 |
|---|---|---|---|
| vault.ceiling.biasMm（颅顶两份轮廓的矛盾） | 12.45 | 12.45（v2 未动颅顶，取自 v2→v3 表） | **0.119** |
| 距顶 10/20/30 mm 头宽（sculpt 65.2/95.0/115.0） | 49/74/95.5（FINDINGS-crown 基线） | 49/74/95.5 | **67.5/95.0/113.5** |
| surface 标记数 | 55 | 70 | 76 |
| margins crossings | 6 | 5 | 13 |
| bite | 失败：舌/牙龈 9、上唇/门齿 3、舌路径 1、E 内颊轨缺失 | 失败：上唇/门齿 3 | **通过** |
| occlusion | 失败：laugh/stretch 多个角度缺 gapMm | 失败：fit.E 90° 中央支撑 1.875 < 2 mm | 失败：stretch +90° 缺 gapMm |
| eyes（wink 74° 卫星块） | 0.375 | 0.375 | 0.562 |
| review 总条数（blocked + inspect） | 29（15 + 14） | 23（12 + 11） | 25（15 + 10） |
| E 门齿垂直间隙（GLB，负数 = 重叠） | −2.08 mm | +1.70 mm | +2.96 mm |
| laugh 口裂，identity（目标 ≤25） | 37.44 mm | 25.79 mm | 26.45 mm |
| laugh 口裂，GLB 中线口径 | 41.02 mm | 28.75 mm | 29.79 mm |
| above depthConfidence | 0.0 | 0.86 | 0.94 |
| 轮廓误差 front / face / above（mm） | 未记录 | 1.58 / 7.43 / 3.35 | 0.74 / 2.90 / 1.00 |
| rebuild 墙钟 | 954 s | 676 s | 876 s |

解读：
- bite 和颅顶一路变好，到 v3 都解决了。
- surface 和 margins 的数字反而在涨。新增部分集中在 pucker 系列和 mouthUpperUp，都是换正面之后才出现的，成因没做排除实验。
- review 条数没有单调下降：v3 消掉了几个 scan inspect 和 parted，但新增了 right60-depth、surprise、F 和 3 个 occlusion。

---

## 5. 遗留问题和修法建议

| # | 问题 | 根因（证据等级） | 修法 | 代价 | 要改原版吗 |
|---|---|---|---|---|---|
| 1 | **已修（项目负责人验收时选定）**。嘟嘴时原嘴角位置留下暗红斑（v1–v3 都有，`07-pucker.png`、`14-pucker-profile.png`）。修法：`TC/web/oral.js` 皮肤分支的 `limits` 乘上「超出当前嘴角 4→10 单位内衰减到 0」的系数（+5 行，原文件备份在 `attempts/vesd/oral-fix/oral.js.orig`）。同机前后 14 张截图逐像素对比（渲染确定，改前截图与 v3 截图逐像素一致）：只有嘟嘴正面、嘟嘴侧面、惊讶（含 0.32 圆唇）三张有变化，变化只落在暗斑处，暗斑消失；其余 11 张最大差 2 个色阶。惊讶正面嘴角外侧原本也有一个没人点名的淡斑，一并消失。node 测试 48/48 通过。对照图 `attempts/vesd/oral-fix/compare-oral-fix.jpg`；Reel/Speech 视频已用修后着色器重录，旧视频在 `attempts/vesd/oral-fix/video-before/` | 查看器皮肤着色器的口腔遮蔽项 `TC/web/oral.js:140-152`：唇缘采样在端点外被外推，`limits` 常数在 \|x\|<25 时为 1。嘴角收到 \|x\|≈16 时，外侧脸颊被画暗。贴图、几何都已排除。**实验证实**：只改 uniform 暗斑就消失（`review/rootcause/mouth-corner/REPORT.md`） | 嘴角外侧的采样把 z 推远，或让遮蔽随「超出当前嘴角的距离」衰减 | 不用重建，几行着色器改动。但这是所有角色共用的原版代码，静止时嘴角外侧极淡的阴影（系数 0.07）也会没掉；有没有测试钉住这段行为，没查 | **要改原版 web/**。按代码推断，原版角色嘟嘴够用力时也会出现，但没有原版角色可验证 |
| 2 | occlusion：stretch 在 +90° 缺 gapMm | 张口偏高，下唇缘掉出检查脚本固定的 24×36 mm 窗。stretch 处于临界，开口降 10% 就能过（occlusion REPORT 修法 1；laugh 机制实验证实，v3 的 stretch 没有单独复测） | ① 重出 stretch，压低张口；② 检查窗改成随开口自适应（`scripts/check_corners.py:199-206`） | ① stretch.png 的依赖闭包有 78 个文件，v2 因此没动它；要连带重出 lips/rim plate 的 mask、normal、depth，再 refit + rebuild（约 15 分钟）。② 代价小，但改了原版验收口径 | ① 不改；② 改原版 scripts/ |
| 3 | mouthUpperUp 自交（margins 峰值 13，surface 2） | 只在换正面后出现，探针 B2 里已经见到。**成因未做排除实验** | 先查清楚再说 | 一轮调查加重建 | 未知 |
| 4 | 侧面 depthConfidence 下降：west/east/left60/right60 = .61/.65/.73/.33；right60 低于阈值 0.55 | 换正面后才出现，**成因未查**。目前只是 inspect，不阻塞 | 可以试着重出 right60 及其 depth；或先查原因 | 1 张 gpt + 1 张 perception + refit/rebuild | 不改 |
| 5 | 表情幅度被放大约 2.9% | 表情图对齐 front 时，稳定点包含脸侧缘 127/356，新 front 上这段宽度 133.2→140.4，对齐尺度中位数 0.995→1.023（`review/crownfix/c06_align_scale.json`，实测） | ① 按新 front 重出全部正面表情；② 对齐时去掉 127/356 | ① 口径 3：gpt 生图 29 张 + mask 6 张 + perception 32 张 + 本地 12 项 + 重建（FINDINGS-crownfix §7）。② 改 `pipeline/observations.py` | ① 不改；② 改原版 pipeline |
| 6 | 皮肤细节略少：v3 边缘 std 31.4→27.4，渲染正面 22.2→21.0 | 推断来自新 front（1254² 放大）和烘焙差异（`attempts/vesd/crownfix/bake-v2-v3.jpg`） | 重出更高质量的 front 或 detail 图；或者接受现状 | 牵涉面同 #5 | 不改 |
| 7 | 头发未做 | 项目负责人说可选 | 走原版 hair plate 流程（`docs/hair.md`） | 新增一批 gpt 图、perception 和 hair 构建，工作量待估 | 不改 |
| 8（次要） | eyes：wink 74° 卫星块 0.562 | 未查 | — | — | — |
| 9（次要） | A 帧 maskLandmarkError 2.12，speech 下齿和下牙龈外露偏多 | 回填旧 A 帧之后出现，未查 | — | — | — |
| 10 | 说话口型下牙悬空、露出大片口腔底；45° 惊讶口腔边缘锯齿（第三版复审） | 第一版截图已有，未查。可能和 #9 同源（推断） | 先查清楚再说 | 一轮调查 | 未知 |
| 11 | 耳甲深色污迹、耳下到颈侧贴图拉糊（v1–v3 都有） | 未查。推断与 Pixal3D 外形贴图或侧面观测覆盖不足有关 | 先查清楚再说 | 一轮调查 | 未知 |

另外，`thrum.py create` 对 vesd 不能一条命令出产物，原因是 surface 必然失败。把 surface 修到通过之前，只能分步构建。

---

## 6. 成本

### 6.1 出图
- 金钱：没有额外花费。gpt-image 走 ChatGPT 套餐，agy 走现有账号，没有 API key 计费。
- gpt-image 交付的图共 84 张（按 LOG、records.tsv 和 crown-probe 目录逐段汇总）：

| 阶段 | 张数 | 出处 |
|---|---|---|
| vesb | 8 | |
| vesc | 6 | |
| vesd capture | 8 | |
| vesd-angles | 7 | |
| vesd-fit | 40 | `fit/records.tsv` 40 行，尝试 43 次 |
| vesd-resize（rim mask） | 2 | |
| vesd-fix | 7 | |
| 修尖顶探针 | 3 | b1、b2、lips-0-mask 试样 |
| vesd-crownfix | 3 | |

- 另有 vesb 的 stroma 3 次网络层失败，没出图。
- agy（vesa）：约 9 次调用，遇到 1 次 429（等约 3 小时）、1 次 503、1 次工具超时。
- 探针那张 lips-0-mask 和 crownfix 正式用的（img-4c4988ac）是两次独立出图：两张原图 sha1 不同（`attempts/vesd/crown-probe/` 与 `attempts/vesd/crownfix/` 的 `lips-0-mask-t1-raw1254.png`），所以不重复计数。

### 6.2 GPU（共享 GPU 主机）
- Pixal3D：
  - vesd 一次 160 s，峰值 26.3 GB；
  - vesc、vesb 对照另跑了几次，单次 130–195 s。
- perception 各批远端墙钟：19.9 s、10.2 s、89 s（63 张重跑）、42 s（v3 的 6 张），fit 阶段 3 批，fix 阶段 2 批。
- GPU 是共享的，另有几次排队等待（18–65 分钟），不计入上面的推理时间。

### 6.3 各阶段墙钟（本机构建全部离线）
| 阶段 | v1 | v2 | v3 |
|---|---|---|---|
| fit | 23.9 s | 22 s | 22 s |
| rebuild（LOD0–2 + Blender） | 954 s | 676 s | 876 s |
| verify（到第一个失败为止） | 126.8 s | 50 s | 47 s |
| verify 余下检查 / 全部 LOD 补跑 | 259.4 s | 218 s | 199 s |
| review | 5.2 s | ~5 s | 5 s |

- 内存峰值：rebuild 4.2–5.1 GB；swap 没有增长，所以没上远端。
- 时间线：vesd capture 从 12-18 00:30 开始，angles 08:10，fit-capture 08:20，第一次构建 10:20，v2 11:40，v3 15:01 写出。
- 生图环节没有逐张计时，capture 的整体墙钟没有可靠数字，只能看上面的时间线。
- 白跑：v3 的 `thrum.py create` 约 28 分钟，verify 失败后整包丢弃。

---

## 7. 我们自己的适配层

改动按主题拆成 3 个提交，见本仓库 git 历史（写报告时尚未提交）。当时的 `git status`：`pipeline/banana.py` 有修改（+210/−6），`templates/master.blend` 被 rebuild 的正常行为改写，`web/oral.js` 为修嘴角暗斑加了 5 行（见第 5 节 #1，这是唯一一处改到原版 web/ 的地方）；新增的、未被 git 跟踪的有 `.bridge/`、`scripts/fleet_perception.py`、`scripts/fleet_perception_remote.py`、`scripts/depth_extend_local.py`。pipeline/ 的其他文件和 web/ 的其他文件都没动。

### 7.1 `pipeline/banana.py` 的 Fleet 桥接
- **默认 provider 改为 `fleet`。**
  - 缺图时把请求（kind、role、dest、prompt、参考图 sha、ratio、size、请求像素）写到 `.bridge/requests/<dest>.json`，然后抛 `BridgePending`，已保存的 capture 不受影响。
  - 操作会话出图后执行 `python pipeline/banana.py fulfil <dest> <img> --source …`，写出与原版 provider 调用相同的 PNG 和 receipt。
  - 重跑这一阶段时会命中缓存。
  - 设 `THRUM_IMAGE_PROVIDER=gemini` 可以恢复直连 Nano Banana；缓存和 `THRUM_OFFLINE` 的语义不变。
- **尺寸放大契约**：管线依赖 provider 交付恰好等于请求的像素（例如 `calibration(size=2048)`），所以 fulfil 在交付尺寸 ≠ 请求尺寸时会重采样。
  - receipt 保留原始交付尺寸 `config.deliveredPixels`，新增 `resample` 记录（method/from/to/aspectError/fit/scale/offset/pad/fill）。
  - 方法按图的类型分：
    - 照片：LANCZOS；
    - 标签和其他 raw PNG：NEAREST；
    - normal/depth：边缘感知插值，主体内部做线性插值（法线插值后重新归一化），轮廓处用最近邻，避免和背景混出假值。
  - 宽高比：误差 ≤1% 直接拉伸；>1% 等比缩放后居中补边，从不裁掉 provider 的像素。照片补边缘中位色，标签补众数色，normal 补黑，depth 补白。
  - perception 请求尺寸跟随参考图的宽高比，长边 2048。

### 7.2 perception 脚本
- `scripts/fleet_perception.py`：收集待办的 perception 请求，把输入传到 GPU 主机，执行远端脚本，取回结果后 fulfil。
- `scripts/fleet_perception_remote.py`（219 行）：在远端跑 Sapiens-2B normal、Depth Pro、SegFormer face-parsing，编码成管线约定：normal 背景黑，depth 用调色板、背景白。
  - 新增 `extend_background()`，以后远端产出时直接做深度边缘延拓。
- `scripts/depth_extend_local.py`（68 行）：在本地对已有 depth 做白底延拓，更新 receipt 的 sha，旧值留在 `sha256BeforeExtend`。

### 7.3 一次性迁移和修补脚本（都在 `review/` 下，不进仓库）
- `review/vesd_resize_migrate.py`：
  - 1254→2048 迁移：放大 48 张生图、2 张标签；删除 193 个派生物、重排 63 张 perception；换算 24 个 plate box；relink 45 个 receipt。
  - 迁移前全量备份在 `attempts/vesd/pre-resize-backup/`（210 MB）。
  - 它往 plate json 里写了 `boxBeforeResize` 字段，导致 v1 第一次 fit 8 s 就崩溃，之后手动删掉了。
- `review/crownfix/f01_install_front.py`、`f02_speech_backfill.py`、`f03_relink.py`：换正面、回填 speech A/O 帧、relink 33 个 receipt。
- `review/pixal3d/prep.py`、`run_mv.py`、`convert_v2.py`、`colormatch.py`：Pixal3D 的输入准备、推理、格式转换和校色。
- `sources/vesd/overrides.json`：`{"tongue.setback": 7.65}`。这是原版支持的覆盖机制，不算改代码。
- 每次改动都会先备份 receipt 的旧 sha 或旧值（`*BeforeResize`、`*BeforeCrownfix`、`inputsBefore*`），`capture_set.validate(fitted=True)` 在每一版都通过。

### 7.4 如果要沉淀
- 桥接层和 perception 脚本可以作为一个独立提交，前提是项目负责人同意把它们放进 fork。
- 尺寸放大更应该在源头解决：要么让 provider 交付请求尺寸，要么让管线不假设 2048。这需要改原版 pipeline。目前的放大契约是绕行方案。

---

## 8. 未经项目负责人确认、由执行过程自行决定的事项
以下做法都是干活时子任务按需要定的，项目负责人没有逐条拍板，结论都依赖它们：
- Pixal3D 贴图的校色 LUT；alpha 修补阈值。
- 1254→2048 放大的插值和补边规则（见 7.1）；speech 拼图的补边。
- 跳过 `thrum.py` 编排、直接分步跑阶段脚本。
- lips/eyes plate 在放大迁移时只换算框、不重切。
- 新 front 的几何 prompt；旧 front 记在 receipt 的 `referencesOutsideSources`。
- depth 白底用最近邻延拓。
- 第三版复审：gif/抽帧条规格照第一版反推；「stretch/compress 截图不像对应动作不算模型缺陷」依据 shots.json 判断，未查原版文档。

---

## 9. 头发（可选阶段）

光头第三版验收后，项目负责人选做头发。前后共六轮：先并行做两条路线，再调配方一轮，最后改了三轮 pipeline 代码。项目负责人先定了第二轮改代码的版本，看完报告后又要求再修一轮遗留问题；**最终定版是第三轮改代码后的版本**。各轮都没有改动光头产物，也没有提交、没有推送。

标注约定：证据等级沿用文末附录（实验证实 / 代码推断 / 推断）。另外，「**已核实**」表示统筹亲自看过或复跑过；「**子任务结论，统筹未复算**」表示数字或判断出自执行子任务的 README/LOG，统筹没有重算。

### 9.1 决策经过

| 轮次 | 项目负责人的选择 | 材料目录 |
|---|---|---|
| 1 | 两条路线并行：本地 knot 预设、按肖像参考路线 | `attempts/vesd/hair-knot/`、`attempts/vesd/hair-reference/` |
| 2 | 看完两版对比，选「参考版 + 调配方修」 | `attempts/vesd/hair-reference-tuned/` |
| 3 | 看完调参结果，选「改原版代码根治」，授权改 pipeline 两处 | `attempts/vesd/hair-codefix/` |
| 4 | 看完第一轮改代码，选「再改一轮代码」 | `attempts/vesd/hair-codefix2/` |
| 5 | 看完第二轮，选「定这一版」，报告与产出库按此更新 | 同上 |
| 6 | 看完含头发的最终报告，选「再修头发遗留」（只改代码、不出图、不用 GPU）；看完第三轮，选「定第三轮全部改动」 | `attempts/vesd/hair-codefix3/` |

### 9.2 两条路线的对比

| 项目 | 本地 knot 预设 | 按肖像参考路线 |
|---|---|---|
| 做法 | 原版内置预设，全离线，不调任何服务 | gpt-image 出头发四视图，Pixal3D 出头发体积，gpt-image 出头皮剃寸图和头皮遮罩，最后多视角求解生成发型 |
| 外部调用 | 无 | gpt-image 出图 3 次，Pixal3D 推理 1 次 |
| 构建 / verify | 11.75 s，exit 0，60,517 根发丝 | 25.7 s，exit 0，63,170 根发丝；默认 seed 3187 构建失败，改用 3188 |
| 独立复审 | 5/10，「还不能直接交付」 | 「暂不建议直接交付，但离可交付不远」，没有阻断项 |
| 最大问题 | 耳上一条横直断边，耳后到颈后一条斜直硬边，像推子剃过；前额有美人尖缺口；碎发只在左侧，偏灰，像铁丝 | 鬓角和颈后一层短硬「毛刷」；两耳上方各有一道横向支出的发「檐」；耳前一根闭合的悬空发圈；正面两侧颞角不对称 |
| 像肖像的地方 | 后梳、低髻位置；髻居中，正面看不到（肖像里髻偏一侧） | 后梳、低髻、露耳都对得上，低髻比 knot 更接近肖像；正面同样看不到髻 |

- 证据：`attempts/vesd/hair-knot/review.md`、`attempts/vesd/hair-reference/review.md`，同机位对照 `attempts/vesd/hair-reference/compare-knot-vs-reference.jpg`。两份复审由只拿到肖像和截图的子代理给出，再由构建方逐条核实。**子任务结论，统筹未复算。**
- 两份复审都说「发色偏浅」，按实测不成立：参考路线底色中位 L 8.2，肖像 9.1；knot 发区平均亮度 24–29，肖像 40。偏亮的是 Studio 光下的高光（`hair-review/vesd/review.json`；**子任务结论，统筹未复算**）。
- knot 复审指出右耳屏有两块深色污点。构建方补拍了不带头发的对照图，污点照样在，所以属于第三版面部贴图原有的问题，与头发无关（`attempts/vesd/hair-knot/shots/verify-08-right-ear-bald.png`；对应第 5 节 #11）。
- 参考路线的 hair-review 指标：肖像轮廓 IoU 0.77，色差 ΔE 2.4；四视图轮廓 IoU face 0.81、west 0.89、back 0.95、east 0.90（`attempts/LOG.md` vesd-hair-reference 一节；**子任务结论，统筹未复算**）。

### 9.3 Pixal3D 做头发体积的表现

- 用法沿用面部那次：四视图输入，分辨率 1536，seed 42。推理 238 s，显存峰值 26.3 GB，排队约 65 分钟（GPU 主机被别的训练任务占着）。
- 朝向正确：两个侧面的投影 IoU 0.896/0.888，左右镜像后只有 0.48，说明没有镜像（`attempts/vesd/hair-reference/pixal3d/volume_check.jpg`）。
- 它在发际下方和颈后补出了一层浅肤色的「帘子」，像假人的颈部。pipeline 自带的亮度过滤把它整片剔掉了（保留 493,071/934,993 个三角形），背面因此留下少量小孔（`proof/reference/projections.jpg`）。
- 配准 calibrationIoU：face 0.73、west 0.90、back 0.94、east 0.83。正面偏低。
- **体积左右不对称**：+X 颞部的壳离头皮 13.8 mm，−X 只有 7.4 mm（`attempts/vesd/hair-codefix2/scripts/shellgap.py`）。第二轮改代码查明，这正是右颞「梯纹」的上游原因（见 9.5）。为什么不对称，没有查。
- 以上数字都是**子任务结论，统筹未复算**。参考路线最终残留的问题大多出在原版自己的求解和着色上，体积本身的影响只有颞部这一处（推断）。

### 9.4 调配方一轮

- 最终配方：`{"style":"reference","volume":true,"maps":false,"growth":true,"seed":3193,"frizz":0.5,"flyaways":0.05}`。体积和头皮遮罩都没动，没有出图，也没有用 GPU。
- 方法：只读试验驱动跑了 54 组（`trials/table.md`），实拍 3 个候选。seed 3187 那个候选在一侧颞部长出一团钩状发丝，所有 3187 变体都有；seed 3194 在耳前又出现一道近乎闭合的弧；最后选了 3193。约四成的 seed 和参数组合会构建失败（「Could not clear N curve paths」）。
- 结果（`attempts/vesd/hair-reference-tuned/compare/issue1–4-*.jpg`，复审加构建方核实；**子任务结论，统筹未复算**）：

| 问题 | 结果 |
|---|---|
| 耳前闭合发圈 | 修掉，原处剩一根开口的 U 形飘丝 |
| 耳上发檐 | 明显变薄，右侧剩一道细线。这依赖 seed 3193 的随机构型 |
| 鬓角/颈后毛刷 | 基本没改善 |
| 颞角不对称 | 小幅改善，仍不对称 |
| 新问题 | 额前 3 根细直散发；侧面颞部一组「#」形平行短线（都是轻度） |

- **调参修不了的**：
  - 毛刷和发檐来自运行时的单根发丝层：只关掉单根发丝、只留卡片，两者都消失（**实验证实**，`diagnostics/fibres-vs-cards.jpg`）。当时把成因归到边缘截短的代码常数（38%、0.055–0.24），这一说法后来被第一轮改代码部分推翻，见 9.5。
  - 颞角不对称来自 `refine_forehead` 用肖像细化额头发际：在驱动里让它直接返回先验，两侧最低发根就从 73/54 mm 变成 76/74 mm；把肖像发际对称化、关掉遮罩、换 10 个 seed 都没用（**实验证实**，`trials/nofh3188`、`nofh3193`）。
- 结论：换 seed 只是在不同的随机瑕疵之间挪来挪去，要稳定就得改代码。复审结论仍是「不能交付」。

### 9.5 三轮改代码

两轮都直接改 `TC/pipeline/` 里所有角色共用的代码，配方保持 seed 3193 不变。diff 行数统筹已核实：第一轮 `hair_anchors.py` +7、`hair_reconstruction.py` +10/−1（LOG 记为共 +18/−1，与实际 diff 差 1 行）；第二轮 `hair_streams.py` +40、`hair_strands.py` +32/−14。diff 和改前原文件：`attempts/vesd/hair-codefix/pipeline.diff` 与 `orig/`（未改动前的原版），`attempts/vesd/hair-codefix2/pipeline.diff` 与 `orig/`（第一轮改后的版本）。

**第一轮（`layout`、`refine_forehead`）**

| 问题 | 根因 | 改法 | 结果 |
|---|---|---|---|
| 颞角不对称 | `refine_forehead` 逐条辐条决定是否跟随肖像发际，门槛是一个 15–41 mm 的窗口。两侧颞角离开这个窗口的角度不同（+X 在 52°，−X 在 54–56°），于是一侧被拉低，形成「舌头+缺口」。肖像本身左右没差这么多（**实验证实**，`diagnostics/forehead-probe-tuned.jpg`） | 每条辐条的修正量不超过镜像辐条上同向修正的幅度 | **修掉**：两侧最低发根 71.5/52.4 → 74.7/69.1 mm，发际平均差 7.4→1.9 mm |
| 毛刷 | 复核后发现主要来源不是调参那轮指认的截短，而是隐藏内层的短引导发：在发际边缘没有外层遮挡，每根又挂约 26 根子发丝（120/137 根，**实验证实**，`scripts/patch_trace_groom.py`） | 边缘 10 mm 内，短引导发（<25 mm，到 55 mm 归零）被子发丝选中的权重 ×0.005 | 边缘短发丝 779→164，一侧耳后和鬓角有改善；**另一侧耳后和颈后最显眼的那排没变** |
| 发檐 | 不在这两处代码里 | 未改 | 没修掉，下沿硬线略重 |

- 新问题：右颞新长满的区域出现一排反光的横向发片，像梯子，正面看很显眼；发际和鬓角多了浅灰半透明的边；右发际多了一排黑色斜短线（`attempts/vesd/hair-codefix/review.md`）。
- **被推翻的推断：「发梢截短 / 排得太齐」。** 第一轮核实时，构建方把耳后和颈后残留的那排「刷子」判为长发束悬垂边缘排得太齐的发梢，推测和剪短发尾有关（`attempts/vesd/hair-codefix/README.md`「后续可改的方向」(a)，没有验证）。第二轮改代码的子任务用染色定位推翻了它：黑点落在发丝长度的 14%–55% 处，不在发梢，局部密度也和周围一样，真正原因是着色（`attempts/vesd/hair-codefix2/FINDINGS-wip.md`、`diagnostics/exp-ao*.jpg`；**实验证实**，**子任务结论，统筹未复算**）。
- 同样被推翻的还有第一轮对发檐的推断：「耳顶上方贴边界发根的子发丝平移后压上耳廓」。第二轮染色定位发现，发檐其实来自前方颞侧发根、向后梳过耳上的发丝（`exp/me2.jpg`、`mf.jpg`）。

**第二轮（`hug_hairline`、`over_helix`、`fibre_occlusion`）**

| 问题 | 根因（均为**实验证实**，子任务结论，统筹未复算） | 改法 |
|---|---|---|
| 刷边、发檐下沿黑线 | 每根发丝的遮蔽值（ao）是在它所属引导发的位置上取的。散到发束外沿或贴着头皮的发丝，带着发体内部的阴影；查看器在 ao≤0.91 时把发丝画成不透明、加粗的近黑色，而 vesd 大部分发丝的 ao 正好在 0.90–0.97。证据：ao 全置 1，黑刷和黑线全部消失，几何不变 | `hair_strands.fibre_occlusion`：每根发丝按自身位置算 ao；离皮 <2.5 mm 且 ao≥0.9 的点置 1 |
| 右颞梯纹 | Pixal3D 体积在 +X 颞部离皮 13.8 mm（−X 7.4 mm），发际边缘引导发的发根段被抬到约 9 mm。改代码前就这样，第一轮把颞角长满后才显出来 | `hair_streams.hug_hairline`：边缘 4–12 mm 内的发根段贴回头皮 |
| 发檐 | 参考路线没有预设路线里那个「越过耳顶的拱」（`hair_guides.over_ear`），颞侧发丝从耳顶下方横穿，被碰撞修复推到耳轮外侧，压成一块平台。在耳顶以下 0–10 mm 横穿的发丝，修前 286/197 根，修后 102/94 根 | `hair_streams.over_helix`：在 groom 内把这一层抬到耳顶上方的拱上 |

- 结果（**已核实**，统筹放大对比 `attempts/vesd/hair-codefix2/compare/issue1–3-*.jpg`）：
  - 发檐修掉了。
  - 右颞发际边缘的横条消失了，但上方残留一块亮斑，放大看仍然显眼。子任务和复审都写成「面积约为原来的 1/5」「基本修掉」，统筹的判断比这更严。
  - 颈后变软。耳后不再发黑，但仍是一排平行、等长的直发梢，这是几何问题，本轮没修。
- 新问题（复审提出、构建方核实；**子任务结论，统筹未复算**）：右前额发际的半透明细丝变长，多了两条竖向细丝；右耳上发缘从黑硬线变成一条半透明灰带；长垂发纵向压过耳廓，比修前更显眼。复审说「面部肤色变亮」，构建方查证面部区域与修前逐像素零差异，不成立。
- 测试（**已核实**）：7 个头发 Python 测试共 78 个用例、新增 `TC/tests/test_hair_edges.py` 的 9 个用例、`npm test` 48 个，全部通过。新测试覆盖两轮的五处改动。子任务另做了变异检查：把代码换回旧版，对应用例会失败（**子任务结论，统筹未复算**）。注意，第一轮时现有测试都不直接调用 `layout` 和 `refine_forehead`，那时的全绿说明不了行为是否正确。
- 光头产物 sha 不变（**已核实**）。第二轮构建前那次 sha 因为 shell 变量没展开，没记下来，只有构建后的记录（`bald-sha-after.txt`），与第一轮一致。

**两轮的指标走向**（hair-review；**子任务结论，统筹未复算**）

| 指标 | 参考路线 | 调配方 | 第一轮改代码 | 第二轮改代码（定版） |
|---|---|---|---|---|
| 肖像轮廓 IoU | 0.768 | 0.766 | 0.756 | 0.753 |
| 流向中位角差 | 15.1° | 13.7° | 13.2° | 12.4° |
| 色差 ΔE | 2.44 | 2.33 | 2.56 | 2.59 |
| 发丝根数 | 63,170 | 64,059 | 63,934 | 63,934 |
| minEarMargin（mm） | 5.61 | 5.42 | 5.08 | 5.08 |

几个自动指标变化都很小，和目视改善对不上，判断好坏主要靠截图。

**第三轮（遗留问题再修；最终定版）**

改动（**已核实** diff 范围）：`hair_streams.py` +29（新增 `lower_hairline_band`，改 `over_helix`）、`hair_tails.py` +23（新增 `over_pinna`，改 `Attachments.__init__`）、`hair_fit.py` +8/−2（`Scalp.density`）；测试 `test_hair_edges.py` 增至 18 个用例。diff 与改前原文件：`attempts/vesd/hair-codefix3/pipeline.diff`、`orig/`。

| 问题 | 根因（子任务结论，统筹未复算） | 改法 | 结果 |
|---|---|---|---|
| H1 右颞亮斑 | +X 发际带上方的发体被 Pixal3D 外壳抬高（离皮 p90 13.8 mm），下面露出的平行发根段把主高光连成一片；只关主高光，亮斑即消失（**实验证实**） | `lower_hairline_band`：离生长边界 20 mm 内（32 mm 渐变到 0）、离皮超过 3 mm 的部分只留 35%；耳后 30 mm 内渐弱，避免压扁发髻 | **修掉**（**已核实**） |
| H3 长垂发压耳廓 | `fit_tails` 从无头的侧面照测出的飘丝，3D 里正好横跨耳廓 | `over_pinna`：拒收横跨耳廓的测量笔画（15 条）；`over_helix` 不再抬高仍会落到拱下的 guide | **修掉**（**已核实**，三个耳朵机位都干净） |
| H5 耳前 U 形飘丝 | 与 H3 同源 | 同上 | **修掉** |
| H2 耳后梳齿 | 是发丝发根端的前 10 个采样点，不是发梢（第一轮「发梢排得太齐」的说法再次被修正）；其余成因是推断 | `Scalp.density`：耳后、颈后边缘羽化加强 | **部分改善**（**已核实**：变稀变软，仍同向） |
| H4 发际残影 | 一条测量飘丝接在贴皮发根段上；第二轮「贴皮规则造成」的推断被排除实验推翻 | 贴皮发根段不再作测量飘丝接点 | 部分改善：残影和竖丝没了，额头还垂一束半透明弯丝 |
| H4 耳上灰带 | 第二轮按发丝取 ao 的设计结果 | 未改 | 收窄变淡，未消失 |
| H5 「#」短线 | 没定位到（染黑候选发丝画面不变） | — | 部分改善 |

- **本轮引入的新问题**（**已核实**看图）：颞部乱卷、翘簇翻出轮廓（背侧 135°、头顶机位放大可见）；额角几根半透明细丝。子任务的累积实验表明乱卷来自 `lower_hairline_band`：发体高度一变，下游 555 根 guide 位移超过 5 mm，重新排布；限制范围也去不掉，要去掉乱卷就得放弃 H1 的修复。额角细丝来自接点改动的副作用。项目负责人看过这两项代价后选了保留全部改动。
- 指标（hair-review，第二轮 → 第三轮；子任务结论）：轮廓 IoU 0.753→0.762；流向中位角差 12.4°→**14.3°（变差）**；ΔE 2.59→2.62；正面、右侧细发召回 0.594→0.515、0.838→0.710。
- 测试（**已核实**）：78 个原有头发用例、`test_hair_edges.py` 18 个、`npm test` 48 个全过。光头产物 sha 构建前后一致（**已核实**）。构建 25.8 s，62,579 根发丝，没有报 Could not clear；14 次试验构建中 3 次报，都是「直接拒收笔画」类写法。
- 独立复审：「比修前更接近肖像，但还不能交付」。

### 9.6 定版的遗留问题

| # | 问题 | 证据 | 状态 |
|---|---|---|---|
| H1 | 右颞发际上方残留一块亮斑 | `attempts/vesd/hair-codefix3/compare/H1-temple-glint.jpg` | 第三轮**已修掉**（已核实） |
| H2 | 耳后一排同向短梢（不再发黑） | `attempts/vesd/hair-codefix3/compare/H2-behind-ear.jpg` | 第三轮部分改善，仍在（已核实） |
| H3 | 长垂发纵向压过耳廓 | `attempts/vesd/hair-codefix3/compare/H3-over-ear.jpg` | 第三轮**已修掉**（已核实） |
| H4 | 额头一束半透明弯丝；右耳上发缘半透明灰带 | `attempts/vesd/hair-codefix3/compare/H4-hairline-ghost.jpg` | 第三轮部分改善，仍在（子任务结论） |
| H5 | 侧面颞部「#」形短线（耳前 U 形飘丝第三轮已修掉） | `attempts/vesd/hair-codefix3/compare/H5-hash-and-U.jpg` | 部分改善，根因未定位 |
| N1 | **第三轮新增**：颞部乱卷、翘簇翻出轮廓；额角几根半透明细丝；发流方向指标变差 | `attempts/vesd/hair-codefix3/compare/N-new-issues.jpg` | 已核实看图；是修 H1 的代价，项目负责人选择接受 |
| H6 | 正面看不到低髻（肖像里髻从一侧露出一角） | `attempts/vesd/hair-reference/review.md` | 推断：gpt 出的头发四视图正面格里本来就没画髻 |
| H7 | 发际偏高偏平，额头显大；高光偏灰 | `attempts/vesd/hair-codefix/review.md` §6 | 复审判断；底色实测不偏浅 |
| H8 | 构建对 seed 很脆弱：约四成配置报「Could not clear N curve paths」，`refine_forehead` 的容差取 1/3/5 mm 时 seed 3193 都失败 | `attempts/LOG.md` vesd-hair-tuned、vesd-hair-codefix | 子任务结论；换 seed 或改动配方后能否构建、瑕疵落在哪，都不可预期 |

各轮独立复审的结论都是「不能交付」；第二轮是「比修前更好，但不能交付」，第三轮是「比修前更接近肖像，但还不能交付」。定版是项目负责人的选择，不代表复审通过。

### 9.7 对其他角色的影响（推断，本地没有原版角色，无法实测）

- **`fibre_occlusion`、`layout`：所有走单根发丝层的角色都受影响**，包括预设路线和参考路线。
  - 外沿和贴皮发丝变得更透、更细、颜色更浅，深色长发的边缘会更柔；贴着头皮的寸发可能整体变浅、变透。
  - 发际边缘 24 mm 内的短引导发挂的子发丝变少。长发、中长发的边缘短毛会变少；两侧推短、顶部留长的发型，在交界处的表现会变；预设路线里刻意做的鬓角短毛也会变少。
- **`refine_forehead`、`hug_hairline`、`over_helix`：只在参考路线里执行。**
  - 单侧被刘海或飘发遮住的发际会退回先验；真正不对称的发际（单侧旋、疤痕）不再由肖像细化。
  - 发际边缘 12 mm 内的发根段一律贴皮，发根立起的发型（比如刘海上翻）会被压平。
  - 耳顶以下 30 mm 的发层会被抬到耳顶上方，披发盖耳的角色需要实测。
- **第三轮**：`Scalp.density` 的耳后颈后羽化对所有路线生效，任何角色的耳后、颈后边缘发根都会变稀；`lower_hairline_band`、`over_pinna`、接点改动只在参考路线生效（`fit_tails` 唯一调用方是 `hair_streams.groom`），发际带发量厚的发型会被压薄，从侧面照测到的贴耳飘丝会被拒收。
- 阈值都只在 vesd 上调过。出处：`attempts/vesd/hair-codefix3/README.md`、`attempts/vesd/hair-codefix/README.md`、`attempts/vesd/hair-codefix2/README.md`「对其他角色的影响」。

### 9.8 未经项目负责人确认、由执行过程自行决定的事项

- **seed**：参考路线默认 3187 构建失败，改 3188；调配方那轮又改为 3193（3187 有颞部钩状发丝，3194 有耳前弧）。之后两轮改代码都在 3193 上判断效果，残留瑕疵的位置也依赖这个 seed。
- **frizz 0.5、flyaways 0.05**：都是全局参数，fine 飘发约少 12%。
- **knot 颜色**：用默认的 `color: auto`，从肖像发区取色，得到 #2d241d。构建方另取了颅顶暗部中位色 #231b16 作对照，觉得接近，就没改。
- **Pixal3D 参数沿用面部那次**：1536、seed 42、fill 0.85，四视图映射也一样；体积纹理不做校色。
- **出图 prompt**：末尾一律加尺寸句，mask 另加「same composition as the attached image」。
- **第一轮改代码改的位置**：项目负责人授权的方向是改边缘截短常数和 `refine_forehead`。子任务复核后改的是子发丝分配（`layout`），截短常数没动。取舍依据是：毛刷主要来自内层短引导发，截短常数管不到。
- **阈值**：`layout` 的短引导发 25–55 mm、边缘带 10–24 mm、降权 0.995；`refine_forehead` 的镜像容差取 0（它在 seed 3193 下能构建，有运气成分）；贴皮规则 2.5 mm / 0.9；`hug_hairline` 的 4–12 mm、10–35 mm；`over_helix` 拱顶比耳顶高 9 mm（据子任务说比预设路线的拱高 3.4 mm）、作用到耳顶以下 30 mm。
- **第三轮阈值**：`lower_hairline_band` 20→32 mm 渐变、离皮 3 mm、保留 35%、耳后 30 mm 渐弱；接点改动保留（撤掉则 09 残影回来、额角干净）；没有继续压颞部翘簇。
- **着色问题在 pipeline 里修**：查看器 `strands.js` 的 coverage 公式没动。
- **新增测试文件**：`tests/test_hair_edges.py`。
- **其他**：直接在 `fleet-bridge` 工作区改源码，没有走 worktree；修前截图复用上一轮的，依据是哈希一致，没有重拍；knot 版已被参考路线的发布替换，只在 `attempts/vesd/hair-knot/` 有备份。

### 9.9 成本和墙钟

- 金钱：没有额外花费。gpt-image 出图 3 张，都在参考路线那轮，走 ChatGPT 套餐；其余各轮没有出图。
- GPU：只有 Pixal3D 一次，推理 238 s，排队约 65 分钟。调配方和三轮改代码都没用 GPU。
- 墙钟（各轮 README，**子任务结论，统筹未复算**）：

| 轮次 | 墙钟 | 其中构建 |
|---|---|---|
| knot | 未记录整体墙钟；reel 21.8 s | 11.75 s |
| 参考路线 | 16:20 开始；Pixal3D 排队约 65 min，持锁约 6 min | 25.7 s（另有一次失败 11.7 s） |
| 调配方 | 分项合计约 45 min（54 组试验约 10 min，持锁约 10 min） | 25.6 s |
| 第一轮改代码 | 21:43–22:10；README 分项合计约 52 min，与这个时间段对不上 | 33.2 s |
| 第二轮改代码 | 23:34 → 次日 00:22，约 50 min（排除实验约 35 min） | 27.7 s |
| 第三轮改代码 | 10:32 → 约 11:45，约 75 min（试验构建 14 次） | 25.8 s |

### 9.10 定版产物的位置

- 导出：`TC/exports/vesd/hair/`，包括 hair.blend、guides.npz、master.npz、fibres.png、roots.png、hair.json。第三轮于 12-20 11:29 写出。
- 查看器：`TC/web/public/characters/vesd/hair/`，包括 lod0/1/2.glb、strands.bin、roots.bin、manifest.json、study/。共享的 `TC/web/public/characters/catalog.json` 也随之刷新。
- 配方：`TC/sources/vesd/hair.json`（参考路线、seed 3193）。
- 第三轮材料：`attempts/vesd/hair-codefix3/`（`README.md`、`review.md`、`pipeline.diff`、`orig/`、`compare/`、`shots/`、`hair-review/`、`tests/`、`reel/`）。
- 交付打包（`attempts/vesd/hair-final3/`，已入产出库 models，标题带「第三轮定版」）：`vesd-hair-web.zip`（查看器目录）、`vesd-hair-blend.zip`（整个 `exports/vesd/hair/`，含 hair.blend）、`vesd-hair-reel.mp4`（带头发表情视频）、`pipeline-hair-fix.patch`（三轮改代码相对原版的 6 个 pipeline 文件和新测试）。
- 第二轮定版的打包仍在 `attempts/vesd/hair-final/` （产出库里的第二轮版已按项目负责人要求删除）。
- Reel：`attempts/vesd/hair-codefix3/reel/vesd-reel.mp4`、修前修后并排的 `vesd-reel-before-after.mp4`。
- 前几轮的备份都没被覆盖：`attempts/vesd/hair-knot/`、`hair-reference/`、`hair-reference-tuned/`、`hair-codefix/`、`hair-codefix2/`。
- 复现提醒：头皮遮罩落盘后，knot 要按原口径重建，必须传 `{"style":"knot","growth":false}`。

---

## 附：证据等级约定与已推翻的说法
- 文中「实验证实」指做过单变量实验，「代码推断」指只读过代码，「推断」指没有对照。
- **已推翻**：
  - 「sculpt 空间整体偏大 10.7%」，最初是颅顶尖锥的解释，已被更正为正面照透视问题（`review/rootcause/FINDINGS-crown.md`「更正」一节）。
  - bite、occlusion、mouth-corner 三份 REPORT 里针对「10.7%」的回应也一并作废，本报告不采信。
  - 整体缩放 sculpt 也不是修法：鼻部自交从 55 涨到 1395 个标记。
