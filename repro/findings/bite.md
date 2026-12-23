# vesd check_bite 根因调查（Q3 / Q4a / 两条顺带项）

只查未修。未改 pipeline/、scripts/、web/、sources/vesd/、.cache/vesd/（结束前用 `find -newer` 核对过，无新文件）；未跑 rebuild/build/create；全程 `THRUM_OFFLINE=1`，无 GPU、无出图。
内存实验在副本 `sources/vesd-probe-bite` + `.cache/vesd-probe-bite` 上做（副本保留未删）。
下文 `B/` = `review/rootcause/bite/`，`P/` = `./pipeline/`，`S/` = `./scripts/`。

## 一句话结论

- **Q3**：`__lining_E` 不是因为观测缺失被跳过。E 帧照片里牙齿是咬合的（`jawSamples.E.excursion = 0.0048`），嘴角开口已被牙列完全挡住，`vowel_e.fit` 的 4096 个候选没有一个比“不动”更好，于是返回空；而校验契约要求 6 轨齐全。**实验证实**。补边已排除。
- **Q4a**：穿插的是**舌尖下缘 vs 下牙龈舌侧壁（中线）**，不是舌后部，深度 ≤0.5 mm。由 `lingual.reach` 按 `tongue.setback = 5.03 mm` 把舌尖前拉（前拉量顶到上限 13.4 mm）造成；setback 改回代码默认 7.65 即 0 穿插。**实验证实**。与 Depth Pro 深度幅度无关（代码推断）；10.7% 尺度放大解释不了（参数级实验）。
- `Tongue/path tongueSweep.1.0` 与上一条是同一处接触（实验证实）。
- `top/Face manual.mouthSmile*` 是上唇湿缘擦到上门牙唇面，≤0.9 mm；上牙后移 0.5 mm 即消失（后处理敏感性）。归因到 `teeth.anteriorAdvance` 的修正顶上限属**代码推断**。

---

## Q3. `__lining_E` / `__liningArc_E` 为什么没生成

**证据等级：实验证实**

### 生成位置与分支
- 生成：`P/vowel_e.py:52-104`（`fit`），由 `P/lining_exchange.py:72-76`（`coordinate`）调用，入口在 `P/buccal.py:625, 629-631`（`spread` 阶段）。
- `vowel_e.fit` 的跳过/落空分支：`:63-64`（`evaluate` 返回 None）、`:66-67`（无自由节点）、`:89`（峰值姿态碰撞）、`:91`（候选不优于 `score0 + 0.002`）、`:93`（预算耗尽）、`:104`（只返回非零通道）。
- vesd 落在 **`:91`**：两侧都没有任何候选进入 `ranked`，`fit` 返回 `{}`。
  - `lining_exchange.py:84` 的重试条件 `margin > 0.12`：两侧实测 0.0，不重试，`coordinate` 返回 `[]`。
  - `P/spread_vowel.py:38` 因 Mouth 上没有 E 通道直接返回 None，所以也没有 `__blade_E`，rebuild.log 里没有 `speech backing` 行。
- 校验侧：`P/corner_check.py:81` 要求 `controls.keys() == LINING_TRACKS.keys()`（6 轨，`:51-69`）；`S/check_bite.py:138-145` 只对 GLB 里存在的轨建条目，于是只有 5 轨，报 `Incomplete or failed swept inner cheek contact test`。求解器允许“安全的不动”（`P/buccal.py:354-356` 注释），校验契约不允许，这是两者之间的缺口。

### 实际值 vs 阈值（重放日志 `B/probe_vowel_e.log`，状态取自 `B/state-1-before-spread.pkl`）

| 量（侧视嘴角 2.6 mm 带内） | E 左 / 右 | A 左 / 右（对照，有生成） |
|---|---|---|
| 带内未被遮挡的“天空”面积 `emptyInBandMm2` | **0.0 / 0.0** | 14.05 / 12.58 |
| 不动时 `missing`（安全阈值 < 0.018，`vowel_e.py:80`） | 0.0 / 0.0 | 0.0 / 0.01 |
| 不动时 `width`（安全阈值 > 2.55） | 5.75 / 4.125 | 3.375 / 2.75 |
| `score0` | (safe=True, −0.255) / (True, −0.105) | — |
| 4096 候选：峰值碰撞 / 不优于 score0 / 入选 | 300 / 3796 / **0**；583 / 3513 / **0** | — |
| 门齿垂直间隙（负 = 重叠） | **−2.08 mm**（rest −2.20） | +12.77 mm |

E 差在：牙列咬合，嘴角后面被牙挡死，没有需要内颊补的缝；A 张口 12.8 mm，有缝要补。

### 落进该分支的输入数据
- `sources/vesd/identity.json`：`jawSamples.E = {control: 0.201, excursion: 0.004831}`（A 为 0.487 / 0.614）；`frontContact.E = {initial: 0.073951, excursion: 0.004831, initialPenalty: 24.52, penalty: 2.79}`。
- 来源链：
  1. `expressions.E.mouth`：`upperEdge = −71.1598`、`lowerTip = −71.3168`，差 0.157 mm；`upperFraction 0.3527 + lowerFraction 0.4914`（开口 84% 是牙），`tongueFraction 0.0012`，`aperture 11.56`，`confidence 0.96`。
  2. `P/dentition.py:475-477`：`gap = 0.157 < 1.6` → 按接触处理 → 初值 0.074。
  3. `P/front_bite.py:35-74`：照片上门牙缘下方是亮的牙釉质 → 收到 0.0048。
- 照片本身就是咬合的“cheese”：`B/E-mouth-new.jpg`（上下牙切缘对切缘）。

### 单变量实验（`B/probe_vowel_e-zero-Teeth-Gingiva.log`）
只把 Teeth/Gingiva 的 `__E` 形变清零（去掉 0.201→0.0048 的下颌回正，唇形不动），门齿间隙 −2.08 → **+2.92 mm**：
- `emptyInBandMm2` 0 → 5.67 / 4.81；`missing` 0 → 1.0；`score0` 变为不安全；
- 入选候选 2391 / 2039；两侧接受（rank 6 / rank 0）；
- 结果 `['__liningArc_E', '__lining_E']`。

另：在保存状态上原样调用 `lining_exchange.coordinate` 与 `spread_vowel.coordinate`，返回 `[]` 与 `None`，与真实构建一致（`B/probe_coordinate.log`）。

### 补边嫌疑：排除
- 嘴部 landmark 行范围 y = 1107–1276，补边行是 [0,195) 与 [1560,1755)。
- 迁移前（724² 帧）与迁移后（1366×1755 帧）按各自虹膜间距归一的 landmark 比例一致：口宽/IPD 1.0047 vs 0.9981，内唇开口/IPD 0.2049 vs 0.2051（`attempts/vesd/pre-resize-backup/performance/E.points.json` 对 `sources/vesd/performance/E.points.json`）。
- 迁移后的 E 帧我看过，是咬合牙（`B/E-mouth-new.jpg`）；迁移前的裁图 `B/E-mouth-old.jpg` 已生成但没逐张目视，“迁移前后一致”靠的是上面的归一比例。

### 10.7% 尺度放大对 E 的影响：解释不了
- E 的开口量只用正面帧（`expressions.E.obliqueMm = null`）；咬合是照片事实，尺度改不了。
- E 用到斜/侧相机的只有 `lips.cornerDepth.E = −30.195`（`P/character_fit.py:190-192` 直接借 gentle 的 rim mask 值）。去放大后嘴角变浅约 2.9 mm、更靠前，牙列咬合时更不会露缝。这一条是**代码推断**，未做实验。

### 可行修法
1. **重出 speech0（E 帧牙齿微张）后重跑 fit + rebuild**。不改 pipeline；要花一次出图 + 16 分钟重建；出图结果不保证，且现有 prompt（`sources/vesd/performance/speech0.json`）没有要求牙齿分开。
2. **改校验契约**，让“E 不需要内颊折”合法（`P/corner_check.py:72-109` 与 `S/check_bite.py:138-148`）。要改 pipeline/scripts，偏离原版契约；`review.py`、`proof_manifest.py`、`cast_checkpoint.py` 也调用 `valid_sweep`/`valid_lining`，需一并核对。
3. 不推荐：手改 `identity.json` 的 `jawSamples.E.excursion`。`rebuild --bake` 会先 `refit` 覆盖（`P/build.py:21-23`），且让模型牙齿张开而照片是咬合的。

---

## Q4a. 舌穿牙龈（open8–10、opening.21–24、jaw、manual.jawOpen）

**证据等级：实验证实**（触发变量 = `tongue.setback`；机制 = `lingual.reach` 前拉）。“与 Depth Pro 无关”为**代码推断**；“10.7% 解释不了”为参数级实验。

### 现象定位（从现成 `web/public/characters/vesd/lod0.glb` 复算，`B/probe_glb_tongue.log`）
- 接触双方：**舌尖**（静止时舌最前缘，rest z ∈ [−27.5, −26.8]、y ∈ [−18.2, −15.1]、|x| < 4.6）对**下牙龈**（全部 26–41 对都在随下颌运动的那半，上牙龈 0 对），位于中线下门牙舌侧。LOG 里写的“舌后部”不准确。
- 起始：raw `jawOpen ≥ 0.75`；带 `__jawArc` 时 ≥ 0.825。
- 深度：接触舌顶点到牙龈面最近距离 max 0.50 mm、中位 0.16 mm。
- 接触处 `jawOpen` 位移：牙龈 (0, −19.9, **−11.0**) mm，舌尖 (−0.1, −12.0, **−0.07**) mm。下牙龈舌侧壁随下颌后摆 11 mm，舌尖几乎不后退。
- `jawOpen` 最大位移：Face 39.2 mm（下巴皮肤），Teeth 25.5，Gingiva 25.6，Tongue 13.7。下门牙切缘实际下降 23.4 mm、后移 8.2 mm（`identity.regions.jaw.trajectory`）。**39 mm 是下巴皮肤顶点，不是异常大的张口**；`jaw.angle = 19.43°` 在 range [12, 25] 内。

### 舌 / 牙龈 / 牙弓的位置由什么决定
| 量 | 决定它的输入 | 代码 |
|---|---|---|
| 舌静止位置 | 模板舌 + 下牙弓内壁 + `floor_clearance`（把舌尖后推 3.83 mm，未顶 clip 6） | `P/anatomy.py:370-411`，`P/lingual.py:90-116` |
| 舌 `jawOpen` 基础位移 | 下颌刚体位移 × (0.49–0.56 竖直, 0.68–0.89 前后) | `P/anatomy.py:425-431` |
| 张口时舌尖前伸 | 目标 = 下门牙切缘 z − `tongue.setback`，前拉量 clip [0, 13.4]；jaw study 的结果以 0.94 折进 `jawOpen` | `P/lingual.py:212, 236-239, 294` |
| `tongue.setback = 5.03` | rim-profile-mask 的 jaw 格：黄（下牙）与青（舌）最前缘（1.3 百分位）之差 dt，`0.88·clip(dt, 4.2, 12) + 0.12·7.65`；无观测时默认 7.65 | `P/lingual.py:11-29`，`P/character_fit.py:240` |
| 牙龈 / 牙弓 | 模板牙弓 + mask 量的牙宽 / 弧线 + `teeth.anteriorAdvance` + 下颌刚体（hinge / angle / glide） | `P/dentition.py:403-410, 548-648` |
| hinge / angle / glide | hinge 取耳根网格点；angle 取正面开口；glide 取侧面下巴轮廓 + rim mask 的上下门牙差 | `P/character_fit.py:171-174, 199-204, 430-437` |

构建期没有任何一步检查“张口 > 0.26 时舌 vs 中线牙龈”：
- `floor_clearance` 只扫 `jawOpen ∈ [0, 0.26]`（`P/lingual.py:107`）；
- `seat` 只测 `arches[0]`（Teeth）且排除 |x| < 6（`P/lingual.py:337-340`）；
- `excursion` 发现了这处接触但只能调 `tongueOut`（`.cache/vesd/tongue-path-0.json`：`contactsBefore 1, contactsAfter 1, tipLiftMm 0.0`）。

### 实际值与 clip（内存复刻，`B/probe_tongue.json` 的 base；基线穿插数与 GLB 逐项一致：14 / 20 / 26 / 40 / 41 / 26）
- dt = 57 格像素 × 0.6064 ÷ 7.39 px/mm = 4.67 mm → `setback = 5.03`（声明 range [3.5, 17]，内部 clip [4.2, 12]，都没顶到）。
- `reach` 的未截断前拉量：laugh 14.70、stretch 14.73、jaw 14.87、surprise 14.64、A 14.21 mm，**5 个张口 study 全部顶到上限 13.4**。
- 张满时：舌尖下缘 z = −27.52，同高度牙龈舌侧壁最靠后 z = −28.12，舌尖探进壁内约 0.6 mm。
- 同链路上其他顶到内部 clip 的量：
  - `jaw.glide.z` 先验 5.163 → clip 5.1，再 +2.07 → 7.17（终 clip [1.1, 8.85] 未顶）；
  - 下颌转角 `rot` 0.408 → clip 0.354，`opening` 33.95 → clip 30（`P/character_fit.py:199-200`）；
  - `teeth.anteriorAdvance` 的修正 4.18 → clip 3.61（`:260`）。
- `identity.json` 里 jaw / teeth / tongue / gums / lips 各 region **没有任何一项顶到声明的 range**（逐项扫描过）。

### 单变量实验（`B/probe_tongue.json`；数列 = raw `jawOpen` 0.40→1.00 步长 0.05 的 Tongue/Gingiva 相交对数）
| 变体 | 相交对数 | 命中姿态数 |
|---|---|---|
| base（setback 5.03） | 0 0 0 0 0 0 0 14 20 26 40 41 26 | 6 |
| 关掉 `lingual.reach`（舌只按比例随下颌） | 全 0 | 0 |
| **setback = 7.65（代码默认）** | 全 0 | 0 |
| setback = 10 | 全 0 | 0 |
| setback = 6（前拉量仍顶 13.4） | …14 20 26 40 41 33 | 6 |
| setback 去放大 10.7%（4.63） | 与 base 完全相同 | 6 |
| hinge 去放大 10.7%（[0, 27.72, −76.21]） | …0 14 24 24 27 25 | 5 |
| 去放大合并（hinge + setback） | …0 14 24 24 27 25 | 5 |
| hinge 模板默认 [0, 24, −79] | …0 14 20 24 27 18 | 5 |
| glide.z = 5.1 / 2.1 | 更糟（末值 55 / 77） | 6 |
| jawAngle = recipe 0.31 rad（17.76°） | …6 12 0 0（带 arc 全 0） | 2 |

读法：
- “模板舌 / 牙龈在大张口下本来就穿”**被排除**：关掉 reach 即 0。
- 决定性变量是 setback。5.03 → 7.65 时舌尖下缘后退 1.08 mm，刚好退到牙龈壁后 0.5 mm。默认值的余量本身也只有 0.5 mm。
- 下颌转角次之（19.43° 来自 rot 顶 clip）。

### 两个适配的判定
- **Depth Pro 深度幅度 2×：无关（代码推断）**。
  - 舌 / 牙龈 / 牙弓的位置和尺寸不吃绝对深度：`P/tongue.py:70-72, 166-168, 239-242` 都先除以 `std` 或只比中位差；`P/oral_fields.py:73-87` 只用相关系数；`depth_axis`（`P/multifit.py:35-49`）注释即“不是度量深度”。
  - 唯一用绝对 8-bit 阈值读深度图的 `P/oral_labels.py:186-246`（`:227` 的 `d >= 190`、`shade > 11`）对 vesd 未触发：所有 study 的 `archSplit = None`。
  - `commissure.py` 只 import 了 `depth_axis`，没有调用。
  - 触发变量 setback 来自 mask，不来自 depth。
- **gpt-image 画的口腔标签：是触发值的来源，但标签本身未见异常**。
  - `setback = 5.03` 量自 `performance/rim-profile-mask.png` 的 jaw 格；标签与照片吻合（`B/rim-profile-jaw-cell.jpg`：青色舌区对应照片里高而靠前的舌）。
  - jaw 格被固定裁切框截掉了下唇和大部分下牙（`P/bite_views.py:30-35` 对所有姿态用同一个 84×56 mm 框），黄色只剩 3622 px 的牙尖（阈值 230 px，通过）。
  - 是否“Nano Banana 就不会这样”：没有原版角色可对照，**不能归因给 gpt-image**。
  - arches-mask 的颜色不一致：未见它进入这条链路（setback / reach 不读 arches-mask），其对牙宽 / 弧线的影响未查。

### 10.7% 尺度放大（统筹补充项）
- 这条链路确实用到斜/侧相机的观测：`tongue.setback`、`teeth.profileDepth`、`jaw.openIncisor`、`jaw.glide`（chinZ 与上下门牙差）、`lips.cornerDepth`，以及 `jaw.hinge`（来自模型耳根几何）。
- 数值上解释不了：
  - setback 去放大后 4.63，仍被 13.4 的 clip 吃掉，结果与 base 逐项相同；
  - hinge 去放大后仍 5 个姿态命中；
  - `jaw.angle` 去放大前后都顶在 rot 上限 0.354（28.9/72.8 → asin 0.408；28.9/62.2 → asin 0.483）；
  - glide 修正 2.07 → 约 2.02，几乎不变。
- 局限：这是参数级敏感性，不是在修好 sculpt 尺度后的完整重拟合。10.7% 这个数本身我没有复核。

### 可行修法
1. **`sources/vesd/overrides.json` 写 `{"tongue.setback": 7.65}` 后重跑 fit + rebuild**。该字段可覆盖（`P/character_fit.py:240` editable，range [3.5, 17]）。不改 pipeline；要在 sources/vesd 新增一个文件 + 16 分钟重建。代价：舌比照片靠后约 2.6 mm；余量只有约 0.5 mm，LOD1/2 未单独验证。
2. **改 pipeline**：在 `lingual.reach` 之后加中线舌–牙龈的张口全程约束（例如把 `floor_clearance` 的采样从 `a ≤ 0.26` 扩到 1.0，或用牙龈舌侧壁给前拉量设上限）。要改 `P/lingual.py`，偏离原版。

---

## 顺带 1：`Tongue/path 1 peak tongueSweep.1.0`

**证据等级：实验证实**（与 Q4a 同一处接触）

- `tongueSweep.1.0` = `jawOpen = 1`、`tongueOut` 0 → 1/53 的第一段（`S/check_bite.py:79-89`）。
- 把对手面拆开重扫（`B/probe_glb_sweep.log`）：Face 0 段、Teeth 0 段、**Gingiva 1 段 (1, 0)**。即 `jawOpen = 1` 静态下那 26 对舌尖–下牙龈相交。
- 修好 Q4a 后预计消失：setback = 7.65 变体在 `jawOpen = 1` 静态为 0 对，但扫掠未在变体上重跑，这一句属推断。

## 顺带 2：`top/Face 3 peak manual.mouthSmileBoth 55`

**证据等级：现象定位为实验证实；归因为代码推断（未做重建实验）**

- 定位（`B/probe_glb_smile.log`）：
  - 上唇中线湿缘顶点（rest y ∈ [−0.3, 0.4]、z ∈ [−2.7, −0.3]）在原始 `mouthSmileLeft/Right = 1` 下平均移动 (−0.17, −2.13, −3.10) mm，擦进上中切牙 / 侧切牙唇面（唇面最前 z = −3.13，切缘 y = −2.63）。
  - 穿入：Both max 0.91 mm（中位 0.20）；Left max 1.85；Right max 1.30。
  - 只发生在 `manual.*`（裸 faceunit，`resolveMouth` 不加任何矫正通道）；拟合过的 `fit.full / laugh / gentle / closedSmile / stretch` 都是 0 对。
- 后处理敏感性：同一姿态把上牙整体后移 0.5 mm，三个姿态全部 0 对。
- 推断的来源：`teeth.anteriorAdvance = 7.572` = 先验 3.962 + 修正 clip(4.184 → **3.61 上限**)（`P/character_fit.py:249-261`）。修正由 `teeth.profileDepth = −1.913`（rim-profile / rim-oblique mask 量的上牙前缘）驱动，把牙列推到离唇原点只有约 3 mm。
- 10.7% 去放大后 profileDepth ≈ −1.73，修正仍顶 3.61，不改变结果。
- **未能确认**：为什么构建期的唇–牙接触求解（rebuild.log 的 `oral pressure by iteration`）没有覆盖裸 mouthSmile 单元；以及把 advance 调小后重建是否真的消除（唇形会随牙列重解）。
- 可试修法：`overrides.json` 把 `teeth.anteriorAdvance` 下调（如 7.0；editable，range [0, 10]）后重建。不改 pipeline，效果未验证，会同时移动下牙与舌的前伸目标，需与 Q4a 一起复测。

---

## 假设与没查到的

- 内存复刻用 `conform()` 读现成 `identity.json`，没有重跑 refit。依据是 Tongue/Gingiva 基线与 GLB 逐项一致、`spread` 阶段输出与真实构建一致。
- 变体实验只改一个 cfg / identity 值，没有重算 `jawSamples`、face shapes 或内颊 lining。hinge / glide / angle 变体因此只能当敏感性看。
- 没有任何原版（Nano Banana / Tripo）角色的构建产物可对照（proof/、tests/ 里没有 `sweptLining`、`jawSamples` 报告），所以“E 帧咬合牙”“舌高而靠前的 jaw 侧面”是否是 gpt-image 特有，**无法判断**。凡涉及上游模型的归因都只是推断。
- 没查：arches-mask 颜色不一致对牙宽 / 弧线的定量影响；LOD1/2 的逐项复算（只读了 verify-rest.log，同型）；10.7% 尺度修正后的完整重拟合。
- Q3 修法 1、Q4a 修法 1、smile 修法都**没有在重建上验证**。

## 证据文件

- 探针脚本：`B/probe_state.py`、`B/probe_vowel_e.py`、`B/probe_coordinate.py`、`B/probe_tongue.py`、`B/probe_glb_tongue.py`、`B/probe_glb_sweep.py`、`B/probe_glb_smile.py`
- 日志 / 数据：`B/probe_state.log`、`B/probe_vowel_e.log`、`B/probe_vowel_e.json`、`B/probe_vowel_e-zero-Teeth-Gingiva.log`、`B/probe_vowel_e-zero-Teeth-Gingiva.json`、`B/probe_coordinate.log`、`B/probe_tongue.log`、`B/probe_tongue.json`、`B/probe_glb_tongue.log`、`B/probe_glb_sweep.log`、`B/probe_glb_smile.log`
- 状态快照：`B/state-0-before-solve.pkl`、`B/state-1-before-spread.pkl`、`B/glb-section.npz`
- 图：`B/speech-frames.jpg`、`B/E-mouth-new.jpg`、`B/E-mouth-old.jpg`、`B/rim-profile-jaw-cell.jpg`、`B/rim-profile-plate.jpg`
- 既有输入：`./sources/vesd/identity.json`、`./exports/checks/contacts.json`、`./.cache/vesd/tongue-path-0.json`、`attempts/vesd/build/rebuild.log`、`attempts/vesd/resize-manifest.json`
