# vesd occlusion / eyes 失败根因调查（只查不修）

路径约定：`TC` = `.`，`RC` = `review/rootcause/occlusion`。

**一句话结论**：laugh / stretch 的 occlusion 失败不是嘴角窄，而是嘴张得太高（laugh 37.4 mm，约为原版先验 18.4 mm 的 2 倍），下唇缘掉出了检查脚本固定的 24×36 mm 取景窗。Depth Pro 起伏、gpt-image 口腔标签、sculpt 10.7% 尺度差都不是 laugh 失败的主因；主因是 gpt-image 画的 laugh / stretch 张口幅度（生图服务差异）。

没有改 `pipeline/`、`scripts/`、`web/`、`sources/vesd/`，没有跑 rebuild，没有出图或用 GPU。

---

## 1. Q4b：laugh / stretch 嘴角开口为什么"偏窄"

### 结论
- **量的是什么**：`corner_profile.section` 量的是侧视投影里"上下都有皮肤包住的空洞"从可见嘴角尖端向前连续延伸的水平长度。这个长度要 ≥ 8.5 mm（`INSET[-1]+0.3`），才能在距尖端 0.5–8.2 mm 的 8 个位置取到开口高度 gap 和 rise。它不是嘴宽。
- **为什么不够长**：检查窗以嘴角结点为中心，只看结点下方 19 mm（窗 24×36 mm，另有 `|y|<29` 裁剪）。vesd 的 laugh 张口太高，下唇缘在嘴角前方约 9–10 mm 处已降到结点下 20.8 mm，掉出窗底。"下方有皮肤"的条件不再成立，空洞前端被截断，只剩 4.6–8.4 mm。
- **张口来自哪里**：正面观测。laugh 口裂 37.44 mm、stretch 34.55 mm；原版 3 个训练角色的 laugh 中位数是 18.41 mm。用 landmark 独立量（不经过任何标签）laugh 内唇距 36.1 mm、stretch 36.0 mm，所以这是图里真实画出来的张口，不是测量假象。
- **三个嫌疑的判定**：
  1. Depth Pro 起伏：排除（fit 阶段有实验，build 阶段是代码推断，见第 2 节）。
  2. gpt-image 口腔标签：排除"把嘴角量窄"。标签量到的宽度、开口与 landmark 一致，rim-oblique 标签给出的嘴角开口反而比网格还大。
  3. 表情图本身：成立，但方向与原假设相反，是张得太开而不是不够开。
- **10.7% 尺度差（协调者补充）**：不是 laugh 失败的原因；对 stretch 的临界失败可能有不超过约 1 mm 的次要贡献，未经重建验证。
- **与适配无关的成分**：取景窗尺寸是原版写死的，隐含假设 laugh 不会张这么大。同一张网格上纯 `jawOpen ≥ 0.80` 也会跌破 8.5 mm，只是那些姿态不要求 gapMm。

### 证据等级
- 机制（下唇缘出窗导致 width < 8.5）：**实验证实**。
- 张口是 2 倍先验、且是图像本身的属性：**实验证实**（测量），对照是 `templates/motion-prior.json`（n=3）。
- "换成原版 Nano Banana 就不会失败"：**代码推断**。对照只有先验里 3 个角色的中位数，没有同一人物的重出图对比。
- 10.7% 尺度差不是 laugh 主因：**代码推断**，加导出网格上的几何敏感度实验（不是重建）。

### 关键数值

| 量 | vesd | 阈值 / 先验 | 出处 |
|---|---|---|---|
| ±90° 可见开口宽度，fit.laugh | 5.00 / 4.62 mm | ≥ 8.5 | `RC/p01/section-lod0.json` |
| 同上，fit.stretch | 9.00 / 7.25 mm | ≥ 8.5 | 同上 |
| 同上，fit.full（通过） | 9.25 / 9.38 mm | ≥ 8.5 | 同上 |
| laugh 正面口裂 | 37.44 mm | 先验 18.41（2.03×） | `identity.json` expressions；`motion-prior.json` motion.laugh.lips |
| jaw / A / surprise 口裂 | 33.40 / 26.42 / 26.85 | 22.31 / 17.88 / 17.43（约 1.5×） | 同上 |
| stretch 正面口裂 | 34.55 mm | 先验无此项 | 同上 |
| laugh 嘴宽比（相对中性） | 1.336 | 先验 1.262 | 同上 |
| laugh 下颌 excursion − control | +0.335 | 先验 −0.154，spread 0.075 | `identity.json` jawSamples |
| rim-oblique 量到的 laugh 嘴角开口 @8.2 mm | 22.88 mm | 先验 11.78（1.9×） | `RC/p07/rim.json`；`motion-prior.json` corners |
| LOD0 网格 laugh 嘴角开口 @8.2 mm（±47°） | 20.25 / 20.13 mm | — | `TC/exports/checks/occlusion.json` |
| lips.cornerDepth laugh（相对中性的后移） | −19.9 mm | 先验 −12.7 ± 1.9 | `identity.json`；`motion-prior.json` cornerTravel |
| jaw.angle | 19.43° | 先验 18.57 | 两处 clip 都顶到上限，见下 |

`jaw.angle` 的两个中间量都顶到上限：`opening` 被 clip 到 30（`TC/pipeline/character_fit.py:199`），`rot` 被 clip 到 0.354（`:200`）。

相关代码位置：
- `TC/pipeline/corner_profile.py:12`（INSET）、`:69-93`（section）、`:75`（宽度门槛）
- `TC/scripts/check_corners.py:199-206`（取景窗与"上下有皮肤"的 empty 定义）、`:223-224`（写 gapMm）
- `TC/pipeline/corner_check.py:205-209`（full / laugh / stretch 在全部 12 个视角都要有 gapMm）
- `TC/pipeline/fit_capture.py:18`（laugh prompt，没有限定张口幅度）、`TC/pipeline/extract.py:29`（stretch prompt："huge open mouthed joyous grin"）

### 实验
1. **拒绝原因复现**（`RC/p01_section_probe.py`）：所有缺 gapMm 的视角，拒绝原因都是 `width<8.5`。没有碰右边界、分裂列或面积不足。
2. **加高取景窗**（`RC/p03_window_probe.py`，结果 `RC/p03/window.json`）：窗底从结点下 19 mm 放到 45 mm、裁剪放到 60 mm 后，laugh / stretch / jaw 的所有失败视角都通过，宽度 9.6–13.0 mm。示意图 `RC/p03/fit.laugh-profile-wide.png`（绿框是原窗）。
3. **过渡序列**（同脚本）：`laugh.i`（full→laugh 混合）在 90° 的宽度，i ≤ 13（jawOpen ≤ 0.37）保持 9.4–9.6 mm，i ≥ 15–16 跌破 8.5。纯张口 `opening.i` 在 jawOpen ≥ 0.76–0.80 跌破。
4. **几何反事实**（`RC/p04_counterfactual.py`，结果 `RC/p04/counterfactual.json`）：在已摆姿态的 LOD0 Face 网格上绕嘴角结点缩放。

| 变体 | laugh 失败数 /12 | stretch 失败数 /12 |
|---|---|---|
| 原样 | 8 | 2 |
| y×0.903 | 6 | 0 |
| y×0.8 | 2 | 0 |
| y×0.7（口裂约 26 mm） | 0 | 0 |
| z×0.903 | 8 | 3 |
| z×1.107 | 6 | 1 |
| 整体×0.903 | 6 | 2 |

laugh 需要把开口高度降约 30% 才全过；任何方向的 10.7% 缩放都救不了 laugh。stretch 是临界的，开口降 10% 就全过。

### 10.7% 尺度差的检查
- **开口高度只受正面观测约束**。嘴宽和口裂来自 `observations.measure_cell`（lips-N-mask 加 landmarks），在按各自虹膜归一的正面空间里。检查用的毫米也是 IPD=62.5 归一（`TC/scripts/occlusion.py:43-52`；`fitting/index.json` 的 ipd=62.5）。网格嘴角结点间距 66.6 mm，对正面内口角 landmark 66.4 mm，一致。
- **嘴角深度受 oblique 约束，且混用了两个空间**。`returns.envelope` 用 `z=(cos47°·x_正面 − u_斜视)/sin47°`（`TC/pipeline/returns.py:114-124`）。u 在偏大 10.7% 的 calibration 空间，x 在正面空间，按公式推算会让 oblique 的 cornerDepth 额外偏深约 `0.107·x·cot47°`（laugh 约 3.4 mm）。同时有两种视角的姿态里，oblique 比 profile 深 3.9 mm（neutral）、4.7 mm（full）、8.5 mm（pucker），但 jaw 反而浅 2.7 mm，所以只算"方向大体一致"，不是证明。
- **laugh 没有 profile 观测**，这是原设计：rim-profile 只有 neutral / full / parted / jaw / pucker，先验的 `corners.laugh` 也只有 oblique。
- **两类观测在嘴角开口上有约 13% 的差**：oblique 目标 22.88 mm，对网格 20.25 mm，量级与尺度差相符。`corner_profile.refine` 想把网格往目标拉，修正量顶到 ±1.22 mm 上限（`TC/pipeline/corner_profile.py:234`；`.cache/vesd/performance-fit.json` 的 corners.laugh maxMm=1.221，残差 1.42/1.65 → 0.80/0.95）。
- **对检查的影响**：嘴角偏深等于把嘴部 z 向拉长，这对检查是有利方向（z×1.107 时失败减少）。refine 那 ≤1.22 mm 的加高是不利方向，但远小于 laugh 约 5 mm 的缺口；对 stretch（缺 0.75–1.25 mm）不能排除有次要贡献。
- 我做过一次"把 px→mm 比例改成 8.18"的 cornerDepth 重算，结果取决于锚点假设，**不作为证据**（数值留在 `RC/p07/rim.json` 的 `scaled` 段）。

### 嫌疑 2 的其他核对
- rim-oblique 的 laugh 标签与照片对齐良好（`RC/p07/rim-oblique-laugh.jpg`）。
- `oral_labels.lower_rim`（唯一按调色板红通道绝对值用 depth 的标签修补）在 vesd 所有表情上都没触发（`identity.json` 里 `archSplit=None`、`splitMask=False`）。

### 可行修法
1. **重出 laugh 和 stretch 图，把张口压到约 ≤ 25 mm。** 要连带重出 laugh-oblique、含 laugh / stretch 的 lips 与 rim plate 及其 mask / normal / depth，再 refit 和 rebuild（约 16 分钟）。代价是出图额度和一次 perception GPU。若要在 prompt 里写明张口幅度，需要改 `TC/pipeline/fit_capture.py:18` 和 `TC/pipeline/extract.py:29`；不改 prompt 只重抽则不保证结果。这是对症的修法。
2. **把检查窗改成随开口自适应**（`TC/scripts/check_corners.py:199-206`）。只改 `scripts/`，不动 `pipeline/`，代价小。但它改变了原版验收口径，而且只解决"量不到"，过大的开口在别的检查里（bite 的舌穿牙龈、surface）仍可能出问题。

---

## 2. depth 消费点盘点

### 结论
- 几何上起作用的 depth 消费点，绝大多数先经 `multifit.depth_scale` 做逐视角仿射标定，起伏量纲被吸收。vesd 的标定斜率 a 为 205–678 mm/m，相当于起伏是模型的 1.5–4.9 倍。
- 把副本里全部 29 张 depth 图的起伏减半后重跑 fit：斜率 a 精确翻倍，depthConfidence 变化 ≤ 0.03；`lips.*`、`jaw.*`、`expressions.*` 变化 < 0.002 mm；嘴部顶点变化 < 0.011 mm。超过 0.5 mm 的变化只有 121 个顶点，全在耳廓。
- 真正带偏 vesd 的不是 2 倍起伏，而是**白色背景被解码成 50 m**：它让 above 视角置信度归零，也让 `commissure` 的 depth 项顶到上限后失效。
- `pinna_relief.py:38` 的 `a>240` 门槛说明原版预期的 depth 起伏本来就比公制夸张 4 倍以上，所以 Depth Pro 的"2 倍"相对原版预期并不异常（代码推断）。

### 证据等级
- fit 阶段对起伏量纲不敏感：**实验证实**。减半会让调色板量化变粗（0.7 m 处约 3.3 mm 一级），这是混杂因素，但只会放大差异，不影响"嘴部不变"的结论。
- build 阶段的消费点（expression_fields、orbital_volume、commissure、tongue.dorsum、pinna_material）：**代码推断**，未重建验证。

### 盘点表

| 位置 | 读什么 | 用法 | vesd 实际情况 |
|---|---|---|---|
| `multifit.py:35-49` `depth_axis` | 调色板 → −米 | 解码器 | 白底解成 −50 m |
| `multifit.py:51-64` `depth_scale` | — | IRLS 仿射标定；质量 = 误差项 × (a>0) × Pearson 相关项 | 相关项不稳健，1 个离群点可归零；`std<.002` 是绝对平坦门槛 |
| `multifit.py:122, 260-270` | `depth.png`、`scan/*-depth.png` | 标定后用，权重 `.023·reliability` | 12 个视角 q=0.60–1.00；above q=0 |
| `expression_fields.py:37, 203-208, 213-223` | `performance/<表情>[-oblique]-depth`、`lips-N-depth`、`rim-*-depth` | 标定后用，dz clip ±3 | laugh：frontal 0.996、detail 0.976、rim-oblique 0.253（`.cache/vesd/performance-fit.json`） |
| `orbital_volume.py:95-97, 127-130` 及 `curvature` | `depth.png`、`performance/<表情>-depth` | 标定后用 | depthTrust 0.99–1.0（`.cache/vesd/eyelid-volume.json`） |
| `pinna_relief.py:36-39` | `scan/ears-depth` | 标定后用；另有绝对门槛 `a>240 → conf=0` | 20° 视图 a=210 / 187 通过；84° 视图相关≈0 → 0 / 0.16。减半后 a=418 被拒 |
| `pinna_material.py:101, 149-152` | `scan/ears-depth` | 标定后用 | build 阶段，未测 |
| `auricle.py:78`，`contour` `:38-50` | `scan/west-depth`、`east-depth` | 相对：按 70 分位归一 | 减半后变化 ≤ 0.2 mm |
| `portrait_contour.py:70, 76, 84` | `depth.png` | 位置取 argmax（相对）；置信度 `ramp(.00015,.002,fall)` 按绝对米 | chin support=1.0 饱和；减半后残差变化 < 0.003 mm |
| `oral_fields.py:25-26`，`estimate_relief` `:73-87` | `arches-depth`、`mouth-study-depth` | 相对：归一化相关加重定标 | depthAgreement 0.56–0.64；减半后个别跌到 0.11（量化） |
| `commissure.py:24, 46-48` | `performance/{gentle,full,laugh}-depth` | 半绝对：`sigma=clip(std(rel),.004,.17)` | 顶到上限 0.17，见下 |
| `tongue.py:72`（dorsum） | `mouth-study-depth` | 相对，下限 0.004 m | build 阶段 |
| `tongue.py:168`（roll_evidence） | `lips-N-depth` | 绝对门槛 `<.055` m，只用于剔样本 | laugh / stretch 两条 trace 都保留 |
| `tongue.py:242`（cleft） | `lips-N-depth` | 相对，下限 0.003 m | depthScore 0.07–0.17 |
| `vermilion.py:259-261` | `lips-N-depth` | 不用（只取 normal） | — |
| `oral_labels.py:186-242`（lower_rim），经 `observations.py:204, 218` | `lips-N-depth` 的原始红通道 | 绝对调色板：`d>=190`、`shade>11`（`:224-226`） | 未触发 |
| `returns.py:20` | — | 只 import `depth_scale`，未使用 | — |
| `hair_field.py:141-150` | `hair-depth` | 标定后用 | vesd 没有 hair plate，未执行 |
| `review.py:71-75` | identity 里的 depthConfidence | 只出报告 | 产生 above 的 inspect 条目 |
| `bite_views.py:50`、`oral_capture.py:66`、`fit_capture.py:72,124`、`extract.py:11,31-37`、`pinna_capture.py:85`、`capture_set.py`、`retry.py`、`workflow.py`、`presenter.py`、`fitdata.py:111`、`hair_volume.py:74` | — | 只排队、校验或写出，不做数值消费 | — |
| `scripts/pixel_fields.py`、`scripts/field_study.py` | — | 工具脚本，未确认是否在 build / verify 路径上 | 未查 |

（表中文件均在 `TC/pipeline/` 下，除最后一行。）

**commissure 顶到上限的细节**：固定像素区域 `rel[1150:1630, 600:1450]` 里有 1.5–2.1% 的白底，`std(rel)` 是 1.25–1.34 m，sigma 被 clip 到 0.17。真实鼻唇沟起伏的 |rel| 95 分位只有 6–13 mm，所以 depth 项贡献约 0.006–0.013（亮度和法线项的量级是 1），等于失效。stretch、closedSmile、compress、anger、neutral 没有对应的 `performance/<表情>-depth.png`，depth 项本来就不参与。它是否影响嘴角附近的颊垫形状，未验证。

**scan 视图的标定空间**：这些仿射标定的目标 z 是模型 z，也就是协调者指出的偏大 10.7% 的空间。因为是逐视角仿射，尺度差被斜率 a 吸收，不影响置信度。

### 可行修法
1. **桥接层不要把背景画成纯白，改成从主体边缘向外延拓深度。** 可以改 `TC/scripts/fleet_perception_remote.py`，或在本地对现有 PNG 做"解码 → 外扩 → 重编码"并更新 receipt 的 sha。不用 GPU，不改 `pipeline/`。预期 above 置信度从 0 恢复到约 0.86，commissure 的 sigma 不再顶上限。前提是原版 depth 图的背景不是纯白，这一点我没有对照证据。
2. **把 `depth_scale` 的相关系数换成稳健版本**（`TC/pipeline/multifit.py:63`）。要改 `pipeline/`，偏离原版，不优先。

---

## 3. `scan/above-depth` 的 depthConfidence = 0.0

### 结论
不是反向，不是平坦，也不是真的不相关。5569 个采样顶点里有 1 个落在白色背景上，被解码成 −50 m，把 Pearson 相关系数从 0.951 拉到 0.159（低于 0.3 的下限），质量乘积归零。

### 证据等级
**实验证实**。

### 证据
- `RC/p05/depth_scale-baseline.json` 里 key=above 的记录：
  - 斜率 a = 336.2（正向，符号项 = 1）
  - 误差 5.70 mm（误差项 = 0.82）
  - rawStd = 0.517 m，背景占比 0.00018（即 1/5569）
  - Pearson = 0.159（相关项 = 0）
  - 去掉那 1 个点后：Pearson = 0.951，质量 = 0.861，a = 378
- 判定公式在 `TC/pipeline/multifit.py:63`。
- 其余 12 个视角背景占比都是 0。
- 后果：above 视角的 depth 行权重为 0（`multifit.py:269`）；法线和轮廓约束仍在。它与颅顶尖锥是否有关，我没有查。
- 在副本上跑的基线 refit 与原 `identity.json` 逐字段一致（8311 个叶子只有 `subject` 不同），所以探针结果可以代表原构建。

### 可行修法
同第 2 节的两条。

---

## 4. 顺带：eyes 的 wink 74° 可见性

### 结论
这是一次临界失败。左眼在 compress 姿态眨到 95% 时，剩余眼裂在 74° 视角下断成 3 块：主块 2.547 mm²，卫星块 0.297 + 0.078 = 0.375 mm²，超过限值 0.35（24 像素对 22.4 像素，1 像素 = 1/64 mm²）。q=0.9 和 q=1.0 都没有卫星块；右眼同条件是单块 4.11 mm²。归因**未能确认**。

### 证据等级
- 现象定位：**实验证实**（`RC/p08_eye_probe.py`，`RC/p08/eyes.json`，图 `RC/p08/wink-compress-Left-74.png`）。
- 归因：**未能确认**。

### 线索（不是结论）
- `identity.json` 的 `eyes.profileOpening = [56.0, 36.2]` mm²，左右差 55%。来源是 `scan/east-mask` 和 `scan/west-mask`，也就是 SegFormer 对 gpt-image 侧视图的分割。
- `.cache/vesd/socket-profile.json`：左眼 guide 36.2 → final 29.7，右眼 56.0 → 38.5。
- 睁眼侧视可见面积也不对称：74° 时左 48.5、右 68.7 mm²（`TC/exports/checks/eye-coverage.json`）。
- 这个不对称与左眼卫星块之间的因果，我没有做排除实验。

### 可行修法
1. 先看 `sources/vesd/scan/west-mask.png` 与 `east-mask.png` 的眼部分割为什么差 55%。如果是分割或 west 视图本身的问题，重跑或重出 west 后 refit 和 rebuild。不改 `pipeline/`。
2. 不建议放宽 0.35 的限值，那是改验收口径。

---

## 假设与没查到的东西

**假设**
- `templates/motion-prior.json` 的 ivar / mara / ren 是原版服务（Nano Banana + Tripo）产物，且用的是同一份 prompt。我没有独立核实。
- 过渡序列里"i=13 对应口裂约 25.6 mm"是线性插值估计。
- 几何反事实是对导出网格做刚性缩放，不等同于重建后的结果。
- "检查窗高度是原版写死的"基于本仓库是原版复刻，我没有对照上游仓库。

**没查到 / 没做**
- 没有其他角色的构建产物，无法同条件对照原版角色在这项检查下的余量。full 的余量只有约 0.8–0.9 mm（9.25–9.38 对 8.5）。
- smile 类姿态里可见尖端在嘴角结点前方 3.6–4.6 mm，这吃掉了窗口余量；它是否正常，没有对照。
- `lips.cornerDepth` 偏深对最终网格的实际影响（`returns.turn` 有 clip −8 / +5.4，`returns.py:231-232`）需要重建才能确认。
- build 阶段各 depth 消费点没有做减半实验。
- LOD1 / LOD2 只读了报告确认同型，没有单独跑探针。
- 原版 depth 图的背景是什么样，没有样本。

**副本状态**
- `TC/sources/vesd-probe-occl` 和 `TC/.cache/vesd-probe-occl` 保留，已恢复为与 vesd 完全一致（`diff -rq` 无差异）。
- 减半实验用的 depth 图存在 `RC/p06_halved_depth_pngs/`，清单在 `RC/p06_halved_files.json`。

## 证据文件索引（均在 `RC/` 下）

| 文件 | 内容 |
|---|---|
| `p01_section_probe.py`、`p01/` | section 拒绝原因复现，各姿态各视角掩膜图 |
| `p02_expr_sheet.jpg` | laugh / stretch / jaw / full 及侧视表情图拼图 |
| `p03_window_probe.py`、`p03/` | 加高取景窗、过渡序列、逐列皮肤边界 |
| `p04_counterfactual.py`、`p04/counterfactual.json` | y / z / 整体缩放的几何反事实 |
| `p05_refit_probe.py`、`p05/` | 副本 refit 加 depth_scale 调用日志（baseline 与 halved） |
| `p06_halve_depth.py`、`p06_halved_files.json`、`p06_halved_depth_pngs/` | depth 起伏减半 |
| `p07_rim_probe.py`、`p07/` | rim 标签叠图、cornerDepth、侧视嘴角目标 |
| `p08_eye_probe.py`、`p08/` | wink.compress 眼裂分量 |
