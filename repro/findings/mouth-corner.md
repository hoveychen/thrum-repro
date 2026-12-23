# vesd 嘟嘴嘴角暗斑 / mouthFunnel 自交 调查回报

只查不修：没改 pipeline/、scripts/、web/、sources/vesd/ 下任何文件，没跑 rebuild/build/create/fit，没出图。本地查看器在 5191 端口起过一次（只读），已停。探针和产物都在 `review/rootcause/mouth-corner/`（下文简称 `MC/`）。

## 一句话结论

暗斑既不是贴图也不是几何，而是查看器皮肤着色器里的口腔遮蔽项（`web/oral.js:140-152`，原版代码，git 无改动）在嘴角大幅内收时，在嘴角外侧的脸颊皮肤上画出的一段暗红。它和 `manual.mouthFunnel` 的自交不是同一处，也不是同一成因。驱动暗斑的输入是正面嘟嘴照 `performance/pucker.png` 本身：嘴宽收到约 2/3。

---

## a. 暗斑是贴图问题还是几何问题

**结论：都不是。是 Beauty 着色里的解析遮蔽项，画在原本位于嘴角外侧约 7 mm 的脸颊皮肤上。**

**证据等级：实验证实。**

暗斑位置（在查看器里把 Face 顶点投到屏幕后反查，`MC/a09_spots.json`）：

| | 顶点 | UV | 静止位置 mm | 嘟嘴后位置 mm | 位移 mm |
|---|---|---|---|---|---|
| 左暗斑 | v542 | (0.4273, 0.6868) | (-35.4, 1516.4, 149.5) | (-29.2, 1517.4, 159.0) | (6.2, 1.0, 9.5) |
| 右暗斑 | v2154 | (0.5727, 0.6868) | (36.1, 1516.1, 149.9) | (30.7, 1517.4, 158.9) | (-5.4, 1.3, 9.0) |
| 左嘴角 | v431 | (0.4563, 0.6873) | (-28.2, 1518.1, 151.5) | (-17.7, 1517.2, 163.0) | (10.5, -0.9, 11.5) |

嘴角顶点正常内收了 10.5 mm；这块脸颊皮肤被带到了"原嘴角"的屏幕位置。

查看器消融（同一嘟嘴峰值，每次只改一个变量；对照图 `MC/b01_sheet_layers.jpg`、`MC/b02_sheet_geometry.jpg`、`MC/b03_sheet_rim_experiment.jpg`，同像素取色 `MC/a19_spot_samples.json`）：

| 实验 | 暗斑 | 暗斑像素 / 上方皮肤 的 RGB 比 |
|---|---|---|
| Beauty 基线 | 有 | (0.84, 0.70, 0.68) |
| Albedo 视图 | 无 | (1.03, 1.06, 1.09) |
| Clay 视图 | 无 | (0.91, 0.91, 0.91)，无色偏 |
| 关掉 labial 图集 | 有 | (0.82, 0.65, 0.61) |
| 嘟嘴几何 + neutral tile | 有 | — |
| neutral 几何 + pucker tile | 无 | — |
| 去掉 `__pucker` corrective，或只给 `mouthPucker=0.92` | 有 | — |
| 只把口腔剖面 uniform `rim[i].z` 在嘴角外侧（\|x\|>17.6）改成 -100，几何和贴图不动 | **消失** | (1.02, 1.06, 1.09) |

- **贴图排除**：暗斑 UV 处 base 是普通肤色 (208,148,108)，pucker tile 是 (211,152,115)，与脸颊参照 (210,151,115) 一样。离线按着色器公式合成的 albedo 渲染也没有暗斑（`MC/a05_row_neutral__pucker__puckerBaseOnly__puckerGeoNeutralTile__neutralGeoPuckerTile.jpg`）。
- **动态层排除**：嘟嘴时 `expression`、`strainWeights` 全为 0（`MC/viewer/meta.json`），wrinkles/strain 没参与。
- **几何排除**：Clay 无暗斑；口腔 lining 只在唇缝露出 55 px，不在暗斑处；嘟嘴定格姿态自交 0 对（见 b）。

机制（`web/oral.js`）：
- `oral.js:31-37` 的 `sample()` 在唇缘折线端点之外直接返回端点值，于是嘴角外侧的"唇缘"被外推成一条过嘴角的水平线。
- `oral.js:142-147`：`occlusion = (1-smoothstep(0,3.8,proximity)) * interior * limits`。`limits` 在 \|x\|<25 时为 1，到 37 才衰减到 0（`oral.js:145`，写死的常数，单位是瞳距归一到 62.5 mm 的 mm）。
- `oral.js:149-151`：嘴角 5–12 单位以内由 `turn` 换成贴着唇缘的 `wet` 项，12 单位以外退回原始 `occlusion`。
- `oral.js:152`：`outgoingLight *= mix(1, (.48,.27,.25), …)`，正是暗红色偏。

静止时嘴角在 \|x\|=25.6，12 单位以外已到 37.6，`limits`=0，看不到。嘟嘴时嘴角收到 \|x\|=16.0/17.1，12 单位以外是 \|x\|≈27–28，`limits` 仍有 0.85–0.92，于是留下一段孤立的暗红。

我在 Python 里复刻了这一项（`MC/p12_shader_replica.py`、`MC/a12_shader_replica.json`、`MC/a12_occlusion_pucker.png`）：预测峰值在口腔坐标 (-27.1, 0.2, -7.1) / (28.0, 0.2, -6.6)，与截图反查的 (-26.4, 0.3, -6.7) / (28.4, …) 吻合；预测左侧更暗，也与截图一致。强度随嘟嘴量单调上升（`MC/b04_sheet_pucker_ramp.jpg`）：`mouthPucker` 0.3 看不到，0.6 隐约可见，1.0 明显。

**可行修法**
1. **改 `web/oral.js`**（不改 pipeline/，不用重建）：对落在唇缘折线端点之外的采样（`oral.js:60-66`）把 z 推远，或让原始 `occlusion` 随"超出当前嘴角的距离"衰减。上表最后一行就是这个改法的 uniform 级验证：暗斑消失，唇部观感不变。代价：动的是所有角色共用的原版着色器；静止时嘴角外侧本来就有的极淡阴影（峰值系数 0.07）也会没掉；`tests/` 里有没有钉住这段行为的测试我没查。
2. **换一张收得没那么窄的嘟嘴照重新拟合**（不改代码）：要重出嘟嘴的正面/斜侧/侧面图和对应 mask，再 fit + rebuild 16 分钟；而且是靠降低表情幅度绕开着色器的假设，不治本。

---

## b. 暗斑和 `manual.mouthFunnel` 左嘴角自交是不是同一处、同一成因

**结论：不是同一处，也不是同一成因。二者只共享一个上游条件：圆唇姿态里嘴角大幅内收。**

**证据等级：实验证实**（位置和机制不同）。"共享上游条件"对暗斑是实验证实，对自交只有代理实验。

- **位置不同**：我用自写的三角形相交检测在 lod0 上复核（`MC/p13_selfx.py`、`MC/a13_selfx.json`）。`mouthFunnel=1` 时 4 对，中心在口腔坐标 (-13.03, -1.91, +0.78)，换算后与 check_surface 的 (-13.3, -70.5, 18.4) 和 margins 的 extent 是同一点。它在 funnel 嘴角 (-17.9, -1.8, -5.8) 内侧 5 mm、前方 6.6 mm 的唇体上，是上唇和下唇在开口外端互相穿过。暗斑在 (-26.4, 0.3, -6.7) 的脸颊皮肤上，相距约 15 个单位。
- **机制不同**：只改 rim uniform 就能去掉暗斑，此时几何（包括自交）没变。
- **嘟嘴定格姿态自交 0 对**，而暗斑在这个姿态最强。
- **funnel 的自交是临界量级**：权重到 0.9855 才出现（`MC/a15_selfx_whatif.json`），margins 报的范围只有 0.31 × 0.04 × 0.64 mm，且只在左侧。
- **扫掠失败是另一类**：静态复核 `pucker→anger` 第 6–28 步、`pucker→compress` 第 4–32 步有自交（报告是 5–28、3–32），位置在两侧 \|x\|≈12–15.5，是两个闭唇姿态混合中段上下唇卷互穿；`pucker→M`、`closedSmile→pucker` 为 0（`MC/a14_sweep_static.json`）。

**可行修法（自交）**
1. `mouthFunnel` 单通道：在 pipeline 里给该通道加一步唇缘不相交约束，或把通道幅度略收（代理实验里 x 或 z 缩 10% 即 0 对）。要改 pipeline/（`solo.py` / `anatomy.py` 一带）并 rebuild。
2. 扫掠自交：根因我没查到，给不出有依据的修法。

---

## c. 由哪个观测或输入驱动

### 暗斑

**结论：由正面嘟嘴照的嘴宽驱动，着色器常数是另一半原因。各项适配嫌疑对暗斑都可排除。**

**证据等级：实验证实**（驱动量是嘴角内收量）；"原版角色是否也会出现"**未能确认**。

驱动链：
- 嘴角 x 只来自正面观测：`articulation.py:197,213`；宽度来自 `observations.py:71-81` 对 lips mask 的测量，坐标经 `observations.py:209-214` 归一到 front 自身 landmark。
- `identity.json` 的 `expressions.pucker.mouth`：width 34.46，left -16.96，right 17.51；neutral 是 51.18，即收到 67%。`alignmentMm` 0.40、`obliqueMm` 0.46，在所有表情里属最小一档，不异常。
- `mouthPucker` 通道直接取拟合后的嘟嘴姿态（`solo.py:28,72-73`），所以导出网格的嘴角在嘟嘴时到 \|x\|=16.0/17.1（`MC/viewer/meta_rim.json`）。
- 敏感性（着色器复刻）：嘴角内收量按 1.0 / 0.8 / 0.6 / 0.4 / 0.2 缩放，离体暗斑峰值系数是 0.78 / 0.66 / 0.51 / 0.35 / 0.22（neutral 0.07）；前突量缩到 0.5 倍只从 0.775 变到 0.764。**暗斑只对内收量敏感，对深度几乎不敏感。**

| 嫌疑 | 对暗斑的结论 | 证据 |
|---|---|---|
| gpt-image 口腔标签 | 排除 | 关 labial 暗斑仍在。lips-1-mask 的 pucker 格贴回照片对位良好（`MC/a18_mask_overlay.jpg`）；mask 测得嘴宽 34.66 mm，比 MediaPipe 嘴角距 31.53 mm 还宽 3 mm，方向相反（`MC/a18_mask_vs_landmarks.json`） |
| 尺寸迁移 / 只换算 box 的 plate | 排除 | 同一张叠图：pucker、neutral、U、O 的 mask 经换算后的 box 都对齐；pucker 与 front 的虹膜间距 513.8 / 517.8 px 一致（`MC/a11_landmark_widths.json`） |
| Depth Pro 起伏约 2 倍 | 排除 | 暗斑对 z 不敏感；正面嘟嘴没有 depth 图输入（目录里只有 `pucker-normal.png`） |
| speech 帧补边 | 排除 | 嘟嘴照不是 speech 帧。附带核对：M 帧 nasion→鼻下 / 瞳距 = 0.807，front = 0.806，没有纵横比失真（`MC/a20_speech_aspect.json`） |
| 嘟嘴照嘴角检测跑偏 | 排除 | landmark 61/291 正落在撅起的唇两端（`MC/a11_landmark_overlay.jpg`）。照片本身就是很用力的嘟嘴：正面嘴角距 31.5 mm（neutral 49.7），侧面下唇前突 89 px |
| sculpt 空间放大 10.7% | 排除 | 嘴角宽度不经 `calibration`；前突量按 1/1.107 缩小后，峰值系数 0.775 → 0.772 |

关于"原版就如此"：`web/oral.js` 无改动（`git status` 只有 `pipeline/banana.py`、`templates/master.blend`），触发条件是写死的常数。按代码推断，任何角色嘟嘴时嘴角收到 \|x\|≲20 都会出现。但本地没有任何原版角色资产（`web/public/characters/` 只有 vesd，`proof/59-expression-blends/` 只有 README），所以**"原版角色也有暗斑"和"gpt-image 的嘟嘴比 Nano Banana 更用力"都只是推断，没有对照证据**。

### mouthFunnel 自交与扫掠自交

**结论：未能确认由哪个输入驱动。**

**证据等级：未能确认**（只有代码阅读和代理实验）。

- `mouthFunnel` 通道 = 0.49·U + 0.37·O + 0.14·pucker 三个拟合姿态的合成（`solo.py:24,72-73`），再叠 `anatomy.py:74-105` 的修正。U、O 来自 speech 帧。
- 圆唇姿态唇缘前突量 77% 来自侧面嘟嘴照：`articulation.py:229-232` 用 `profiles.pucker.projectionDeltaMm`（上唇 9.37、下唇 12.04 mm），该值在 `character_fit.py:34-35,78-80` 用 `calibration(fit,'west')` 的 px/mm 换算。斜侧观测的权重只有 0.23×0.34≈8%（`articulation.py:220-226`）。
- 代理实验（直接缩放导出网格的 morph 位移，**不等于重跑 pipeline**，`MC/a15_selfx_whatif.json`）：funnel 的 4 对在 z÷1.107 或 x÷1.107 下都变 0；扫掠自交基本不变（pucker-compress 第 19 步 20 → 20，pucker-anger 第 18 步 18 → 16）。所以扫掠自交不是尺度问题。
- 嘟嘴的嘴角深度估计被原版代码的范围门挡掉：`returns.py:124` 只接受 -46<z<-9，vesd 测得侧面 +0.38、斜侧 -8.08，所以 `lips.cornerDepth` 里没有 pucker，`returns.py:220-221` 的 `turn()` 对嘟嘴直接返回。这说明这张嘟嘴照超出了原版代码预期的范围；它是否导致扫掠自交属于推断，没做实验。

### 对 10.7% 尺度问题的专门回答

1. **嘴角宽度**只由正面观测决定，不是正面与斜/侧共同决定。
2. **前突量**主要由侧面观测决定，走 `calibration` 相机。
3. `alignmentMm` / `obliqueMm` 看不出尺度矛盾：二者都是各自视图内相似变换配准后的残差（`observations.py:210,250`），整体比例被配准吸收了。嘟嘴的 0.40 / 0.46 既不支持也不否定 10.7%。
4. **我的独立核对不支持"侧面观测大 10.7%"**（`MC/p17_profile_scale.py`、`MC/a17_profile_scale.json`、`MC/a17_profile_outline.jpg`）：
   - `scan/west.png` 轮廓上 鼻尖→颏下 / 鼻尖→口裂 / 口裂→颏下 与 front.png 同名 landmark 纵向距离之比是 0.888 / 0.862 / 0.910，均值 0.887。
   - 若标定的 7.39 px/mm 在 front 归一的 mm 下是对的，应为 0.892；若偏大 10.7%，应为 0.988。
   - 换成 mm：鼻尖→颏下 west 按标定是 71.2 mm，front 按虹膜是 71.5 mm。
   - `scan/face.png` 的同一比值是 0.969，它才是和标定差 8.6% 的那张。
   - 斜侧图的 MediaPipe 纵向比是 0.91（left30）、0.915（obliqueLeft）、0.87（left60），也更接近 0.892（`MC/a16_scale.json`）。
   - 局限：轮廓点和 MediaPipe 点混用，粗估误差约 ±3%，MediaPipe 在偏航下的纵向偏差没标定。但 0.887 与 0.988 的差距远大于这个误差。建议协调者复核"所有走 calibration 的观测都大 10.7%"是否只对 `scan/face.png` 成立。
5. 无论 10.7% 是否成立：暗斑不受影响（实验证实）。funnel 那 4 对处在临界点，前突量少 10% 就会消失（代理实验）；但我没有证据说侧面前突量确实偏大。

---

## 我做过的假设

- 查看器截图时嘴部没有骨骼姿态影响（move=0，与 `shoot.py` 一致）。
- 着色器复刻只实现了 occlusion 和 `turn`/`wet`，没实现后面的 contact、回光等小项；用截图位置和左右明暗次序做了校验。
- 自交检测是我自己的静态三角形相交，不是 check_surface 的 Blender BVH 和扫掠检测；位置一致，步数各少 1 步。
- "口腔坐标"指以 `asset.json` 的 `oralLight.originMeters` 为原点、乘 `unit`=915.58 的单位（瞳距归一到 62.5 mm）。导出模型瞳距是 68.26 mm，所以该单位比导出米制小 8.4%。

## 没查到的

- 原版角色（Ivar/Mara/Ren/Orla）嘟嘴时有没有同样的暗斑、嘴角收到多少：本地没有资产。
- 扫掠自交的根因：只定位了位置和步数，没查 `poses.js` 的 contactPaths 混合与 `lip_seal.py` 只在定格姿态求封闭之间的关系。
- funnel 自交只出现在左侧的原因（拟合里嘟嘴左嘴角内收 9.1 mm、右 7.6 mm，是否相关没验证）。
- Depth Pro 起伏和 `commissure.py`、`oral_labels.py` 里的绝对量对自交的影响：没做实验。
- 没在副本上重跑 fit 做输入替换实验，所以自交的输入归因停在代理实验。

## 顺带发现（不在本题范围）

- `expressions.M.mouth.width` = 61.9 mm，而 M 帧 MediaPipe 嘴角距只有 51.2 mm；lips-2-mask 的 M 格比 landmark 左侧宽 7.0 mm、右侧宽 4.4 mm，`maskLandmarkError` 2.95、confidence 0.64。M 姿态会进 `mouthClose` / `mouthPress` 通道（`solo.py:25,29`）。

## 主要证据文件（均在 `MC/` 下）

- 消融对照图：`b01_sheet_layers.jpg`、`b02_sheet_geometry.jpg`、`b03_sheet_rim_experiment.jpg`、`b04_sheet_pucker_ramp.jpg`；原始截图和 uniform 记录在 `viewer/`。
- 暗斑定位与取色：`a09_spots.json`、`a19_spot_samples.json`。
- 着色器复刻与敏感性：`a12_shader_replica.json`、`a12_occlusion_*.png`。
- 自交复核：`a13_selfx.json`、`a14_sweep_static.json`、`a15_selfx_whatif.json`。
- 输入核对：`a11_landmark_overlay.jpg`、`a18_mask_overlay.jpg`、`a17_profile_outline.jpg`、`a16_scale.json`、`a17_profile_scale.json`、`a20_speech_aspect.json`。
- 探针脚本：`p01`–`p18`、`glb.py`、`rast.py`。
