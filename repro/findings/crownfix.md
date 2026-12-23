# 修颅顶尖锥：路径探针与代价核算（调查子任务落盘，2026-12-19）

单位 mm（按各图自身虹膜间距 = 62.5 定标，眼线为 0）。脚本、数值、图都在本目录；试样原图在 `attempts/vesd/crown-probe/`。
sources/vesd、pipeline/、web/ 未改；实验都在副本 `sources/vesd-crownfix-probe*` 上（已删）。

## 1 决定 biasMm 的量
- sculpt 定标只来自 `sculpt.points.json`（`conform.py:429`），`target-*.jpg`、`cameras.json` 由 sculpt + 模板决定，不读 front 像素（`views.py:25`、`cameras.py:57-62`、`conform.py:432-434,498`）。
- front 只通过自己的虹膜定标进入 fit。所以 biasMm ≈ sculpt 的（头顶高 / 瞳距）− front 的（头顶高 / 瞳距）。
- 静态量测 `c02_static.json`（MediaPipe + 轮廓）：

| 图 | 瞳距 px@2048 | 瞳距/眼线处头宽 | 头顶高 | 眼线处头宽 | 距顶 10/20/30 宽 | 鼻尖 / 颏下 |
|---|---|---|---|---|---|---|
| 旧 front.png | 517.8 | 0.391 | 95.0 | 159.8 | 67.7/93.1/111.3 | −36.8 / −108.3 |
| scan/face.png（候选 a） | 511.4 | 0.387 | 95.7 | 161.6 | 66.2/92.2/109.5 | −36.2 / −106.4 |
| scan/target-face.jpg（sculpt 正交） | 461.0 | 0.353 | 108.0 | 177.1 | 65.9/95.9/115.4 | −36.3 / −109.3 |
| 试样 b1 | 461.6 | 0.360 | 107.4 | 173.5 | 66.1/93.2/112.5 | −36.5 / −108.7 |

- scan/face.png 的头壳像素贴住了引导图，但 gpt 把五官按旧 front 的比例画大了（瞳距 511 px，对引导图 461 px），按瞳距定标后头壳和旧 front 一样小。

## 2 fit 实验（`c03_stages.py` + `c04_render_stages.py`，口径同 rootcause 的 p03/p04）
| | 基线 vesd | 候选 a（front=scan/face.png） | 候选 b1（新 gpt 图） |
|---|---|---|---|
| vault.ceiling.biasMm | 12.45 | 11.57 | **0.119** |
| 最终顶高；距顶 10/20/30 宽 | 106.0；49/74/95.5 | 104.5；50.2/77.0/97.2 | 107.2；67.5/95.0/113.5 |
| crown_curve | accepted | accepted | 不触发 |
| frame.acceptedFraction / crownMm | 0.14 / −5.12 | 0.14 / −5.18 | 1.0 / +2.28 |
- sculpt 点云：107.5；65.2/95.0/115.0。数值 `p04_*_metrics.json`，叠图 `p04_*_overlay.png`、`p04_*_strip.png`，identity 快照 `identity-B0/B1/B2.json`。
- b1 的其余配准（`c08_base_vs_B1.json`）：各视图轮廓误差 front 1.58→0.74、face 7.43→2.90、back 4.73→0.94、above 3.35→1.00、below 3.63→0.97；above depthConfidence 0.86→0.94；portrait chin 0.34→0.29（support 1.0）；耳 before 11.0→10.7。
- 变差：侧视 depthConfidence west 0.81→0.60、east 0.86→0.65、left60 0.94→0.73、right60 0.60→0.33（review.py:73 的 inspect 阈值 0.55）；castingContour 由 applied 变为不 applied。
- 解剖量漂移：cranium.width 140.6→149.3、cranium.height 212.8→217.5、jaw.width 105.1→111.0、chin.width 58.1→61.5、lips.width 51.1→54.5。

## 3 其他图不重出时
- 表情图靠眼眶稳定点做相似变换对到 front（`observations.py:14,29-41,209-216`），取景和尺度差被吸收，fit 不报错。alignmentMm 0.1–2.0 → 0.6–2.0（`c05_identity_diff.json`）。
- 但稳定点里有脸侧缘 127/356，新 front 上该宽度 133.2→140.4，对齐尺度中位数 0.995→1.023（去掉这两点后 1.002→1.005）：**表情在毫米上被放大约 2.9%**（`c06_align_scale.json`）。
- lips-0 / eyes plate 的 neutral 格直接裁自 front（`oral_capture.py:11,14-30`、`eye_capture.py:15-36`）：不重切时 neutral 嘴 maskLandmarkError 0.62→4.06、confidence 0.96→0.37（B0）；重切 + 重出 lips-0-mask 后 1.14 / 0.945（B1）。
- gpt 重画整张 lips-0-mask 时，其余 5 格也有 0.9–3.2% 的像素变化，所以只取 neutral 格、其余按格沿用旧 mask（`attempts/vesd/crown-probe/lips-0-mask-spliced-2048.png`，叠图 `c07_lips0_neutral_overlay.jpg`）。

## 4 speech0（O、A 帧）
- `fit_capture.py:99` 帧已存在就不切、`:128` 三帧齐全就不请求拼图，`capture_set.py:88-92` 同样允许没有拼图；帧没有尺寸假设，可逐帧供给。
- 实测 0 出图方案：回填 `attempts/vesd/pre-fix-backup/performance/` 的旧 A、O 帧（含 points），lips-2 的 plate / json / mask / normal / depth 全部按格拼接（旧 A、O 格 + 当前 E、U、F、M 格；不要重切，旧 plate 的 box 与重切差 2–3 px）。fit 后 A 口裂 29.57→26.42、O 16.76→13.25、O 露上齿 0.106→0，E 仍 11.92（`c12_speech_splice.json`）。

## 5 试样的可重复性与外观（2 张，同一 prompt）
- 出图 2 次（套餐 1254²，quality medium / low）。prompt = 原 NEUTRAL + 光头追加 + "第一张图是几何像素引导、第二张只管外观、瞳距是耳间头宽的 35%"等说明，参考图 = `scan/target-face.jpg` + 旧 `front.png`。
- b2：瞳距 470.9 px，头顶 107.1，头宽 171.2，距顶 10/20/30 宽 70.2/96.9/115.2，鼻尖 −35.5，颏下 −107.4，嘴宽 49.3（旧 49.7，b1 51.1）。b2 没跑 fit。
- 与 sculpt 引导图的轮廓 IoU（瞳距对齐，眼线下 60 mm 以上，`c14_iou.json`）：旧 front 0.856、scan/face 0.864、b1 0.974、b2 0.971。
- 并排图 `c09_identity_sidebyside.jpg`（瞳距归一）：五官位置与旧 front 重合，头壳更高更宽、下颌更宽。头皮放大 `c14_scalp_zoom_b1_b2.jpg`：b1 只有毛孔皮纹；b2 下缘有稀疏深色小点。

## 6 build + verify（副本，LOD0，不跑 blender；`c10*.sh`，结果 `probe-b1-checks/`、`probe-b2-checks/`，基线 `base-v2-checks/`，汇总 `c13_verify_groups.json`）
| 检查 | 基线 v2 | B1：新 front + 重切 lips-0/eyes + lips-0-mask | B2：B1 + 回填旧 O/A 帧 |
|---|---|---|---|
| surface flagged | 70（pucker-compress 30、pucker-anger 24、pucker-O 16） | 141（pucker-O 37、O-U 23、fit.O 静态 22 对 …） | 69（pucker-compress 31、pucker-anger 26、neutral-pucker 4、pucker-blink 4、sweep.pucker 2、manual.mouthUpperUpBoth 1、mouthUpperUpRight 1） |
| margins crossings / blends flagged | 5 / 110 | 35 / 241 | 12 / 159（manual.mouthUpperUpBoth、mouthUpperUpRight 各 22 对，sweep.pucker.9/10 各 4） |
| bite | 失败（top/Face 3） | 通过 | 通过 |
| occlusion | 失败 | 失败 | 失败（`valid_corners` 不过，具体哪条没定位） |
| jaw / vault | 通过 | 通过 | 通过 |
| eyes | wink 74° 卫星块 | 同 | 同 |
- pucker→O 的自交随 O 帧回填归零：成因确认是上一轮被改大的 O 帧。
- 没有出现整体缩放 sculpt 那次的鼻部自交。
- B2 相对基线新增的 mouthUpperUp / neutral-pucker / pucker-blink：只在换 front 后出现，成因没做排除实验。
- 副本里 lip-detail、eye-detail 沿用旧图（neutral 格与新 plate 不对应），只影响材质，不影响上面的几何检查。
- 耗时：LOD0 build 778 s / 817 s（峰值 4.98 GB / 3.66 GB），七项 verify 107 s / 257 s，fit 26–30 s，perception 每批 38–42 s（未排队）。

## 7 依赖清单（`c11_dep_cost.py` → `c11_dep_cost.json`；`retry.graph()` + 根目录 receipt）
- `thrum.py retry vesd front.png` 被拒：「Base cameras and Tripo require a fresh subject」。
- 不受影响：target.glb、sculpt.points.json、scan/cameras.json、scan/target-*.jpg（13 张）、clay-crown、template、concept、mouth-study(+mask、normal、depth)、stroma。
- 口径 2（直接读 front 像素或裁自 front 的）：gpt 3（lips-0-mask、lip-detail、eye-detail）+ perception 5（mask、normal、depth、lips-0-normal、lips-0-depth）+ 本地重切 2（lips-0、eyes plate）。
- 口径 3（口径 2 + 全部正面表情及下游）：gpt 生图 29 + gpt mask 6 + perception 32 + 本地 12。
- 口径 1（凡以 front 为参考的都重出）：gpt 生图 45（含 views.png；views 一换 Pixal3D 的 target.glb 也要重做）+ gpt mask 6 + perception 71 + 本地 14。
- receipt：`capture_set.validate` 在副本上报 `Missing or changed input front.png for views.png`。inputs 里引用 front.png 的 receipt 有 33 个，凡不重出的都要改 sha。
