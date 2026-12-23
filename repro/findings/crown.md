# Q1 颅顶尖锥：查实的事实（调查子任务落盘，2026-12-19）

单位：模型 mm，眼线为 0，虹膜间距假定 62.5 mm。脚本和图都在本目录。

## 逐级结果（同一正交机位，p03 dump + p04 渲染）
| 级 | 顶高 | 距顶 10/20/30 mm 处头宽 | 形状 |
|---|---|---|---|
| target.glb → sculpt 点云（conform.py:494-495 的变换） | 107.5 | 65 / 95 / 115 | 圆，但整体比 front 大约 10% |
| front.png 的 mask（fit 的权威轮廓） | 95.0 | 68 / 93.5 / 111 | 圆 |
| conform(prior=True) | 103.2 | 72.5 / 98 / 112.5 | 圆 |
| multifit.solve 后 | 103.0 | 64 / 87.5 / 104.5 | 上部开始收窄 |
| **cranial_shell.fit_shell（crown_curve 前）** | **105.0** | **51 / 76.5 / 97** | **第一次明显变尖** |
| crown_curve.refine 后 = 最终 | 106.0 | 49 / 74 / 95.5 | 尖（之后各步不动颅顶） |

- 数值：`p04_vesd-probe-crown_metrics.json`；叠图：`p04_vesd-probe-crown_overlay.png`（灰 sculpt、黄 front.mask、蓝 conform、红 fit_shell 后、黑最终）；逐级小图 `p04_vesd-probe-crown_strip.png`。
- 机理：顶点贴 sculpt/scan 的 107，肩部贴 front 的 95 mm 圆顶。`identity.json` registration.vault.ceiling：portraitMm 94.88、auxiliaryMm 107.33、spread 0.20、biasMm 12.45。
- 代码：`pipeline/cranial_shell.py:106-135`（求解；权重 119-125：front 5.2+shared×11.4，其余视图在高处 ×0.225，柯西核 125 行使 front 在误差 8 mm 的顶点处输给 8 个侧视图，在误差 5 mm 的肩部赢）；前置收窄 `pipeline/multifit.py:336-375`（frame，crownMm −5.12，只接受 14%）、`377-464`（polish，apexMm −4.68）；追加 `pipeline/crown_curve.py:97`（span 44.55→33.3）。

## 更正（最终结论，覆盖下一节里"sculpt 定标偏大 / 虹膜测偏"的说法）
- front 肖像与 sculpt 在**脸平面**上是对齐的：k=1（原定标）时 sculpt 的鼻尖 −36.5、颏下 −108.5，对 front 的 −36.8、−108.3（`p07_midline.json`）；嘴角子代理独立量到 scan/west.png 的鼻尖→颏下 71.2 mm 对 front 71.5 mm。
- 分歧随离脸平面的深度增大：鼻/颏 0–1%，外眼角 2%，颧/颞/耳 10%，颅顶 13%。
- 把 sculpt 点云按透视投影（脸平面放大率 1）与 front.mask 比较（`p12_perspective.json/.png`，只比下颌线以上）：正交 IoU 0.862（顶 107.5、眼线头宽 176.5）；相机距离 800 mm 时 IoU 0.946（顶 98.5、头宽 155.8；front.mask 是 95.0、160.5）。各指标的最优距离在 550–1000 mm 之间，IoU 没到 0.98：透视解释了大部分分歧，不是全部。
- 管线把 front 当正交相机（`pipeline/multifit.py:83`），prompt 也要求 front 是 "orthographic reference photo"（`pipeline/extract.py:6`）。
- **整体缩放 sculpt 不是修法**：在 k=1.1067 的副本上只跑 LOD0 build + verify（`p10_probe_scale_build_verify.sh`，结果 `probe-scale-checks/`，build 日志 `probe-scale-build.log`）：颅顶变圆、eyes 通过，但静止姿态鼻部自交 69 对（surface 标记 55 → 1395）、jaw 新增 17 个标记（下巴三角形翻转，minEdge 0.36 → 0.10）；舌–牙龈、lining_E、嘴角开口三项不变；margins 的 mouthFunnel 交叉消失（6 → 2）。
- 代码开关对照（副本 `vesd-probe-switch`）：只关 crown_curve 最终 50.8/76.5/97.2，只关 shared_height 最终 50.8/74.2/94.8，都仍然尖。
- rebuild 一级：face.glb / lod0.glb 的 Face 网格距顶 10/20/30 mm 处宽 51.1/76.4/95.1（`p09_faceglb_crown.py`），与 fit 最终一致，rebuild 没有再改颅顶。

## 最初的读法（保留作记录）：sculpt 空间的定标比 front 空间大 10.7%
- `pipeline/conform.py:429` `s0,ss=camera(sc,ipd)`：sculpt 点云按 `.cache/vesd/sculpt.png` 上 MediaPipe 虹膜间距（sculpt.points.json 468/473，442.7 px）定标。
- sculpt.png 的眼部贴图是坏的（灰紫睑缘、虹膜缩成眼裂内上方小黑点）：`p05_vesd_eyes.png`。
- 比例表 `p02_vesd_ratios.json`：虹膜间距/眼线处头壳宽 = front 0.391、Pixal3D 输入 face.jpg 0.380、scan/face.png 0.387、**sculpt.png 0.354**；头壳自身形状（眼上高度/宽）四者一致 0.59–0.61。
- 两个独立口径反推正确虹膜间距都是 ≈490 px：front 头壳比例 → 489.6；scan/face.png 的清晰虹膜 511.4 px 按 cameras.json 的 pxPerMm 7.3935 折算是 69.17 mm，69.17/62.5 = 1.1067，442.7×1.1067 = 489.9。k = 1.1067。
- scan/cameras.json（widthMm 277、pxPerMm 7.3935）在同一个偏大的空间里，所以 12 个 scan 视图和所有走 `fit_capture.calibration()` 的斜/侧表情观测都偏大 10.7%。
- Pixal3D 外形本身忠实：侧面剪影的鼻尖/颏前点位置与输入侧面板一致到 1%（`p08_profile_ratio.json/.png`）；LOG 记的四视图 IoU 0.967–0.979。

## 单变量实验（实验证实）
副本 `sources/vesd-probe-scale`：只把 sculpt.points.json 虹膜点外移（间距 ×1.1067）并把 cameras.json 的 widthMm/originMm ÷1.1067（`p06_make_scale_probe.py`），其余输入和代码不变；基线副本 `sources/vesd-probe-crown`。
| | 基线 | 尺度修正 |
|---|---|---|
| vault.ceiling.biasMm | 12.45 | 2.10 |
| 最终顶高；距顶 10/20/30 处宽 | 106.0；49/74/95.5 | 95.2；67.5/93.8/110.8（front.mask：95.0；68/93.5/111.2） |
| frame.acceptedFraction / crownMm | 0.14 / −5.12 | 1.0 / +0.08 |
| 轮廓误差 solve / holdout | 2.95 / 2.05 | 1.20 / 0.89 |
| face / back / above / below 轮廓 | 7.17 / 4.84 / 3.84 / 4.05 | 1.81 / 1.91 / 1.59 / 1.41 |
| **above depthConfidence** | **0.0** | **0.956** |
| scan 视图 landmarkWeight（虹膜一致性）face/30°/47°/60° | 0.38/0.80/0.74–0.78/0.94 | 全部 1.0 |
| auricle 初始误差 west | 11.0 | 3.3 |
| crown_curve | accepted（span 44.55→33.3） | 不触发（accepted false） |
- 数值与图：`p04_vesd-probe-scale_metrics.json`、`p04_vesd-probe-scale_overlay.png`、`p03_*_report.json`，两副本的 `identity.json` registration.initial/final。

## 修正尺度后的遗留分歧（实验中观察到，成因未完全确认）
- 下巴：frame.chinMm +1.9 → −4.5；portrait.chin 初始残差 1.1 → 5.5；斜/侧视 landmark 残差 30° 1.5→3.6–4.9、47°/60° 2.4→6–8 mm。
- 中线几何（`p07_midline.json/.png`）：k=1 时 sculpt 的鼻尖 −36.5、颏下 −108.5 与 front（−36.8、−108.3）吻合而头顶差 13；k=1.1067 时头顶吻合（97.5 vs 95）、鼻尖距顶吻合（130.5 vs 131.8），颏下 −98.5，比 front 高约 7–10 mm。
- 即：没有单一尺度能让 sculpt 同时对上 front 的头壳和下巴；k=1.1067 把 12 mm 的颅顶矛盾换成 7–10 mm 的下巴矛盾（管线对下巴有独立的 front 优先校正：chin_pad、portrait_contour）。
- p07 的实验实现有个小副作用：虹膜点外移后 `ez` 深度参考变了约 2 mm。

## 排除项
- front 轮廓缺块：排除。mask.png 轮廓与照片前景逐行一致（`p01_vesd_front_mask_overlay.png`）。
- 迁移漏缩放 points/cameras：排除。sculpt.png 是本地 2048 渲染，sculpt.points.json 的 sha 与渲染图一致；cameras.json 的引导图本来就是 2048；LOG 的投影 IoU 0.986。
- above/crown 的 depth、normal、mask：不是起因。above-depth 置信度 0.0 是同一尺度错误的后果（修正后 0.956）。
- Depth Pro 量纲：与尖顶无关（multifit.depth_scale 每视图做仿射标定，`pipeline/multifit.py:51-64`）。

## 未做
- 没有在尺度修正副本上跑 rebuild/verify，所以修正尺度对嘴部各项 verify 的影响未知。
- 没有原版角色数据可对照（sources/ 被 .gitignore，仓库不带任何角色）。
