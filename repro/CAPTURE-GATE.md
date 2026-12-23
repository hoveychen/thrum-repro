# thrum-characters 复刻：基础 capture 验收关（agy vs gpt-image）

日期：2026-12-18。仓库：`.`（本地分支 `fleet-bridge`，未提交）。

## 替代方案落地情况
- **生图**：`pipeline/banana.py` 改为 Fleet 桥接（默认）。缺图时写 `.bridge/requests/*.json` 并抛 `BridgePending`；出图后用 `python pipeline/banana.py fulfil <dest> <img> --source ...` 落盘，receipt 同时记录请求尺寸和交付尺寸。`THRUM_IMAGE_PROVIDER=gemini` 可恢复直连 Gemini。缓存和 THRUM_OFFLINE 语义不变。
- **perception**：`scripts/fleet_perception.py` 在共享 GPU 主机上推理并编码成管线约定，然后 fulfil。模型：
  - 法线：Sapiens-2B normal
  - 深度：Depth Pro
  - 分割：SegFormer face-parsing
  
  单张 0.1–0.5 s（1K 级）。脚本复用了 GPU 机上别的项目的 torch venv，比较脆弱。
- **口腔分割（mouth-mask）**：没有现成的本地模型（逐颗牙、牙龈、舌），改由同 ID 的生图后端绘制，receipt 已注明。

## 结果
同一张肖像生成两个 ID：vesa 用 agy，vesb 用 gpt-image（ChatGPT 套餐，无 API key）。两边 `thrum.py capture` 都 exit 0，全部 13 张图加本地派生文件齐全。

| 检查项 | vesa（agy） | vesb（gpt-image） |
|---|---|---|
| 四宫格切分 | 成功，但每个头仅约 290 px 宽，底部 1/4 留白，前/后栏带肩膀 | 成功，切得干净；侧脸鼻尖离相邻栏仅 7–9 px，余量偏小 |
| 478 点 | concept/front/face/closed/compress/stretch 全部检出 | 同左 |
| 形状偏差（相对肖像，越小越像） | front 0.013 / face 0.008 / stretch 0.063 | front 0.026 / face 0.030 / stretch 0.107 |
| 面颊肤色 ΔE（相对肖像） | front 4.5，face 5.8 | front 1.4，face 4.5 |
| 交付尺寸（请求 2048²，四宫格 4096×1755） | 1024²；四宫格 1344×756（16:9） | 1254²；四宫格 1914×822 |
| 表情强度 | compress、stretch 偏弱 | 足够，但 stretch 过头成漫画，且显老约 10 岁 |
| 光头 | 是；后脑有 V 形暗斑，前后头皮颜色有接缝 | 不是：全程带一层寸头发茬（违反 Pixal3D 光头规矩） |
| 口腔 | 下前牙像假牙；mask 前牙对齐，舌标签偏低 | 下牙列绕舌一整圈，后牙重叠；mask 对齐良好 |
| 一次通过 | 每张 1 次调用，但 agy 内部会自出 2–3 版再自选，一次通过率需打折 | 每张 1 次 |
| 稳定性 | 429 配额耗尽，等了约 3 小时；503 无容量 | 3 次网络层失败，重试成功 |

## 证据等级
- **亲自核实**：capture exit 0；478 点；尺寸；形状与肤色数值（`review/gate_review.py`）；vesa 后脑暗斑；vesb 发茬；两张 mouth-mask 叠图对齐。
- **独立复审给出、我未逐条复核**：舌标签偏低 30–40 px；复审结论中的分割图细节（vesb 有 265 个杂色像素）。
- **已推翻**：复审说肖像眼睛是灰蓝、vesa 是绿褐色。裁图对比后三者都是相近的灰绿色。

## 遗留问题
- **深度起伏偏大**：Depth Pro 的结果比常人大约 2 倍（鼻尖到脸缘 186/249 mm，常人约 100 mm）。多数下游只用相对值；`oral_labels`、`tongue`、`commissure` 等用到绝对米数。待在 fit-capture 前与 MoGe-2 等模型对比。
- **mouth-mask 颜色**：都不是纯 8 色（JPG 噪点或抗锯齿），未做吸附。
- **尺寸控制**：没有 OpenAI key，gpt-image 的尺寸和画质都不可控。

## 材料
- 总览图：`review/vesa-sheet.jpg`、`review/vesb-sheet.jpg`
- 复审：`review/independent-review.md`
- 数值：`review/gate-metrics.json`
- 尝试日志：`attempts/LOG.md`
