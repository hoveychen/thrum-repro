# 用替代服务复现 thrum-characters

上游 [ryannel/thrum-characters](https://github.com/ryannel/thrum-characters) 从一张肖像生成可实时渲染、可做表情动画的 3D 头。本仓库换掉它依赖的付费服务，完整跑通了一个角色 `vese`。肖像是 AI 生成的虚构人物，不对应任何真人。

![中性、微笑、皱眉、说话、闭眼皱脸、大笑](img/preview-expressions.jpg)

| 上游用的 | 这里换成 |
|---|---|
| Nano Banana 生图 | gpt-image（经 `pipeline/banana.py` 的请求/落盘桥接） |
| Nano Banana 深度、法线、分割 | Depth Pro、Sapiens-2B、SegFormer face-parsing（`scripts/fleet_perception.py`） |
| Tripo Studio 外形和头发体积 | Pixal3D 四视图（`repro/pixal3d/`） |

## 状态：能用，但没有通过上游的验收

表情按日常说话的幅度采集。带头发的静态图实测：大笑开口 12.5 mm、嘴宽 63.5 mm，发音 A 开口 16.2 mm，下颌最大张开 25.3 mm。

`verify` 的 jaw、vault、audit 通过，`review` 为 blocked。没过的是：

- surface：1448 个姿态里有 76 个自交。29 个在嘴部，47 个是右眼闭合时眼睑的轻微穿插。
- margins、eyes 失败；occlusion 失败在 90 度侧视的支撑宽度；bite 在中低精度的大笑到张嘴过渡中有 1 个面接触。
- 头发的穿插检查全部为 0。

看得见的差距：额头比肖像略宽、发际中央偏高，说话时口腔偏暗，发 O 时嘴没有收圆，微笑偏淡。

## 可选的配方项

做新角色时可以打开，默认都不生效：

- `expressionRange: restrained`：采集日常幅度的表情。
- `captureDistanceMm`：去掉正面图自带的肖像透视，否则查看器会再加一次，脸显窄、鼻子显大。
- `eyeDepthMm`、`irisWarmth`、`temporalFairing`：校正眼球深度、虹膜颜色和外眼角的折痕。
- 头发配方的 `temples`：太阳穴的发际直接采信肖像，只适合往后梳的发型。

## 成品

大文件在 [Releases](https://github.com/hoveychen/thrum-repro/releases) 的 `vese-v1`：

| 文件 | 内容 |
|---|---|
| `face.glb` | 光头，可实时渲染，带表情驱动 |
| `face.blend` | 光头的 Blender 5.3 工程 |
| `hair.blend` | 带头发的 Blender 工程 |
| `vese-viewer.zip` | 查看器用的全部资源（LOD0–2、头发、贴图） |
| `vese-hair-reel.mp4` | 带头发的表情视频 |
| `vese-hair-speech.mp4` | 带头发的口型视频 |

怎么查看、怎么导入、怎么做新角色，见[首页的使用说明](../README.md)。

## 文档

以下是开发期间的记录，写于早期试验角色 `vesd`，其中的数字和截图不代表现在的成品。

- [REPORT.md](REPORT.md)：总报告，包括各替代方案的效果、版本演进、遗留问题和成本
- [LOG.md](LOG.md)：逐次尝试的完整日志
- [CAPTURE-GATE.md](CAPTURE-GATE.md)：两种生图服务的选型对比
- `findings/`：根因调查。[颅顶尖锥](findings/crown.md)、[修颅顶](findings/crownfix.md)、[咬合](findings/bite.md)、[嘴角暗斑](findings/mouth-corner.md)、[遮挡检查](findings/occlusion.md)、[头发第三轮](findings/hair-round3.md)
- `reviews/`：独立视觉复审。[光头第三版](reviews/bald-v3.md)、[头发第三轮](reviews/hair-round3.md)
- `recipe/`：输入肖像和早期配方
- `pixal3d/`：Pixal3D 的输入准备、推理、格式转换和校色脚本

文档里的 `attempts/`、`review/`、`sources/` 路径指向当时的工作目录，那些过程数据没有收进本仓库。公开前去掉了主机名、本机路径、GPU 调度记录和部分出图重试细节，技术结论未改。

## 许可

代码沿用上游的 [MIT](../LICENSE)，素材来源见 [docs/provenance.md](../docs/provenance.md)。生成的图片和模型不在 MIT 范围内，使用时请自行确认各生成服务的条款。
