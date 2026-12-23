# vesd：用替代服务复现 thrum-characters

上游 [ryannel/thrum-characters](https://github.com/ryannel/thrum-characters) 从一张肖像生成可实时渲染、可做表情动画的 3D 头。本仓库换掉它依赖的付费服务，完整跑通了一个角色 `vesd`。肖像是 AI 生成的虚构人物，不对应任何真人。

![肖像与带头发的成品对比](img/hair-concept-vs-final.jpg)

| 上游用的 | 这里换成 |
|---|---|
| Nano Banana 生图 | gpt-image（经 `pipeline/banana.py` 的请求/落盘桥接） |
| Nano Banana 深度、法线、分割 | Depth Pro、Sapiens-2B、SegFormer face-parsing（`scripts/fleet_perception.py`） |
| Tripo Studio 外形和头发体积 | Pixal3D 四视图（`repro/pixal3d/`） |

## 状态：能用，但没有通过上游的验收

- 光头：`verify` 的 surface、margins、occlusion、eyes 四项失败，jaw、vault、audit、bite 通过；`review` 为 blocked。
- 头发：三轮改代码后，独立复审仍判「不能交付」。主要是颞部乱卷、耳后同向短梢、额角半透明细丝。
- 头发相关的代码改动影响所有角色，阈值只在 `vesd` 上调过。

细节和每个问题的根因见 [REPORT.md](REPORT.md) 第 2、5、9 节。

## 成品

大文件在 [Releases](https://github.com/hoveychen/thrum-repro/releases)：

| 文件 | 内容 |
|---|---|
| `face.glb` | 光头，可实时渲染，带表情驱动 |
| `face.blend` | 光头的 Blender 5.3 工程 |
| `hair.blend` | 带头发的 Blender 工程 |
| `vesd-viewer.zip` | 查看器用的全部资源（LOD0–2、头发、贴图） |
| `vesd-hair-reel.mp4` | 带头发的表情视频 |
| `vesd-speech.mp4` | 光头的口型视频 |

在浏览器里看：

```sh
npm ci
unzip vesd-viewer.zip -d web/public/characters
npm run dev -- --port 5189 --strictPort
# 打开 http://127.0.0.1:5189/?c=vesd&shot=Portrait
```

## 文档

- [REPORT.md](REPORT.md)：总报告，包括各替代方案的效果、版本演进、遗留问题和成本
- [LOG.md](LOG.md)：逐次尝试的完整日志
- [CAPTURE-GATE.md](CAPTURE-GATE.md)：两种生图服务的选型对比
- `findings/`：根因调查。[颅顶尖锥](findings/crown.md)、[修颅顶](findings/crownfix.md)、[咬合](findings/bite.md)、[嘴角暗斑](findings/mouth-corner.md)、[遮挡检查](findings/occlusion.md)、[头发第三轮](findings/hair-round3.md)
- `reviews/`：独立视觉复审。[光头第三版](reviews/bald-v3.md)、[头发第三轮](reviews/hair-round3.md)
- `recipe/`：输入肖像和 `vesd` 的配方
- `pixal3d/`：Pixal3D 的输入准备、推理、格式转换和校色脚本

文档里的 `attempts/`、`review/`、`sources/` 路径指向当时的工作目录，那些过程数据没有收进本仓库。公开前去掉了主机名、本机路径、GPU 调度记录和部分出图重试细节，技术结论未改。

## 复现的限制

- 生图桥接只负责排队请求和落盘，出图要自己完成：`python pipeline/banana.py pending` 列出请求，`python pipeline/banana.py fulfil <dest> <img> --source <名字>` 落盘。设 `THRUM_IMAGE_PROVIDER=gemini` 可改回上游的直连方式。
- `scripts/fleet_perception.py` 需要用 `THRUM_GPU_HOST` 指定 GPU 主机。默认用 `ssh` 执行；GPU 有调度器时，用 `THRUM_GPU_RUN` 换成它的命令前缀，可用 `{host}`、`{vram}` 占位。

## 许可

代码沿用上游的 [MIT](../LICENSE)，素材来源见 [docs/provenance.md](../docs/provenance.md)。生成的图片和模型不在 MIT 范围内，使用时请自行确认各生成服务的条款。
