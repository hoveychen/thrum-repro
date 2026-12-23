# capture 生图尝试日志（vesa=agy, vesb=openai plan）

所有 prompt 均为原文 + 末尾追加一句 "Output: ... WxH pixels."（见各 receipt 的 note）。

## vesa (agy)
| dest | 尝试 | 交付尺寸 | 请求 | 备注 |
|---|---|---|---|---|
| front | 1 | 1024x1024 | 2048x2048 | agy 一次调用内部出 3 版(v1 小头椭圆颈切, v2, v3)，自选 v3 |
| views | 1 | 1344x756 (16:9) | 4096x1755 (21:9) | agy 最宽只支持 16:9，上下大白边；四栏切分 OK |
| compress | 1 | 1024x1024 | 2048x2048 | 内部 2 版，自选 v2 |
| stretch | 1 | 1024x1024 | 2048x2048 | |
| closed | 1 | 1024x1024 | 2048x2048 | |
| stroma | 1 | 1024x1024 | 1024x1024 | 工具 300s 超时，但 agy 已写出 3 版；取最后一版 v3 |
| mouth-study | 1 | 1344x756 | 2048x1152 | ~19:50 调用报 429（无图）；22:50 重试出图，内部 3 版自选 crosspol |
| mouth-mask | - | - | 2048x2048 | perception；fleet_perception.py SKIP → capture 停在此处 |

## vesb (openai, ChatGPT plan, gpt-image-2.5-flare)
| dest | 尝试 | 交付尺寸 | 请求 | 备注 |
|---|---|---|---|---|
| front | 1 | 1254x1254 | 2048x2048 | quality low |
| views | 1 | 1914x822 | 4096x1755 | quality low |
| compress | 1 | 1254x1254 | 2048x2048 | quality medium |
| stretch | 1 | 1254x1254 | 2048x2048 | 构图推近(头顶贴边) |
| closed | 1 | 1254x1254 | 2048x2048 | |
| mouth-study | 1 | 1672x941 | 2048x1152 | 下牙列绕舌一圈，解剖偏怪，保留 |
| stroma | 1 | 1254x1254 | 1024x1024 | 前 3 次调用均 "error sending request for url .../images/edits"（网络层，无图），第 4 次调用出图，可用 |
| mouth-mask | - | - | 2048x2048 | perception；fleet_perception.py SKIP（无口腔分割模型）→ capture 停在此处 |

## perception（scripts/fleet_perception.py, GPU 主机）
- 首次两次 ssh/scp 255（瞬时网络），重试成功。normal/depth/mask/compress-normal/stretch-normal 两边均落盘，尺寸等于 front（vesa 1024², vesb 1254²）。

## 其他
- landmarks: vesa 首跑 MediaPipe 模型下载 ChunkedEncodingError（断流），重跑成功。两边 6 文件均 478 点。

## vesc（openai, ChatGPT plan, gpt-image-2.5-flare；2026-12-18 23:50 起）
从 vesb 拷出，front/compress/closed/normal/depth/mask/compress-normal/stroma 沿用未动。只重出以下 5 张，原图在 `attempts/vesc/`。
| dest | 尝试 | 交付尺寸 | 请求 | 备注 |
|---|---|---|---|---|
| views | 1 | 1914x822 | 4096x1755 | 原 prompt + 光头无茬 + 栏间留白 + 不要肩膀。光滑光头（后脑放大见 `review/vesc-back-scalp-zoom.png`、`vesc-back-nape-zoom.png`）；栏间空白 36/59/55 px（vesb 6/16/24） |
| stretch | 3（取第 2 次） | 1254x1254 | 2048x2048 | 原文保留 "very extreme"，追加自然/同龄/不漫画/不露一圈眼白/牙列/镜头距离（全文见 receipt note）。**弃 1**：眼下与鱼尾纹多，显老；下牙沿两侧上绕。**弃 3**：形状偏差最低（0.087）、皮肤最年轻，但上下都露眼白，接近一圈，正是要修的问题。**选 2**：虹膜贴着下睑，没有一圈眼白，偏差 0.093。三次的追加措辞都没能明显压住 "very extreme"，下颌下拉仍偏夸张。头顶边距 12px，front 本身也只有 13px，镜头距离一致（ipd/w 0.262 vs 0.254） |
| stretch-normal | 1 | 1254x1254 | 2048x2048 | fleet_perception.py，GPU 排队约 1 min，推理 0.68 s |
| mouth-study | 1 | 1672x941 | 2048x1152 | 追加解剖正确牙列；下牙为单排，只在下唇后露出部分，没有绕舌，后牙不重叠 |
| mouth-mask | 1 | 1672x941 | 2048x2048 | openai 绘制，prompt 末尾加 "Keep exactly the same composition and size as the attached image, 1672x941"；交付即 1672x941，最近邻缩放等于原样；叠图对齐良好（`review/vesc-mouthmask-overlay.jpg`），--raw-png |

## 统筹补出 mouth-mask（2026-12-18 23:00）
- vesb：openai 1 次，1671x941→最近邻缩到 1672x941，叠图对齐良好
- vesa：第一次 agy 503 无容量；第二次 agy 内部 3 版，取其自选 v3（JPG）

## vesd（openai, ChatGPT plan, gpt-image-2.5-flare；2026-12-19 00:30 起）
从头重出 12 张（stroma、concept 沿用）。原图在 `attempts/vesd/`，capture 日志 `attempts/vesd/capture.log`。
| dest | 尝试 | 交付尺寸 | 请求 | 备注 |
|---|---|---|---|---|
| front | 1 | 1254x1254 | 2048x2048 | NEUTRAL 原文 "Remove the scalp hair" 后追加 ": completely hairless shaved-smooth bald scalp, no stubble, no hair shadow, same skin as the face."；头皮放大只有毛孔，无发茬（`review/vesd-front-scalp-zoom.png`），头顶边距 23 px |
| views | 2 | 1914x822 | 4096x1755 | 取第 2 次。四切图头皮光滑（`review/vesd-views-scalp-zoom.png`），栏间空白 21/39/40 px，east 鼻尖距右边 6 px 未被截 |
| closed | 1 | 1254x1254 | 2048x2048 | quality medium |
| compress | 1 | 1254x1254 | 2048x2048 | |
| stretch | 1 | 1254x1254 | 2048x2048 | 照搬 vesc 追加（strong but natural, same age, no caricature, 不露一圈眼白, 单排下牙, 镜头距离）。下牙单排，无一圈眼白，头顶边距 22 px（front 23） |
| normal/depth/mask | 1 | 1254x1254 | 2048x2048 | fleet_perception.py，共享 GPU 主机，remote wall 19.9 s，已释放 |
| compress-normal/stretch-normal | 1 | 1254x1254 | 2048x2048 | remote wall 10.2 s，已释放 |
| mouth-study | 2（取第 2 次） | 1672x941 | 2048x1152 | vesc 的单排下牙追加 + 第 2 次再加"下牙只是一短排前牙，舌两侧无牙、只有颊内暗影"。**弃 1**：两侧仍有淡淡的下牙沿舌边往上绕 |
| mouth-mask | 1 | 1672x941 | 2048x2048 | openai 绘制（本地无口腔分割模型，receipt note 已注明），叠图对齐良好（`review/vesd-mouthmask-overlay.jpg`），--raw-png |

capture exit 0，pending 为空；6 张人脸图均 478 点。

### vesd Pixal3D
- 输入：`review/pixal3d/prep.py --four`（face/west/back/east → front/azim090/back/azim270），square 748 px，fill 0.85。轮廓镜像检查不敏感（头近乎对称），出模后用纹理 NCC 判定：west/east 正向 0.75/0.74，翻转约 0，无镜像。
- 推理：GPU 主机 docker，`python3`（容器里没有 `python`，第一次因此 RC=127，未出图），1536 分辨率，seed 42，160 s，峰值 26.3 GB。
- 转换：`review/pixal3d/convert_v2.py`（孤立低 alpha 小块按 3D 最近邻补色 + 逐通道色调 LUT `review/pixal3d/vesd_lut.json`，由 `colormatch.py` 对齐 capture 四视图拟合）。
- 原始产物：`attempts/vesd/pixal3d/`
- 叠图 IoU（`review/pixal3d/vesd_overlays.jpg`、`vesd_overlay.json`）：face 0.979 / west 0.971 / back 0.977 / east 0.967（vesc：0.973 / 0.964 / 0.976 / 0.964）。背面无鬼脸。
- 贴图瑕疵溯源：转换后贴图与 Pixal3D 原始贴图差 0.74/255（仅 JPEG），转换不改色。① 偏橙来自 Pixal3D 贴图本身（偏暗、G/B 偏低；当作线性值做 linear→sRGB 后误差反而变大，不是色彩空间问题），LUT 校色后皮肤 ΔE 从 8.6–11.3 降到 0.5–1.9。② 眼眶：Pixal3D 的 RGBA 贴图 alpha 落点每次不同（vesc 的灰白圈 alpha≈0；vesd 的 alpha≈0 区是眼球本身），旧 convert 丢掉 alpha。vesd 眼周的灰紫褐色睑缘带和下睑袋 alpha=255，是 Pixal3D 画的内容，转换阶段修不了。③ 耳前那排点不在 UV 接缝上，alpha 正常，是 Pixal3D 画出来的；vesd 这次没出现。单像素暗点对应孤立的 alpha=0 texel，已修 1,460 个。
- 想换 seed=7 对比眼部，但 GPU 被其他任务占 20 GB，剩 11.5 GB 不够，已取消排队，未跑。
- 引导图：`THRUM_OFFLINE=1` register.py + views.py（不带 --generate），`scan/target-*.jpg` 共 6 张 + cameras.json，拼图 `review/pixal3d/vesd_guides.jpg`；对照 `review/pixal3d/vesc_vs_vesd_guide_detail.jpg`。

## vesd-angles（2026-12-19 08:10 起；单视角/UV 用 openai ChatGPT plan gpt-image-2.5-flare，法线用 GPU 主机 Sapiens-2B）
原图在 `attempts/vesd/angles/`。复核：`review/vesd-angles-eyes.jpg`（引导图与出图的眼部并排）、`review/vesd-angles-sheet.jpg`（6 视角，引导图/出图）、`review/vesd-directUV-outline.jpg`（template 岛轮廓叠在 directUV 上）；拼图脚本 `review/vesd_angles_eyes.py`。
| dest | 尝试 | 交付尺寸 | 请求 | 备注 |
|---|---|---|---|---|
| face | 1 | 1254x1254 | 2048x2048 | quality low |
| west | 2 | 1254x1254 | 2048x2048 | 取第 2 次 |
| east | 1 | 1254x1254 | 2048x2048 | quality medium |
| back | 1 | 1254x1254 | 2048x2048 | |
| obliqueLeft | 1 | 1254x1254 | 2048x2048 | |
| obliqueRight | 1 | 1254x1254 | 2048x2048 | quality low |
| west/east/back/obliqueLeft/obliqueRight-normal | 1 each | 1254x1254 | 2048x2048 | scripts/fleet_perception.py（Sapiens-2B，单张推理 0.2–1.5 s），口径同 vesd front normal，--raw-png |
| directUV | 1 | 1254x1254 | 4096x4096 | quality medium；与 template 的岛 mask IoU 0.994，眼缝、嘴缝对齐。下游接受：angles 重跑走缓存，uv_capture 未报错，status 显示 full UV ready |
- 眼部复核：5 张有眼睛的视角（back 免检）眼周都干净，没有灰紫色；虹膜方向正常，没有上翻。引导图眼周的毛病（脏灰紫睑缘带、翻白眼）没有被带进出图，所以没修引导图，target-*.jpg 原样未动。
- 外形对位：在 sheet 上目测，6 张的轮廓、耳朵、鼻、嘴的位置都与引导图一致。

## vesd-fit（2026-12-19 08:20 起；生图 openai ChatGPT plan gpt-image-2.5-flare，perception GPU 主机 Sapiens-2B / Depth Pro / SegFormer）
原图在 `attempts/vesd/fit/`（`<子目录>__<名字>-t<次数>.png`），逐张记录 `attempts/vesd/fit/records.tsv`，脚本 `ful.sh`（落盘）、`overlay.py`（mask 叠图）、`sheets.py`（拼图）、`perc_loop.sh`（perception 多轮）。
结果：101/103 落盘；剩 rim-oblique-mask、rim-profile-mask 未落盘（见下方 bite_views 问题）。

| 类别 | 张数 | 尝试 | 交付尺寸 | 备注 |
|---|---|---|---|---|
| scan 新视角 left30/right30/left60/right60/above/below | 6 | 各 1 | 1254x1254 | quality low；与 target 引导图取景一致 |
| crown | 1 | 1 | 1254x1254 | 轮廓对齐 clay-crown |
| ears | 1 | 3 | 1254x1254（请求 4096） | 取第 3 次 |
| 正面表情 9 张 | 9 | 各 1 | 1254x1254 | 表情均符合文件名 |
| speech0/1 | 2 | 各 1 | 2172x724（请求 4096x1755） | 自动切出 A/E/O/U/F/M |
| 斜侧表情 8 张 | 8 | surprise-oblique 2，其余 1 | 1254x1254 | surprise-oblique 取第 2 次 |
| 侧面表情 4 张 | 4 | 各 1 | 1254x1254 | |
| arches | 1 | 1 | 1254x1254（请求 4096） | |
| eye-detail / lip-detail | 2 | 各 1 | 1254x1254（请求 4096） | 与 eyes.png / lips-0.png 网格对齐 |
| arches-mask | 1 | 1 | 1254x1254 = arches | openai 绘制（本地无口腔分割模型），--raw-png；叠图 `review/vesd-fit-arches-mask-overlay.jpg` 轮廓对齐；右上格牙位颜色分类不太一致（只有一颗红色） |
| lips-0/1/2-mask | 3 | 各 1 | 1254→最近邻 2048x2048 | openai 绘制，--raw-png；叠图 `review/vesd-fit-lips-{0,1,2}-mask-overlay.jpg` 对齐良好 |
| scan maps（normal/depth/mask） | 29+2 | 1 | 1254x1254 | fleet_perception.py |
| performance normal/depth、crown-normal、ears-normal/depth、rim-*-normal/depth | 33 | 1 | 1254² / lips 2048² / mouth-study 1672x941 / rim 2048² | 第 3 批 GPU 被其他训练任务预留 12 GB，可租 <20 GiB，默认 --vram 20G 排队约 18 min；改 --vram 16G 后立刻拿到 |

### bite_views 裁切错位（阻塞 rim-*-mask）
- 现象：`performance/rim-oblique.png`、`rim-profile.png`（本地 bite_views.prepare 拼的 plate）每格只裁到下巴下缘，几乎全白（`review/vesd-fit-rim-plates-broken.jpg`）。
- 根因：`pipeline/bite_views.py` 用 `calibration(fit,angle)`（size=2048）投影出裁切框，例如 rim-oblique.json 的 box = [233,1171,994,1679]，但源图（obliqueLeft/west/east 和 *-oblique/*-profile）是套餐交付的 1254²。框没有按图像尺寸缩放：1171–1679 × 1254/2048 ≈ 717–1028，正好是嘴部。oral_capture.prepare 用 landmarks（图像像素坐标）裁切，所以 lips-* 正常。vesd 是第一个跑到 bite_views 的角色。
- 已受影响：rim-oblique/rim-profile 的 -normal、-depth（各 2 张）已由 perception 落盘，但输入是坏 plate，需要作废。openai 画的两张 rim mask 留在 `attempts/vesd/fit/rejected__rim-*-mask-t1.png`，未落盘：rim-profile 那张在空白处凭空画出了嘴。
- 已解决（见下方 vesd-resize）：没改 bite_views，而是在桥接层把套餐交付图放大到 requestedPixels（源图变成 2048²，与 calibration 的 2048 坐标一致）。删掉旧 rim plate 与 -normal/-depth 后重跑 bite_views，新 plate 嘴部正确入框（`review/vesd-resize-rim-plates.jpg`）；2 张 rim mask 各 1 次通过，4 张 perception 已补齐。旧的 `rejected__rim-*-mask-t1.png` 留作记录。

复核拼图：`review/vesd-fit-views.jpg`、`vesd-fit-expr-front.jpg`、`vesd-fit-expr-side.jpg`、`vesd-fit-labels-perception.jpg`。

## vesd-resize（2026-12-19；套餐交付图在桥接层放大到 requestedPixels，重算派生物，收尾 rim mask）
脚本 `review/vesd_resize_migrate.py`（子命令 migrate、relink），清单 `attempts/vesd/resize-manifest.json`，迁移前全量备份 `attempts/vesd/pre-resize-backup/`（210M）。pipeline/ 只改了 `banana.py`。

### banana.py（fulfil）
- 交付尺寸 ≠ requestedPixels 时重采样，receipt 保留 `config.deliveredPixels`，新增 `resample` 字段（method/from/to/aspectError/fit/scale/offset/pad/fill）；重采样后不保留原始字节。
- 方法：生图照片 LANCZOS；mask/标签/其他 raw_png 用 NEAREST；normal/depth 用边缘感知插值：主体内部放大线性、缩小 area（法线解码后重新归一化），轮廓处混入背景的像素用最近邻，避免把表面和背景混成假法线、假深度。
- 宽高比：相对误差 ≤1% 直接拉伸（views 0.23%、mouth-study 0.06%）；>1% 等比缩放后居中补边，不裁 provider 像素。照片补边缘中位色，标签补边缘众数色，normal 补黑，depth 补白。speech0/1：2172x724 → 4096x1755，上下各补 195 px（误差 28.5%）。
- perception 请求尺寸跟随 ref 宽高比、长边 2048（enamel.measure 要求 mouth-mask 与 mouth-study 同尺寸）。

### 迁移
| 项 | 数量 | 说明 |
|---|---|---|
| 放大生图 | 48 | scan 12、根目录 front/closed/compress/stretch/views/mouth-study、表情/speech/arches/ears/eye-detail/lip-detail 等；stroma 按 receipt 1254→1024 缩小 |
| openai 标签 NEAREST 放大 | 2 | mouth-mask 1672x941→2048x1152（requestedPixels 改 [2048,1152]，原值留 requestedPixelsAtRequest）；arches-mask 1254→2048 |
| 删除后重新排队的本地 perception | 63 | ref 被放大的那些；lips-0/1/2 的 normal/depth 保留 |
| 删除的本地派生物 | 193 | 被放大图的 *.points.json、scan/{6 视角}.jpg、A/E/O/U/F/M 帧、旧 rim plate/json/normal/depth/mask |
| 只换算 box、不重切的 plate | lips-0/1/2、eyes（24 个 box） | 保住 lips-*-mask、eye-detail、lip-detail 的像素对位；原值留 boxBeforeResize |
| relink receipt inputs | 45 | sha 改指放大后的文件，旧值留 inputsBeforeResize |

### 重算
- 本地（THRUM_OFFLINE=1）：`landmarks.py vesd`（重切 face/west/back/east.jpg 并重测 landmarks）、`views.py vesd --generate`（scan/*.jpg）、`fit_capture.py vesd speech measure`（A..M 1365x1755 + 全部 landmarks）。east.png 这次未检出（optional），west.png 检出，与迁移前相反。
- perception：GPU 主机重跑 63 张，remote wall 89 s，已释放。
- rim：`bite_views.py --prepare vesd` 重切（oblique box [233,1166,994,1673]，profile [262,1212,883,1626]）；openai rim-oblique-mask、rim-profile-mask 各 1 次通过（1254² → 最近邻 2048²），叠图 `review/vesd-resize-rim-{oblique,profile}-mask-overlay.jpg`；4 张 rim perception 已补。坑：bite_views 线程池遇到 BridgePending 漏排了 rim-oblique-depth，手动补排。
- 未动：target.glb、scan/target-*.jpg、scan/cameras.json（不依赖 front 像素）、sculpt/concept.points.json、mouth-study-input.png、scan/template.png、island.png、original*、maps/*、.cache/vesd。

### 验证
- `thrum.py fit-capture vesd --plan`：0 of 103 missing。
- `thrum.py status vesd`：除 Studio retexture（optional）和 solved identity 外全部 ready。
- `capture_set.validate(sources/vesd, fitted=True)`：通过，161 个文件核对 sha（receipt 输入链、points sha、cameras 引导图）。
- 尺寸统计：176 张图中 134 张带 requestedPixels（generate 54、perception 80），尺寸不符 0 张。
- 投影叠图 `review/vesd-resize-projection-overlay.jpg`：target.glb 经 calibration 投影到放大后的 scan/obliqueLeft.png、scan/west.png，轮廓与新 face-parsing mask 的 IoU 0.986 / 0.985。
- landmarks 迁移前后最小二乘拟合比例：front 1.6366、stretch 1.6360、compress 1.6349、closed 1.6347、scan/obliqueLeft 1.6297、scan/left30 1.6321、performance/full 1.6351（理论 2048/1254=1.6332，残差中位数 0.9–2.3 px）；speech 帧 A 1.8932/+192 px、O 1.9020/+188 px（理论 4096/2172=1.886、+195 px）。
- `thrum.py create vesd --fitted --plan`：capture/target/angles/fit-capture 全部 cached（0 张图），retexture=studio（1 个 studio job），rebuild/verify/review/publish=offline；加 `--skip-retexture` 后 studioJobs 0。

## vesd-build（2026-12-19 10:20 起；全程 THRUM_OFFLINE=1，本机 M 系 Mac 24 GB，无出图/付费调用）
日志与脚本在 `attempts/vesd/build/`（`fit.log`、`rebuild.log`、`verify.log`、`verify-rest.log`、`review.log`，`*-mem.log` 为 1 s 采样的进程树 RSS；`memguard.py` 超 8 GB 杀进程，`verify_rest.sh` 逐项补跑 verify 余下检查）。

| 阶段 | 机器 | 墙钟 | 内存峰值 | 结果 |
|---|---|---|---|---|
| fit（`thrum.py fit vesd`） | 本机 | 23.9 s | 1.51 GB（`/usr/bin/time -l` max RSS） | 通过；3814 顶点、19 表情 |
| rebuild（build --bake --lods 0 1 2 + blender_master + blender_faces） | 本机 | 953.9 s | 4.21 GB（进程树） | 通过；swap 未增长（始终 6.0/7.0 GB），所以没上远端 |
| verify（thrum.py verify） | 本机 | 126.8 s | 0.47 GB | **失败**：node 46/46、unittest 351 OK，check_surface 退出 1 后停止 |
| verify 余下检查（手动逐项） | 本机 | 259.4 s | 1.02 GB | margins/bite/occlusion/eyes × 3 LOD 失败；jaw、vault、audit 通过 |
| review（--url 本地查看器） | 本机 | 5.2 s | 0.31 GB | state=blocked，29 条（15 blocked + 14 inspect） |

### 坑：fit 第一次 8 s 崩溃
`observations.py:218 measure_cell(masks,**rects[k],...)` → `TypeError: unexpected keyword argument 'boxBeforeResize'`。vesd-resize 的 `review/vesd_resize_migrate.py:159` 往 `performance/{lips-0,lips-1,lips-2,eyes}.json` 每个 box 里加了 `boxBeforeResize`，而 box dict 会被 `**` 展开。处理：从这 4 个 json 里删掉该字段（manifest `boxes` 已有新旧值；原文件备份在 `attempts/vesd/build/plate-json-backup/`），capture_set.validate 仍通过。pipeline/ 未改。

### 产物
- `exports/vesd/face.glb` 59,739,676 B（sha256 d38734d0bbbd58e4…）；`exports/vesd/face.blend` 25,327,088 B（Blender 5.3.1，reopen 偏差 3e-8）
- `web/public/characters/vesd/lod0/1/2.glb` 60.0/23.5/17.7 MB
- 副作用：`blender_master` 重写了 git 跟踪的 `templates/master.blend`（rebuild 正常行为）

### verify 失败明细（LOD0；LOD1/2 同型）
- surface：`vesd 0 1448 poses 1358 distinct 55 flagged worst pucker-anger.27`。全部在嘴：manual.mouthFunnel 4 对自交，中心 (-13.3,-70.5,18.4) mm（左嘴角）；sweptSpeech pucker→anger 24 段、pucker→compress 30 段唇皮自交。
- margins：`crossings 6 peaks {'manual': ['manual.mouthFunnel', 4]}`，extent x≈-13 mm。
- bite：`Tongue/Gingiva 9 peak open9 40 [[-3.4,-31.7,-32.5],[3.0,-26.2,-23.4]]`（大张口舌后部穿牙龈，jaw/opening.21-24/open8-10/manual.jawOpen）；`top/Face 3 peak manual.mouthSmileBoth 55 [[-11.7,-2.7,-6.2],[8.2,-1.1,-3.3]]`；`Tongue/path 1 peak tongueSweep.1.0`；`Incomplete or failed swept inner cheek contact test`——GLB 的 Mouth 网格没有 `__lining_E`/`__liningArc_E`，sweptLining 只有 A/hinge/jaw/laugh/stretch，缺 E（corner_check.valid_sweep 要求 6 轨）。
- occlusion：`Missing or failed lip corner measurements`——fit.laugh 在 ±74/82/88/90°、fit.stretch 在 +74/88/±90° 没有 gapMm：`corner_profile.section` 拒绝，侧视可见嘴角开口宽 4.6–8.4 mm < 阈值 8.5 mm（INSET[-1]+0.3）。
- eyes：`[{'side':'Left','deg':74,'sample':'wink.compress.Left.0.95','visible':2.922,'satellite':0.375}]`
- morph 幅度（推断用）：mouthPucker 前突 max 11.5 mm、mouthFunnel 11.1 mm、jawOpen 39 mm，未见明显 2 倍放大；无其他角色可同条件对照。

### 查看器与复审（vesd-build）
- 查看器 `npm run dev -- --port 5189 --strictPort`（仓库根，npm lockfile，node_modules 已有未重装），用完已停（5189 空闲）。截图脚本 `review/vesd-viewer/shoot.py`（studio.drive 峰值 + preset Face + orbitAt），14 张 PNG；视频 `scripts/reel.py --names vesd --mode Reel/Speech --fps 24` → `vesd-reel.mp4`/`vesd-speech.mp4`（各 19.2 s）、`vesd-reel.gif`、抽帧条 `vesd-*-strip.jpg`。录制 48 s。
- 独立复审（子代理只拿截图 + front.png）：`review/vesd-viewer/review.md`，总评"不建议通过"。
- 已核实：D1 颅顶尖锥（模型正面尖顶；front.png、scan/face.png、target-face.jpg、crown 俯视都是圆顶 → 不是 target.glb 带来的，推断出在 fit/build 的颅顶求解，未做排除实验；review.json 里 scan/above-depth depthConfidence=0.0 可能相关）；D9 嘟嘴时两侧原嘴角位置残留唇色暗斑（07-pucker 放大可见，与 surface 检查 manual.mouthFunnel 左嘴角自交位置相近，二者关系未证实）。

## vesd-fix（2026-12-19 11:40 起；生图 openai ChatGPT plan gpt-image-2.5-flare，perception GPU 主机 Sapiens-2B；build/verify 本机 THRUM_OFFLINE=1）
只修四项：①舌后缩 overrides ②above depth 白底→边缘延拓 ③speech0 重出 E 帧门齿间隙 ④laugh 重出降张口。pipeline/、web/ 未改；front.png 未重出；未提交未推送。v1 备份 `attempts/vesd/build-v1/`，sources 全量备份 `attempts/vesd/pre-fix-backup/`，移走的旧派生物 `attempts/vesd/fix/removed/performance/`（44 个）。

### 修法
- ① `sources/vesd/overrides.json` = `{"tongue.setback": 7.65}`，fit 后 identity `regions.tongue.setback.override=7.65`。
- ② 本地后处理（没在 GPU 主机重跑）：`scripts/depth_extend_local.py` 逐 panel 把白背景像素填为最近非白像素 RGB（最近邻延拓），receipt sha256 更新、旧值存 `sha256BeforeExtend`；29 张 depth 全处理（`attempts/vesd/fix/depth-extend.json`）。`scripts/fleet_perception_remote.py` 加 `extend_background()` 供以后远端产出时直接延拓。
- ③ speech0 第 1 次 prompt 加 "In the MIDDLE (EEE) frame only … 2-4 mm gap … The other two frames are unchanged."；lips-2-mask 重画 1 次。
- ④ laugh：stretch.png 依赖闭包 78 文件 >15 不动；laugh 重出 11 个文件（laugh、laugh-oblique、lip-detail、lips-0-mask、rim-oblique-mask 由 openai 各 1 次；laugh/lips-0/lips-2/rim-oblique normal+depth 由 GPU 主机）。
- 出图共 7 张 openai、各 1 次（`attempts/vesd/fix/records.tsv`）。

### 耗时
| 阶段 | 墙钟 | 内存 | 结果 |
|---|---|---|---|
| fit | 22 s | 1.50 GB | 通过 |
| rebuild | 676 s（v1 954 s） | 5.09 GB max RSS | 通过 |
| verify | 50 s | — | 失败：check_surface 70 flagged |
| verify 全部 LOD 补跑（`fix/verify_all.sh`） | 218 s | — | 见下 |
| review（不带 --url，同 v1） | ~5 s | — | blocked 23 条 |

### 验收数字（v1 → v2）
- above `depthConfidence` 0.0 → **0.86**（目标 >0.9 未达；corr 项已恢复，剩下卡在误差 ramp（median 5.35 mm），背景像素只占 1/5569 个点，延拓已到上限，推断与颅顶尺度有关）。portrait chin support 仍 1.0。
- E 门齿垂直间隙（`fix/probe_gap_glb.py`，口径同 `review/rootcause/bite/probe_vowel_e.py`，在 v1 上复现 −2.08）：rest −2.20→−1.90，**E −2.08→+1.70 mm**，A 12.77→17.65。Mouth 新增 `__lining_E`、`__liningArc_E`（`__liningEnd_A` 消失）。check_bite sweptLining 5 组 → **6 组**（新增 E 28 路径），全部 flagged 0。
- laugh 口裂：identity fit 37.44→**25.79 mm**（目标 ≤25，多 0.79）；GLB 口裂边界环中线口径（`fix/probe_laugh_glb.py`，静止也量出 2.0）41.02→28.75；宽 66.0→64.6。

### verify 逐项（LOD0；LOD1/2 同型）
| 检查 | v1 | v2 |
|---|---|---|
| surface | 55 flagged（mouthFunnel 1 + pucker-anger/compress） | **70**：mouthFunnel 消失，新增 **pucker→O 16 段**（4–6 三角形/段）；最坏仍 pucker-anger.27 |
| margins | crossings 6，peak manual.mouthFunnel 4 | crossings 5，无 peak |
| bite | Tongue/Gingiva 9（peak 40）、top/Face 3（55）、Tongue/path 1、inner cheek 测试未完成 | 仅 top/Face 3（peak manual.mouthSmileBoth 50）；LOD1/2 通过 |
| occlusion | 缺 laugh/stretch ±90° 等 gapMm | gapMm 全齐；新失败 **fit.E 90° nearSide 中央支撑 1.875 mm < 2 mm**（v1 3.625） |
| eyes | wink 74° 卫星块 | 不变 |
| jaw / vault / audit | 通过 | 通过 |

### 新问题
- speech0 重出时 O、A 帧也被改了（prompt 写了另两帧不变，模型没遵守；原图对比 `attempts/vesd/fix/speech0-old-new-mouths.png`，上旧下新，O 张得更大并露上齿）：O 口裂 13.25→16.76、露齿 0→2.55；A 口裂 26.42→29.57。pucker→O 新增自交推断来自 O 变化（未做排除实验）。
- 查看器截图：surprise、speech 两张左侧嘴角下唇内缘出现小尖角（v1 平滑），`review/vesd-viewer-v2/compare-mouth.jpg`。

### review（v1 29 → v2 23）
已解决 6 条：scan/above-depth、performance/laugh、performance/F、occlusion×3 LOD。没有新增条目；contacts-lod1/2 的 blocked 原因从 Tongue/Gingiva 换成 fit.E 中央支撑。

### 查看器
`npm run dev -- --port 5189 --strictPort`，`review/vesd-viewer/shoot.py review/vesd-viewer-v2`，14 张，驱动权重 topControls 与 v1 完全一致；`compare.jpg`（v1|v2 全图）、`compare-mouth.jpg`（口部放大）。用完已停，5189 空闲。笑/拉伸时 v1 上唇下的红色牙龈斑在 v2 消失。

## vesd-crownfix（2026-12-19；换正面 b1 修颅顶尖锥；生图 openai ChatGPT plan gpt-image-2.5-flare，perception GPU 主机 Sapiens-2B；build/verify 本机 THRUM_OFFLINE=1）
只换 front.png（调查期探针 b1）加最小连带：重切 lips-0/eyes，重出 lips-0-mask/lip-detail/eye-detail 与 6 张 perception，speech0 回填 A/O 帧，relink 33 个 receipt。pipeline/、web/ 未改；未提交未推送。sources 备份 `attempts/vesd/pre-crownfix-backup/vesd`，v2 产物备份 `attempts/vesd/build-v2/`（exports-vesd、web-vesd、catalog.json、exports-checks），换下的文件 `attempts/vesd/crownfix/removed/`。

### 修法
- front：`review/crownfix/f01_install_front.py`，b1 = `attempts/vesd/crown-probe/b1-t2-raw1254.png`（img-60e56887），LANCZOS→2048（sha e6ed22e7…）；receipt 的 prompt 取原文，inputs={target-face.jpg}；旧 front（f900761c…）写在 `referencesOutsideSources` + note（同名 front.png 已是新图，放进 inputs 会过不了 validate），存档 `crown-probe/old-front.png`。landmarks 本地重测（瞳距 461 px）。
- lips-0、eyes plate 用 oral_capture/eye_capture 重切；lips-0-mask 只取 neutral 格最近邻拼接（--raw-png，note「本地无口腔分割模型，由 openai 绘制」）。
- speech0：`f02_speech_backfill.py`，A、O 帧（含 points）回填 pre-fix-backup，E 帧保留；lips-2 plate/json/mask/normal/depth 只换 A/O 两格不重切，旧值留在 `inputsBeforeCrownfix`/`sha256BeforeCrownfix` + splice 字段；旧 lips-2-depth A/O 格白底 71%/80%，用 `depth_extend_local.extend` 延拓到 0。
- relink：`f03_relink.py` 30 个 receipt 指向新 front sha，加上 3 张重出的 mask/normal/depth，合计 33 个；`capture_set.validate(fitted=True)` 通过，fit-capture --plan 0/103 缺失。
- 构建分步跑 `attempts/vesd/crownfix/build_v3.sh`（`thrum.py create` 在 .cache/candidate-* 里构建，verify 不过整包丢弃，surface 必失败，28 min 白跑，诊断在 `crownfix/create-failed-6fdix9wk/`）。overrides.json（tongue.setback 7.65）保留。

### 出图记录
| 文件 | 来源 | 次数 |
|---|---|---|
| front.png | openai img-60e56887（调查期探针 b1，复用不重出） | 0（新） |
| lips-0-mask | openai img-4c4988ac | 1 |
| lip-detail | openai img-e8adb07c | 1 |
| eye-detail | openai img-e70dc08e | 1 |
| front mask/normal/depth、lips-0 normal/depth（6 张） | GPU 主机 fleet_perception | 1 |
叠图核对：`lips-0-mask-neutral-overlay.jpg`、`*-t1-blend.jpg` 无重影。

### 耗时
| 阶段 | 墙钟 | 结果 |
|---|---|---|
| perception（GPU 主机） | 42 s | 6 张 |
| `thrum.py create`（弃用） | ~28 min | verify 失败，候选整包丢弃 |
| fit | 22 s | 通过 |
| rebuild | 876 s（v2 676 s） | 通过，15:01 写出 face.glb / lod0-2 |
| verify | 47 s | surface 失败（预期） |
| verify_all | 199 s | 见下 |
| review | 5 s | blocked 25 |
| 截图 shoot.py | 11 s | 14 张，topControls 与 v2 完全一致 |

### 验收数字（v2 → v3）
| 项 | v2 | v3 |
|---|---|---|
| vault.ceiling.biasMm | 12.45 | **0.119**（portraitMm 94.88→107.21） |
| 顶高 mm | 106.0 | 107.2 |
| 距顶 10/20/30 mm 头宽 | 49 / 74 / 95.5 | **67.5 / 95.0 / 113.5**（sculpt 点云 65.2/95.0/115.0） |
| check_vault crest | 21.05°/10mm 在颅顶，dip −3.34 | 14.70° 在侧面，dip +0.65 |
| 轮廓误差 front / face / above | 1.58 / 7.43 / 3.35 | 0.74 / 2.90 / 1.00 |
| depthConfidence west/east/left60/right60/above | .81/.86/.94/.60/.86 | .61/.65/.73/**.33**/.94 |
| GLB 门齿间隙 rest / **E** / A | −1.90 / +1.70 / 17.65 | −3.03 / **+2.96** / 11.89 |
| GLB 口裂 laugh / A / O / E / stretch | 28.75/34.72/20.40/15.81/39.86 | 29.79/37.30/20.26/16.57/41.13 |
| identity 口裂 A / O / E / laugh | 29.57/16.76/11.92/25.79 | 27.07/13.60/12.23/26.45 |
| A maskLandmarkError / confidence | 0.80 / 0.96 | 2.12 / 0.82 |
| 烘焙 base 贴图差（3072²，均值 / p99 / >20 占比） | — | 6.9 / 31.3 / 4.3%（集中在眉、眼周、嘴） |

### verify 逐项（LOD0）
| 检查 | v2 | v3 |
|---|---|---|
| surface | 70 flagged | 76：pucker-O 16→0，pucker-anger 24→27；新增 neutral-pucker 7、pucker-blink 7、sweep.pucker 3、mouthUpperUpBoth/Right 各 1 |
| margins | crossings 5，无 peak，max slit 1.097 | crossings 13，peak manual.mouthUpperUpBoth 13、sweep.pucker.9 4，max slit 0.903 |
| bite | 失败 top/Face 3 | **通过**（F 下唇到上门齿 0.29，swept 80 区间 0 flagged） |
| occlusion | 失败：fit.E 90° 中央支撑 1.875 | 失败：**fit.stretch +90° 缺 gapMm** |
| eyes | wink 74° 卫星块 0.375 | 同，0.562 |
| jaw / vault / audit | 通过 | 通过 |

### review（v2 23 → v3 25，`crownfix/review-diff.txt`）
消失：scan/back、scan/above、scan/below inspect，performance/parted。新增：scan/right60-depth（0.326）、performance/surprise、performance/F、occlusion×3 LOD（contacts-lod1/2 因此 blocked）。

### 查看器与贴图
- `review/vesd-viewer-v3/`（14 张 + `compare.jpg`、`compare-mouth.jpg`；`f05_compare.py` 在侧脸 mediapipe 检测失败时改用另一版的嘴中心）。5189 用完已停。
- 颅顶：正面尖锥消失成圆顶，45°/侧面轮廓更饱满（`crownfix/crown-v2-v3.jpg`）。
- 嘟嘴两侧嘴角暗斑**仍在**（07、14 与 v2 同）。surprise/speech 左嘴角下唇小尖角**消失**。speech 下门齿和下牙龈露出更多、上齿露得更少；surprise 下齿也更显。mouthUpperUp 自交在截图上看不出。
- 烘焙贴图（`crownfix/f07_bake_compare.py` → `bake-v2-v3.jpg`、`bake-scalp-v2-v3.jpg`）：v2 颅顶 UV 的灰暗色带在 v3 消失，额头到头皮过渡更均匀，没有新接缝。脸部高频细节略少（边缘 std 31.4→27.4；渲染正面 22.2→21.0），截图上 v3 皮肤略平滑。

### 新问题
- occlusion 仍失败，原因换成 stretch +90° 缺 gapMm。
- margins crossings 5→13，mouthUpperUp 自交为新增（探针 B2 已见，成因未做排除实验）。
- 侧视 depthConfidence 普遍下降，right60 0.33 < 0.55。
- A 帧 maskLandmarkError 2.12。
- speech 下齿/下牙龈外露变多（review performance/surprise、F 新增 inspect 同向）。
- `thrum.py create` 对 vesd 无法一条命令出产物（surface 必失败）。

## vesd-hair-reference（2026-12-19 16:20 起；按肖像参考路线出头发；生图 openai ChatGPT plan gpt-image-2.5-flare，体积 GPU 主机 Pixal3D，build/verify 本机 THRUM_OFFLINE=1）
产物、截图、视频、复审全部在 `attempts/vesd/hair-reference/`（详见其 README.md）。pipeline/、web/ 未改；未提交未推送。光头 6 个文件（face.glb/json、asset.json、lod0-2）构建前后 sha 一致。

| dest | 尝试 | 交付尺寸 | 请求 | 备注 |
|---|---|---|---|---|
| hair/views | 1 | 1254² | 4096² | 原 prompt（style reference）+ 尺寸句；四格边缘无头发，左右剖面镜像 IoU 0.91，鼻向与面部 views 一致 |
| hair/scalp-buzz | 1 | 1254² | 4096² | 与本地 scalp-base 逐格轮廓 IoU 0.987–0.992，偏移 ≤6 px/4096 |
| hair/scalp-mask | 1 | 1254² → NEAREST 4096² | 4096² | openai 绘制，--raw-png；与实测暗化区 IoU 0.887/0.922/0.956/0.933 |
| hair/volume.glb | Pixal3D 1 | — | — | prep.py --four → run_mv 1536 seed 42（238 s，26.3 GB，排队约 65 min）→ convert_v2（无 LUT）→ studio --stage hair 登记；投影侧面 IoU 0.90/0.89，镜像 0.48，无反 |

- 出图共 3 次。
- 坑：默认 seed 3187 构建失败（`Could not clear 1 curve paths`，颈后 1 根 guide 清不开）；hair.json 加 `"seed": 3188` 后成功（未经项目负责人确认）。Pixal3D 会补出浅肤色「帘子」，由 hair_volume.registration 的亮度 <102 过滤剔除（保留 493k/935k 三角）。convert_v2 需要 trimesh，thrum venv 没有，用 `uv run --no-project --with trimesh …`。
- scalp-mask 落盘后，凡是没写 growth:false 的 vesd 头发构建都会自动使用遮罩；knot 按原口径重建要用 `{"style":"knot","growth":false}`。
- 数字：build 25.7 s / 3.48 GB；verify 通过（2600 guides，63170 strands）；headCrossings 0，minEarMargin 5.61 mm；hair-review 四视图轮廓 IoU 0.81/0.89/0.95/0.90，流向中位角差 16/10/9/8°，肖像轮廓 IoU 0.77、ΔE 2.4。
- 独立复审（`hair-reference/review.md`）：没有阻断项，结论是「离可交付不远」。需修的几项已核实确认：鬓角和颈后的毛刷状短硬发丝、耳上的「檐」、耳前悬空的发圈、左右颞角不对称。复审说发色偏浅，按实测不成立（底色 L 8.2，肖像 9.1）。

## vesd-hair-tuned（2026-12-19 18:38 起；参考路线只调配方修一轮；本机，无出图、无 GPU、无付费调用）
产物、对比、试验表和复审都在 `attempts/vesd/hair-reference-tuned/`，详见其 README.md。pipeline/、web/、volume.glb、scalp mask 都没有改；没有提交，也没有推送。光头 6 个文件构建前后 sha256 一致。`hair-reference/` 和 `hair-knot/` 没有被覆盖。

- 最终配方 `sources/vesd/hair.json`：`{"style":"reference","volume":true,"maps":false,"growth":true,"seed":3193,"frizz":0.5,"flyaways":0.05}`。中间候选 c1 用 seed 3187（加 fly 0.05 能过构建），但独立复审发现 −X 颞部多出一团钩状发丝（回退），所有 3187 变体都有，于是换成 3193。
- 结果：#3 耳前闭合发圈已修掉，原处剩一根开口的 U 形飘丝。#1 基本没改善，右鬓从乱卷毛变成一排直短毛。#2 耳上的「檐」明显变薄，右侧还剩一道细线。#4 颞角那根折线发丝没了，凹口变小，但左右仍不对称。新出现的轻度问题有两处：额前 3 根细直散发、03 颞部一组「#」形平行短线。c3 的独立复审结论是「不能交付」，原文和我的核实见 review.md。
- 修不了的原因（都有排除实验）：(a) #1 的残留部分和 #2 来自运行时的单根发丝层，只关掉 fibres 两者就都消失了；成因是 groom 对边界 4 mm 内 38% 的 guide 截短到 0.055–0.24，children 再按最近 guide 挂上去，这几个都是代码常数。(b) #4 来自 `refine_forehead` 用肖像遮罩细化额头和颞角：在驱动里禁用它，两侧颞角发根就从 73/54 mm 变成 76/74 mm；对称化肖像 hairline、growth=false、换 10 个 seed 都不起作用。要修需要改代码或肖像遮罩，不需要重出图，也不需要重跑 Pixal3D。
- 试验：只读驱动（不写发布位置）跑了 54 组，见 `trials/table.md`；实拍候选 3 个（c1/c2/c3）。clump、lift、curl、part、tuck 在参考路线不生效。seed 和参数组合约有 40% 会报「Could not clear N curve paths」。
- 数字：构建 25.6 s；verify 通过（2600 guides，64059 strands）；headCrossings 0；minEarMargin 5.42 mm；constrained 下 head 和 neck 路径均为 0；drape fallback 1。hair-review 肖像 IoU 0.768→0.766，流向角差 15.1°→13.7°，ΔE 2.44→2.33。两段持锁共约 10 min。

## vesd-hair-codefix（2026-12-19 21:43 起；改原版 pipeline 两处头发代码；本机，无出图、无 GPU、无付费调用）
产物、diff、对比、试验表、复审和测试输出都在 `attempts/vesd/hair-codefix/`，详见其 README.md。改动的是所有角色共用的 `pipeline/hair_anchors.py`（`layout`）和 `pipeline/hair_reconstruction.py`（`refine_forehead`），共 +18/−1 行，原文件备份在 `orig/`（hair_anchors f15a565a…、hair_reconstruction 41138899…）。配方未改（seed 3193）。没有提交，也没有推送。光头 6 个文件构建前后 sha256 一致。`hair-reference/`、`hair-reference-tuned/`、`hair-knot/` 没有被覆盖。

- 复核上一轮的定位：#1 短硬毛主要来自 `inner` 短 guide（流线短，`end` 取随机值；120/137 根），截短常数只能管耳上和鬓角那部分；#2 发檐来自耳顶上方贴边界发根的**长发**子发丝，在耳廓上方向外鼓出，不是短发造成的。
- 修法：(1) `layout` 中，发根离生长边界 10 mm 以内时，短 guide（<25 mm 满额，到 55 mm 归零）的选择权重 ×0.005，过渡到 24 mm；只改变单根发丝挂哪根 guide。(2) `refine_forehead` 的修正量不超过镜像辐条上同向修正的幅度（两侧互证）。
- 结果：#4 颞角不对称和单侧缺口修掉了（最低发根 −X/+X 71.5/52.4→74.7/69.1 mm，两侧发际线平均差 7.4→1.9 mm），但右颞新出现一排反光横梯纹。#1 部分改善：边缘短发丝 779→164（耳后 182→24、颈后 331→47、耳上 63→6），08 耳后和鬓角在截图上有改善；07 耳后和颈后最显眼的那排「刷」其实是长发发梢边缘，没有变化。**#2 发檐没有修掉**（不在这两处代码里）。独立复审结论为「不能交付」，原文和核实见 review.md。
- 数字：构建 33.2 s；verify 通过（2600 guides，63934 strands）；headCrossings 0；minEarMargin 5.08；drape fallback 0；hair-review IoU 0.766→0.756，流向角差 13.7°→13.2°，ΔE 2.33→2.56。7 个头发 Python 测试 78 个用例 OK；npm test 48/48。现有测试都没有直接覆盖这两个函数。
- 坑：发际线一变，整个 groom 就会重排；反对称容差取 1、3、5 mm 时，seed 3193 都会构建失败（Could not clear N curve paths）。持锁约 4 min，用完已停查看器（5189 空闲）、释放锁。

## vesd-hair-codefix2（2026-12-19 23:34 → 12-20 00:22；再改一轮 pipeline 头发代码；本机，无出图、无 GPU、无付费调用）
产物、diff、对比、复审、测试和排除实验都在 `attempts/vesd/hair-codefix2/`，详见 README.md。

- **改动**：改了所有角色共用的 `pipeline/hair_strands.py`（`write_strands` 抽出 `fibre_occlusion`）和参考路线的 `pipeline/hair_streams.py`（新增 `hug_hairline`、`over_helix`，在 `groom` 里调用），共 +72/−14 行。原文件备份在 `orig/`（第一轮版本）。新增测试 `tests/test_hair_edges.py`，9 个用例。
- **配方**：未改，seed 3193、frizz 0.5、flyaways 0.05，一次构建通过。没有提交，也没有推送。光头 6 个文件构建后的 sha 与第一轮记录一致。
- **根因（排除实验证实）**：
  - 刷边和发檐黑线：ao 在 guide 位置取样，外沿和贴皮的发丝继承了发体内部的阴影，查看器的 coverage 项把它们画成不透明的黑色。
  - 梯纹：+X 颞部的 Tripo 壳离皮 13.8 mm（-X 为 7.4 mm），发际边缘 guide 的发根段被抬到约 9 mm。
  - 发檐：参考路线没有越过耳顶的拱，颞侧发丝在耳顶以下横穿，被碰撞修复推到耳轮外侧，形成平台。
- **结果**：#1 基本修掉，#2 修掉，#3 颈后修掉、07 耳后只部分改善（不再发黑，但仍是平行等长的直发梢）。复审结论「更好但不能交付」。新问题：09/25 发际半透明细丝变长、08 耳上灰带、长垂发压过耳廓。
- **数字**：构建 27.7 s；verify 通过（2600 guides，63934 strands）；headCrossings 0；minEarMargin 5.081；drape fallback 0。hair-review IoU 0.7558→0.7533，流向中位角差 13.17°→12.38°，ΔE 2.555→2.586。测试：7 个头发测试 78 个用例加新测试 9 个用例全部 OK，npm test 48/48。
- **坑**：
  - 在 groom 返回后抬 guide 会让 `define_locks` 报「Could not clear 2 curve paths」，要放在 groom 内部 `s.clear` 之前。
  - zsh 里 `$F` 不会按空格拆分，导致 shasum 失败，构建前那次光头 sha 没有记下来。
  - reel.py 的 `--out` 是目录。
- **收尾**：查看器 job 已停，锁 `vesd-hair-build` 和 `port-5189` 已释放。

## vesd-hair-codefix3（2026-12-20 10:32 → 11:45；第三轮改 pipeline 头发代码；本机，无出图、无 GPU、无付费调用）
产物、diff、对比、复审、测试和排除实验都在 `attempts/vesd/hair-codefix3/`，详见 README.md。

- **改动**：
  - `pipeline/hair_streams.py`，参考路线：新增 `lower_hairline_band`，耳后 30 mm 外不作用；`over_helix` 加了一条不抬的条件。
  - `pipeline/hair_tails.py`，参考路线专用：新增 `over_pinna`，在 `fit_tails.add` 里拒收跨耳笔画；`Attachments.__init__` 不再用贴皮发根段作接点。
  - `pipeline/hair_fit.py`，所有路线共用：`Scalp.density` 加强耳后和颈后的羽化。
  - 共 +60/−2 行。原文件备份在 `orig/`（第二轮版本）。`tests/test_hair_edges.py` 用例从 9 个增加到 18 个。
- **配方**：未改，seed 3193、frizz 0.5、flyaways 0.05，正式构建一次通过。没有提交，也没有推送。光头 6 个文件构建前后 sha 一致。
- **根因**（排除实验证实）：
  - H1 亮斑：+X 发际带上方的发体被 Tripo 壳抬起，贴皮的平行发根段露在下方，主高光连成一片。
  - H3 压耳：fit_tails 从无头的头发侧面照测得的飘丝，在 3D 里横跨耳廓。跨耳的 5 根全是观测笔画。
  - H4 09 残影：测量飘丝接在 hug 贴皮的发根段上，从发根就离开发体。
  - H2：梳齿是发根端，不是发梢。
- **结果**：H1 修掉，H3 修掉，H5 的 U 形飘丝修掉；H2、H4、H5 的 # 只是部分改善，# 未定位。
- **新问题**（本轮引入，待统筹定取舍）：
  - 额角/额头出现半透明测量飘丝，是改动 4 的副作用。
  - 发际颞部出现乱卷和翘簇（02/23、09/25、04/06），04/11 有直棍丝。原因是 `lower_hairline_band` 触发了下游 guide 整体重排（555 根位移超过 5 mm）。
  - 第一次复审发现的发髻变扁已经修掉（band 不再作用于耳后）。
- **数字**：
  - 构建 25.8 s；verify 通过，2600 guides，62579 strands（修前 63934）；headCrossings 0；minEarMargin 5.081。
  - hair-review：IoU 0.7533→0.7623；流向中位角差 12.38°→14.34°（变差）；ΔE 2.586→2.615；east/face 细发 recall 下降。
  - 测试：7 个头发测试 78 个用例 + test_hair_edges 18 个用例全部 OK，npm test 48/48。
  - 试验构建 14 次，其中 3 次报 Could not clear。
- **复审**：两次独立复审。第一次发现发髻变扁和头侧翘簇，前者已修掉。第二次结论是「更接近 concept，但不能交付」：差在发际的乱卷翘簇、耳后刷子发梢、发体的灰白碎点和直棍丝。我逐条核实，见 review.md。
- **坑**：
  - 发际 band 这类「局部」几何改动会让下游 lock 的分配整体重排，其他机位跟着变（07 的平均像素差达 8）。每改一次都要全机位重新复审。
  - 拒收测量笔画会改变整个随机构型，return None、拒收并计入预算、仅单视角拒收三种写法分别报 Could not clear 1/5/1。只能挪接点。
  - locate.py 不考虑头部遮挡，结论必须用染黑实拍核实。
  - 试验构建不能并行（_catalog 锁）。
  - PIL 默认字体写不了中文。
- **收尾**：查看器 job 已停。
