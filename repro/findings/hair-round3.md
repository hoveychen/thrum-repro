# vesd 头发 codefix3：右颞亮斑、耳后梳齿、长垂发压耳、发际残影/耳上灰带、#形短线与耳前U形飘丝

本轮在第二轮定版（`../hair-codefix2/`）的基础上，改了三个 pipeline 文件：`pipeline/hair_streams.py`、`pipeline/hair_tails.py`、`pipeline/hair_fit.py`。`tests/test_hair_edges.py` 的用例从 9 个增加到 18 个。

- 没有提交，也没有推送。
- 没有出图（没调 gpt-image），没用 GPU。
- 配方未改：seed 3193、frizz 0.5、flyaways 0.05，没有换 seed。
- 改前的文件备份在 `orig/`（含 `sha256.txt`）。

修前用的是 `../hair-codefix2/shots/`，修后是 `shots/`，共 19 张。修后截图与试验构建 `exp/b_back` 的拍摄逐字节相同。

## 结果

| 问题 | 结论 | 证据 |
|---|---|---|
| H1 右颞亮斑（01、22、20） | **修掉**。成片亮斑和残留碎点都没有了。上部有零星灰白短线，程度和修前相同 | `compare/H1-temple-glint.jpg` |
| H2 耳后平行等长的「梳齿」（07、24） | **部分改善**。边线发根齿变稀、过渡更软，但仍是同向、长度接近的短梢 | `compare/H2-behind-ear.jpg` |
| H3 长垂发纵向压耳廓（07、24、10、08、03、12） | **修掉**。只有 10 的耳轮顶上缘还搭着几根发 | `compare/H3-over-ear.jpg` |
| H4 09/25 发际竖向残影 | **部分改善**。描边残影和两根竖丝没了，但额头上垂着一束半透明弯丝 | `compare/H4-hairline-ghost.jpg` 上两行 |
| H4 08/26 耳上灰带 | **收窄、变淡**，没有消失 | `compare/H4-hairline-ghost.jpg` 下两行 |
| H5 颞部 # 形短线（03、10） | **部分改善，未定位**。短交叉线少了，03 变成几根长弧线交叉 | `compare/H5-hash-and-U.jpg` 第 1、3 行 |
| H5 耳前 U 形飘丝（08） | **修掉** | `compare/H5-hash-and-U.jpg` 第 2 行 |

- 全机位对比：`compare/views-{1,2,3}.jpg`，左修前，右修后。
- 表情 Reel：
  - `reel/vesd-reel.mp4`：24 fps，461 帧。
  - `reel/vesd-reel-before-after.mp4`：修前修后并排。
  - `reel/frames/contact-sheet-before-after.jpg`：抽帧拼图。
  - 表情过程中头发没有跳变或穿插。
- 复审原文和我的核实见 `review.md`。

## 新问题（都由本轮改动引入，已核实）

1. **额头上的半透明细丝**，出现在 01/20/22 右额角 (655-685, 353-393)、02/23 (600-645, 343-403)、09/25 (691-719, 351-429)。
   - 来源已染黑核实（`exp/cmp_anc2.png`）：是 3 条从头发侧面照测得的颞前飘丝（guide 2337/972/2055）。改动 4 让它们不再接在贴皮的发根段上，而是改从发际更深处接出，在额角皮肤上露了出来。
   - 替代方案是撤掉改动 4：01 会干净，但 09 的竖向残影会回来。
   - 直接拒收这几条笔画，三种写法都报 Could not clear，已放弃。
2. **发际颞部的乱卷和翘簇**：
   - 02/23 有黑色乱卷团 (610-660, 293-333)。
   - 09/25 颞外有环状卷发翘出轮廓 (800-897, 307-440)。
   - 04 发际有毛刺 (303-357, 277-344)。
   - 06 头侧和头顶轮廓上有发丝翘起。
   - 04/11 有几根浅色直棍状发丝（较轻）。
   - 来源：H1 的改动 `lower_hairline_band`。累积试验里 helix→bh 这一步首次出现，只加 helix 时没有（`diagnostics/N2-N3-attrib.jpg`）。band 改变了发体高度，下游 lock 的分配和路由跟着整体重排：555 根 guide 位移超过 5 mm，有的末端换到了发髻另一侧。这和「Could not clear」属于同一种构型敏感性。
   - 修不掉它就要放弃 H1：耳前只要有 band，三种变体里都有翘簇（`diagnostics/N2-N3-variants.jpg`）。
3. **第一次复审发现的 05 发髻变扁，已修掉**。成因同上：band 也作用到了颈后。现在 band 在耳后 30 mm 以外不再作用（改动 1b），发髻恢复圆形。

## hair-review 前后（`hair-review/vesd/review.json`；中间一列是上一版 `stale-v2/`，仅供参考）

| 指标 | codefix2 | stale-v2 | codefix3 定版 |
|---|---|---|---|
| portrait IoU | 0.7533 | 0.758 | **0.7623** |
| 流向中位角差 | 12.38° | 13.63° | **14.34°（变差）** |
| 流向平均角差 | 16.89° | 17.69° | 18.86° |
| ΔE（medianColorDistance） | 2.586 | 2.628 | 2.615 |
| edgeMm | 2.65 / 6.1 | 2.59 / 5.83 | 2.52 / 5.7 |
| face fineHair 面积 / recall | 226.5 / 0.594 | 154.8 / 0.513 | 171.6 / 0.515 |
| west fineHair 面积 / recall / IoU | 701.8 / 0.831 / 0.894 | 479.9 / 0.781 / 0.873 | 615.1 / 0.767 / 0.887 |
| east fineHair 面积 / recall / IoU | 654.6 / 0.838 / 0.901 | 408.7 / 0.775 / 0.879 | 524.8 / 0.710 / 0.892 |
| back fineHair 面积 / recall / IoU | 460.4 / 0.888 / 0.958 | 356.7 / 0.876 / 0.949 | 419.8 / 0.892 / 0.957 |
| 发丝数 | 63934 | 62579 | 62579 |

- 流向角差变差，是本轮最明确的负面指标。face、east 两个视角的细发 recall 也下降了。
- 推断：主要来自两处。一是 band 带来的 guide 重排，二是改动 3、4 去掉或挪走了一部分测量飘丝。
- 发丝数减少 1355 根，来自改动 5（只有带它的构建才减少）。
- 以上推断没有逐项拆分验证。

## 根因（证据在 `exp/` 和 `diagnostics/`，过程记录在 `FINDINGS-wip.md`）

- **H1**：hug_hairline 只把边缘发根段贴回头皮，+X 发际带上方经过的发体仍被 Tripo 壳抬着。经过发际带的发丝离皮 p50/p90：+X 为 3.9/13.8 mm，−X 为 2.6/7.8 mm（`scripts/bandcover.py`）。斜看时，贴皮的平行发根段露在抬起的发体下方，方向一致，主高光连成一片。只关主高光瓣时亮斑就消失（`exp/cmp_sh.png`）。
- **H2**：上一轮说的「发梢」不对。07 的梳齿是 −X 发丝**发根端的前 10 个采样点**（`exp/cmp_h2b.png`），发根贴皮、没有被抬起。下面的成因是推断，只有部分实验支持：边缘密度到边界仍有 42%，同向的发根从同一条边线冒出，皮肤从齿缝里透出来。降低耳后边缘密度后，齿变稀了。
- **H3**：压耳廓的是 fit_tails 从无头的头发侧面照（east/west）测得的飘丝。照片里没有耳朵，所以这些笔画在 3D 里正好横跨耳廓。最终 guide 里跨耳的有 5 根，全是观测笔画（`scripts/earcross.py`）。第二轮的 over_helix 还把其中两根的中段抬上了拱顶，变成竖直下落。
- **H4 09**：竖垂丝是 view1/ray54 那条测量飘丝。它接在 hug 贴皮的发根段上，release 0.11，几乎从发根就离开发体，挂在额头皮肤上。关掉 hug 后竖丝消失；关掉贴皮 ao 规则后外观不变。这推翻了上一轮「贴皮规则」的推断。
- **H4 08 灰带**：ao 改回按 guide 取样后，又变回修前的深色硬边（`exp/cmp_gao.png`）。所以剩下的灰带是第二轮设计的结果，本轮不再动。
- **H5 #**：染黑了几组候选发丝（guide 644/905、2276/796、530 等），画面都没有变化，没能定位。locate.py 的投影不考虑头部遮挡，曾经误导过一次。

## 改动（`pipeline.diff`，相对 `orig/`；hair_streams +29/−0，hair_tails +23/−0，hair_fit +8/−2，test_hair_edges +125/−0）

1. **`hair_streams.lower_hairline_band(s,p,keep=.35)`**：新函数，在 `groom` 里紧跟 `hug_hairline` 调用。修 H1。
   - 发丝点的皮面投影离生长边界不到 20 mm 时（到 32 mm 渐变为 0），离皮高度超过 3 mm 的部分只保留 35%。
   - **1b**：从耳后缘起，到耳后 30 mm 渐变为 0，`ramp(back-30,back,z)`。这是为了不压扁发髻。
2. **`hair_streams.over_helix`**：在耳廓前后范围内、还会落到拱带以下（`y<top-36`）的 guide 不抬。修 H3 的竖直下落。
3. **`hair_tails.over_pinna(s,q,depth=14.,count=3)`**：新函数。`fit_tails` 的 `add()` 里加 `if over_pinna(s,q):return 'overEar'`，拒收横跨耳廓的测量笔画。共拒收 15 条，跨耳 guide 从 5 根降到 0。修 H3 和 H5 的 U 形飘丝。
4. **`hair_tails.Attachments.__init__`**：border<12 mm 且弧长<35 mm 的贴皮发根段，不再用作测量飘丝的接点。修 H4 的 09 残影，同时带来新问题 1。
5. **`hair_fit.Scalp.density`**：加强耳后和颈后的边缘羽化（`z<back+4→back-8`、`y<top+12→top-4`）。下限从 0.42 改为 0.08，满密度距离从 6.6 mm 改为 12 mm。前发际不变。修 H2（部分）。

`git diff --stat` 相对 HEAD，含第一、二轮的改动，仅作核对：hair_fit 10、hair_streams 69、hair_tails 23。

## 对其他角色的影响（推断）

- 改动 1–4 只在参考路线里生效。`hair_streams` 是参考路线专用；`fit_tails`（它会用到 `Attachments` 和 `over_pinna`）唯一的调用方是 `hair_streams.groom`。用预设路线（knot）的角色不受影响。
- 改动 5 `Scalp.density` 是所有路线共用的。`hair_anchors` 的发根抽样和 `hair_cards` 的卡片密度都调用它，所以任何有头发的角色，耳后和颈后的边缘发根都会变稀。
- 目前 `web/public/characters/` 只发布了 vesd，其他角色没有构建，所以以上都没有实测。

## 验证

- `THRUM_OFFLINE=1 thrum.py hair vesd`：通过，25.8 s（`hair-codefix3-build.log`）。2600 guides，headCrossings 0，minEarMargin 5.081，没有报 Could not clear。
- `--verify`：通过，62579 strands（`hair-codefix3-verify.log`）。
- 光头 6 个文件构建前后 sha 一致（`bald-sha-before.txt`、`bald-sha-after.txt`）。脸部像素修前修后为 0 差异。
- 测试结果在 `tests/after-*.txt`：
  - test_hair 34、contours 3、drape 5、edge 9、nape 4、measured_hair 16、scalp_reference 7，全部 OK。
  - test_hair_edges 18 个 OK，其中新增 9 个，覆盖 band 及其耳后条件、over_helix 新条件、over_pinna、Attachments 排除、density 耳后羽化。去掉相应代码时，对应用例会失败。
  - npm test 48/48。
- 本轮共做了 14 次试验构建，其中 3 次报 Could not clear，都是拒收笔画类的写法，其余全部通过。

## 目录

- `orig/`：改前备份。`pipeline.diff`：本轮 diff。
- `shots/`、`compare/`、`reel/`、`hair-review/`、`tests/`：正式产物。
- `exp/`、`scripts/`、`diagnostics/`：排除实验。
- `stale-v1/`：带宽 15/25 的版本，已作废。
- `stale-v2/`：band 不限耳后的版本，已作废；第一次复审针对的就是它。
- `review.md`、`review-crops/`：独立复审。
