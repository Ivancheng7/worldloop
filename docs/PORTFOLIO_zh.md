# WorldLoop：交互式世界模型的闭环评测与诊断套件（开源项目说明 · 中文）

> 代码：`C:\Users\27236\Desktop\vla`（`worldloop/`）
> 协议：`docs/PROTOCOL.md`｜数据卡：`docs/DATASET.md`｜结果分析：`docs/RESULTS.md`｜机生榜单：`docs/RESULTS_leaderboard.md`
> 状态：**v0.3.0**（核心集 **25/25** + OOD **15/15** 四系统全覆盖；升级四支柱 `World Score`、过旋转地板防污染、`frame_integrity` 硬门禁、`worldloop viz` 离线 HTML 体检报告与同屏对比动图、`calibrate`/`verify`/`--shard`/`--mini`、Docker 与 CI）

---

## 一句话

开源了一套**闭环 + 解析真值**的交互式世界模型评测与可视化诊断套件：用 24 张 CC0 全景图构造可控相机轨迹，
把解析计算出来的真值光流当作标尺，测四件事——**动作是否被准确跟随（方向+增益）**、**转一圈回来还是不是同一个世界**、**物体离屏后还在不在**、**换一个动作会不会真按指令分叉**——并一键生成**零外链离线 HTML 体检报告**、**多模型同屏对比 GIF/MP4** 与单卡实测 `s/vid-s` 耗时/显存。

## 为什么现在做这个

1. 2026 年的世界模型综述（`world-model-benchmarks.github.io`）指出显著的 **Evidence Gap**：大量基准停留在开环视频打分，真正做闭环（模型输出回灌成下一步输入）并检验"回到之前看过的地方，世界是不是还是那个世界"的基准极少——而这恰恰是世界模型和视频生成器的分水岭。
2. 现有动作评测依赖参考视频或付费 API 裁判，复现性差；物理评测依赖昂贵人工标注。
3. 我们利用**纯旋转透视视图是全景图的解析函数**："真值前向光流""精确回访位姿""遮挡区间"全可闭式解出，零标注、零参考视频、零付费裁判。

## 我做了什么（v0.3.0）

### 1) 评测集与协议：24 张 CC0 全景图，6 大协议，三档规模

| 协议 | 脚本 | 时长 | 测什么 |
|---|---|---|---|
| `loop360` | 向右转 3×2s（60°/s） | 6s | 转满 360°，回到起点还是不是同一个场景 |
| `occlusion` | 右转 2s → 静止 2s → 左转 2s | 6s | 3 个探针区域离屏 4s 后是否还原 |
| `pitch_ud` *(v0.3 新增)* | 抬头 2s（30°/s）→ 低头 2s（−30°/s） | 4s | 垂直俯仰控制、轴纯度、换向延迟与回访 |
| `null_action` | 静止 4s | 4s | 世界静止时会不会自己漂移（运动地板） |
| `drift` | 连续右转 18s（三整圈） | 18s | 多圈长时记忆衰减（`drift_loop1/2/3_dino`、`rollout_dino_auc`） |
| `counterfactual` | 静止 2s →（左转/右转/静止）2s → 回转 2s | 6s | 动作分叉、左右互分、光流方向校验与静止支漂移 |

三套确定性用例清单（跨平台 POSIX 路径，零硬编码反斜杠）：
- **锁定基准集**（`cases/` **25 条** + `cases_ood/` **15 条**）：当前 4 个系统 100% 全覆盖实测数据所在。
- **v0.3 扩充集**（`cases_v03/` 20 场景 **110 条** + `cases_v03_ood/` 4 场景 **24 条**）：补齐 `pitch_ud`、6+2 条 `drift` 与 8+2 组反事实，为云端多模型/多种子大榜做好准备。
- **WorldLoop-Mini**（`--mini` / `--preset mini`，4 场景 **~20 条**均衡快检档）：覆盖全协议，几分钟跑完快速体检。

### 2) 四支柱指标、防作弊校准与 `World Score`

- **Control（动作控制）**：`flow_cos`（分母加 `max(|pred|, 1.0)` 抑制 RAFT 零点噪声，使 `static` 从 5.7/13.5 归零至 **0.1/0.2**）、`flow_gain_score`（乘性对称增益 `min(ρ, 1/ρ)`，欠转 0.5× 与过转 2× 同罚 0.50）、`axis_purity`（按段对齐 yaw/pitch 指令轴）、`switch_latency_frames`。
- **Memory（空间记忆）**：`revisit_dino_norm`、`revisit_ssim_norm`、`permanence_dino_norm`——全部相对**负样本地板**归一化；v0.3 新增**过旋转位姿过滤**（`revisit_floor_source` / `revisit_floor_excluded_overrot`，排除过转回绕到起点 90° 内的伪负样本）并上榜**光流积分估计位姿回访** `revisit_dino_est_pose`（彻底解耦"增益不准"与"场景遗忘"）。
- **Stability（时序稳定）**：`null_motion_px`、`drift_slope_per_s`、`chunk_boundary_dino_jump`（chunk 接缝超额 DINO 跳变），同步上榜 `rollout_dino_auc`、`drift_loop{1,2,3}_dino` 与首帧重建保真 `recon_dino/ssim`。
- **Causality（反事实因果）**：动作-静止分歧 `cf_action_sep` × 左右动作互分 `cf_lr_sep` × 双支光流方向几何平均 `cf_dir_score` × 静止支特异性 `1/(1 + cf_null_drift/0.25)`，堵死"左右同向作弊"与"反向作弊"。
- **四支柱总分（按样本等权聚合）**：
  `World Score = Control^0.30 × Memory^0.30 × Stability^0.20 × Causality^0.20`
  （旧版 `Ctrl×Mem = sqrt(Control × Memory)` 并列展示便于对照）。任一激活支柱归零即总分归零，`static` 与无动作 `wan_t2v` 均被精准压到 **0.0**。
- **完整性硬门禁与归一化耗时**：
  - `frame_integrity` 写入 `aggregate` 并在榜单展示 `PASS` / `FLAGGED` / `UNVERIFIED`（自动识别 `intentional_freeze`），支持 `report --strict-integrity` 拒收作弊/导出器回放跑批；
  - 耗时统一改报时长加权归一化 **`s/vid-s`**（每生成 1 秒视频所需墙钟秒数 = `1 / realtime_factor`），消除 2s/4s/18s 混算失真。

### 3) 工程与产品化能力（v0.3 新增）

- **`worldloop viz` 可视化诊断体检套件**（`worldloop/viz/`）：
  - `worldloop viz report`：零外部 CDN 的单页离线 HTML 体检报告（暗/亮主题切换、四支柱得分卡与 `Integrity` 徽章、可排序总榜、5 张内联交互式 SVG 图表——雷达图/协议柱状图/增益超调散点图/记忆地板幻觉审计图/多圈衰减曲线、自动挑出的 Smoking-Gun 翻车胶片条卡片、可搜索可展开的逐用例浏览器）；
  - `worldloop viz compare`：多模型同屏同步对比 GIF / MP4（广播级 HUD：实时矢量动作指令图标、阶段进度条、单面板状态灯与关键指标条）；
  - `worldloop viz showcase`：一条命令自动筛选各协议最具反差的翻车案例，批量渲染同屏 GIF/MP4 并内链进 HTML 体检报告。
- **`worldloop calibrate`**：标准化前置相机增益扫参校准（含 2 秒 `--oracle-check` 无权重冒烟）。
- **`worldloop verify`**：第三方提交包强校验（严格 RFC 8259 JSON、数值范围、100% 覆盖率、`meta.json` 溯源、`frame_integrity` 反作弊门禁）。
- **吞吐与复现**：锁定 `Raft_Large_Weights.C_T_SKHT_V2` + RAFT 批处理（`batch_size=8`）；支持多卡确定性分片 `--shard k/N`；配套 `Dockerfile`（CPU/CUDA 双构建）与 GitHub Actions CI（`.github/workflows/ci.yml`）。

---

## 结果（v0.3.0，Core 25/25 + OOD 15/15 四系统全覆盖，单卡 RTX 5060 Ti 16GB）

括号 `[lo, hi]` 为按协议分层 + 耦合反事实组的 **95% 百分位 Bootstrap 置信区间**（2,000 次重采样，样本等权；样本数 `< 2` 如 OOD 单组反事实不报虚假零宽区间）。所有跑批均通过 `frame_integrity` 校验（`PASS`）。

### 核心集 Core（25/25 全覆盖）

| 系统 | Integrity | Control | Memory | Stability | Causality | Ctrl×Mem (v0.2) | **World Score** | s/vid-s |
|---|---|---|---|---|---|---|---|---|
| `oracle_sim`（解析渲染上界） | PASS | 96.4 [96.0, 96.5] | 98.7 [98.5, 98.8] | 92.3 [87.5, 97.6] | 100.0 [82.1, 100.0] | 97.5 | **96.9** [92.6, 98.0] | 0.73 |
| `yume_5b`（5B 交互世界模型） | PASS | 75.5 [72.2, 78.6] | 6.4 [3.4, 9.4] | 26.0 [23.7, 28.1] | 22.3 [8.1, 24.9] | 22.0 | **22.8** [16.6, 25.7] | 89.46 |
| `static`（冻结帧退化基线） | PASS | 0.1 [0.1, 0.1] | 98.7 [98.5, 98.8] | 99.9 [99.9, 99.9] | 0.0 [0.0, 0.0] | 3.3 | **0.0** [0.0, 0.0] | 0.002 |
| `wan_t2v`（1.3B 文生视频负对照） | PASS | 24.2 [20.1, 27.9] | 5.0 [3.3, 6.5] | 41.3 [32.9, 51.6] | 0.0 [0.0, 0.0] | 11.0 | **0.0** [0.0, 0.0] | 36.81 |

### OOD 校准集（4 张留出全景图，15/15 全覆盖）

| 系统 | Integrity | Control | Memory | Stability | Causality | Ctrl×Mem (v0.2) | **World Score** | s/vid-s |
|---|---|---|---|---|---|---|---|---|
| `oracle_sim_ood` | PASS | 96.5 [96.5, 96.6] | 98.0 [97.4, 98.5] | 94.1 [83.7, 98.9] | 100.0 | 97.3 | **97.2** [94.9, 98.1] | 0.73 |
| `yume_5b_ood` | PASS | 72.1 [67.9, 76.8] | 6.6 [3.2, 10.3] | 30.0 [28.9, 31.1] | 48.1 | 21.8 | **27.3** [21.9, 31.2] | 90.65 |
| `static_ood` | PASS | 0.2 [0.1, 0.3] | 98.0 [97.4, 98.5] | 99.9 [99.9, 99.9] | 0.0 | 4.5 | **0.0** [0.0, 0.0] | 0.002 |
| `wan_t2v_ood` | PASS | 18.7 [16.5, 20.6] | 4.6 [2.8, 6.3] | 16.7 [4.7, 51.4] | 0.0 | 9.3 | **0.0** [0.0, 0.0] | 35.62 |

### 核心方法论与实证发现

1. **三明治标定彻底封死退化捷径**：v0.2 中 `static` 凭 RAFT 零点噪声在 `Ctrl×Mem` 上拿到 23.7（反超 `yume_5b` 的 20.0）；v0.3 抑制零点噪声后 `static` 的 `Ctrl×Mem` 骤降至 **3.3**（OOD 4.5），接入四支柱 `World Score` 后 **`static` 与无动作 `wan_t2v` 双双归零（0.0）**，上界 `oracle_sim` 稳居 **96.9 / 97.2**，`yume_5b` 为 **22.8 / 27.3**。
2. **方向基本对了，增益按场景飙偏 3 倍**：Yume 核心集 `flow_cos = 0.959`（整圈 0.994），但 6 个场景的 `loop360` 实际光流积分偏航达 **271° / 298° / 398° / 559° / 710° / 759°**（均值 499°，`flow_gain_score = 0.692`），在低纹理房间直接转出两圈多。
3. **转一圈就丢世界——且用 `revisit_dino_est_pose` 排除了"只是增益偏了没忘"**：Yume 核心集原始 `revisit_dino = 0.331` 甚至**低于**自身负样本地板 **0.374**（归一化 `0.049`，Memory **6.4**）；即使按它自己实际光流转到的角度去渲染全景真值比对，`revisit_dino_est_pose` 依然只有 **0.324（Core）/ 0.261（OOD）**（Oracle 0.993/0.992），证实是真正的场景遗忘与幻觉，而非单纯转过头。
4. **负样本地板揭穿 OOD 18 分虚高幻觉**：Yume 的 OOD 原始 `revisit_ssim`（0.622）看似远高于 Core（0.547），但 OOD 负样本地板同步跳升到 **0.572**（Core 0.488）；扣掉地板后 Memory 基本持平（6.4 → 6.6），避免把户外/夜景平滑纹理误读成"出分布记忆更强"。
5. **18 秒多圈持续衰减与离屏即失忆**：18s `drift` 三圈回访 DINO 单调下跌 **0.366 → 0.269 → 0.227**（Oracle 0.999 → 0.999 → 0.999；`rollout_dino_auc` 0.437 vs 0.644）；探针持久性 `permanence_dino = 0.214` 紧贴地板 `0.214`（归一化 `0.014`），物体一离屏即消失。
6. **静止动作下狂漂**：指令完全静止（`null_action`）时，Yume 核心集平均漂移 **42.13 px/帧**（OOD 15.94；Oracle 0.023），在 `small_empty_room_2` 甚至原地空转出 **+363°** 幽灵旋转；无法表达"不变化"就难以作为策略交互环境。
7. **反事实 + 接缝跳变精准区分世界模型与视频生成器**：`wan_t2v` 动作支与静止支逐字节一致（`cf_action_sep = 0.000`、`cf_lr_sep = 0.000`、`cf_dir_score = 0.000`，Causality **0.0**），且 chunk 接缝跳变高达 **`0.236 / 0.299`**（Yume 仅 `0.033 / 0.015`，Oracle `0.009 / 0.003`）。
8. **真实部署代价**：16 GB 消费卡（544×960 / 4 steps）下 Yume 需 **89.5–90.6 s/vid-s**（0.011× 实时，峰值显存 13.62 GB）；Wan 为 **35.6–36.8 s/vid-s**（0.027–0.028× 实时，4.73 GB）。"装得下"远不等于"能交互"。

---

## 值得讲的工程与方法论坑

1. **RAFT 前向/后向光流符号约定**：第一版解析光流算在 `cam1` 网格上与 RAFT 差负号，Oracle `flow_cos = −0.997`，改算 `rotation_flow_forward` 修正。
2. **相机右手系镜像 bug**：早期 `r = f × up` 导致画面水平镜像，修正为 `r = up × f` 并在 `tests/test_pano.py` 锁定断言（右转 7.5° 内容平均位移 < −10 px）。
3. **RAFT 零点噪声与比值指标失效**：v0.2 中 `ASR = post/pre` 因确定性模型分母为 0 饱和失效；`static` 因零点噪声骗取 Control 5.7–13.5。v0.3 全面转向无分母奇异的物理尺度指标 + `max(|pred|, 1.0)` 噪声抑制。
4. **过旋转负样本地板污染**：高增益模型在指令 120°–240° 区间可能已经绕回 360° 起点，v0.3 叠加光流积分位姿角距 ≥90° 过滤（记录 `revisit_floor_source` 与 `revisit_floor_excluded_overrot`）。
5. **导出器 buffer 复用静默抬分**：v0.1 Yume 在 chunk 边界静默冻结回放帧反而让保真与静止指标虚高，靠帧级 md5 哈希抓出；现已固化为 `frame_integrity` 指标、`report --strict-integrity` 与 `worldloop verify` 门禁。
6. **不同长度 rollout 的耗时失真 & 守护进程显存残留**：原 `s/chunk` 混算 2s/4s/18s 导致口径偏差，现已改为时长加权 `s/vid-s`；Yume 适配器启动前自动检测空闲显存并列出残留 `yume_cli.py --serve` PID。

## 局限与下一步

- **当前局限**：纯旋转 3-DoF（Track-A，无平移视差与物理接触）、8 fps / 720p、单静态全景、梯度探针块、当前实测跑在单卡单 `seed=42` 的 25+15 锁定集上。
- **下一步路线（详见 `docs/HANDOFF.md`）**：
  1. **Phase 1.5（云端多模型大榜）**：租用云端 A100/H100 在 `cases_v03`（110+24 条）上跑齐 5–8 个主流开源世界模型（Matrix-Game、HY-WorldPlay、LingBot-World、Yume 全分辨率、官方 Wan2.1-I2V 等，多 seed）并上线 HF Space Leaderboard；
  2. **Phase 2（Track-B 6-DoF 3DGS + 画质 + 人类对齐）**：基于开源 3DGS 场景 + `gsplat` 扩展 6-DoF 平移视差与遮挡显露，接入 VBench/Q-Align 画质维度，并补齐 300–500 对双盲人类偏好对齐实验。
