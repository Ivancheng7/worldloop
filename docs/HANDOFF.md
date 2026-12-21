# WorldLoop Handoff — Benchmark 战略定位、现状审计与升级路线图

> **更新日期**：2026-12-01  
> **工作区**：`<repo-root>` (`worldloop/`)  
> **本 Session 性质**：只读代码审计 + 2025–2026 世界模型 Benchmark 生态调研 + 战略规划（**未修改任何源码、数据或实验结果文件**，仅新增本文档）。

---

## 1. 用户目标与待确认约束

- **核心目标**：将 `WorldLoop` 做到能被学术界或开源社区真正认可——**发顶会论文（NeurIPS E&D / ICLR / CVPR）** 或 **开源项目达到 1,000+ GitHub Stars**（理想情况为“一鱼两吃”）。
- **尚未拍板的 3 个关键约束（下个 Session 开场优先确认）**：
  1. **云算力预算**：是否愿意投入约 1,000–3,000 元租云端 A100/H100 跑批（靠本地单张 RTX 5060 Ti 16GB 无法在合理时间内完成多模型 × 多 seed 榜单）；
  2. **时间与人力**：个人单打独斗还是有实验室/合作者？计划先投入 2 周做开源市场验证，还是直接按 6–8 周冲顶会节奏推进？
  3. **第一枪切入点**：优先收口 `v0.3` 代码/文档债、先做高传播度的 HTML 体检报告与对比动图，还是直接启动 Track-B（6-DoF 3DGS）原型？

---

## 2. 工作区真实状态快照（截至 2026-12-01）

### 2.1 Git 状态
- **HEAD**：`4bb4a37`（`v0.2.1: score memory against a negative-pair floor, add the OOD run`）
- **未提交工作区改动（实为 `v0.3.0` 升级，`pyproject.toml:7` 与 `worldloop/__init__.py:3` 已改 `0.3.0`）**：
  - 已修改（18 个文件）：`data/panos/panos.json`、`docs/DATASET.md`、`docs/PROTOCOL.md`、`docs/RESULTS_leaderboard.md`、`pyproject.toml`、`results/{oracle_sim,oracle_sim_ood,static,static_ood,wan_t2v,yume_5b,yume_5b_ood}/metrics.json`、`scripts/fetch_panos.py`、`worldloop/{__init__.py,cases.py,cli.py,metrics/protocol.py,report.py}`。
  - 未跟踪新增：`cases_v03/`、`cases_v03_ood/`、`tests/test_v03.py`、`results/wan_t2v_ood/`、`scripts/run_backfill.ps1`、`docs/VLA_KNOWLEDGE_MAP.md`、`_tmp/`。

### 2.2 v0.2 → v0.3 核心演进与现状错位
| 维度 | v0.2（README / RESULTS.md 仍在展示） | v0.3（工作区最新代码） |
| :--- | :--- | :--- |
| **场景与用例** | 10 张 CC0 全景；`cases/` 25 + `cases_ood/` 15 | 24 张 CC0 全景（16 室内 + 8 室外）；`cases_v03/` **110 条** + `cases_v03_ood/` **24 条** |
| **协议** | `loop360`, `occlusion`, `null_action`, `drift`, `counterfactual` | 新增垂直俯仰 **`pitch_ud`**（20+4 条）与可选 `pitch_occlusion`；扩充 `drift`（6+2）与 `counterfactual`（8+2 组） |
| **控制与防作弊** | `flow_cos`, `flow_mag_ratio`, `axis_purity`, `switch_latency` | 新增 `flow_gain_score`；`flow_cos` 分母加 `np.maximum(pn, 1.0)` 抑制 RAFT 零点噪声（`static` 总分从 23.7 降至 **2.8**） |
| **记忆与因果** | 负样本地板归一化 `*_norm`、`cf_action_sep`、`cf_null_drift` | 新增 `chunk_boundary_dino_jump`、`rollout_dino_auc`、`revisit_dino_est_pose`（光流积分估计位姿回访）、`cf_lr_sep`、`cf_dir_score` |
| **统计与测试** | 简单 bootstrap std；单 run | 分层耦合 95% CI（`stratified_bootstrap_ci`）、多种子聚合、`--json-out`；新增 `tests/test_v03.py`（全仓 ~46 个单测） |

**重要现状错位**：
1. 现有所有真实成绩仍跑在 **v0.2 旧集**上（经 `run_backfill.ps1` 补全至 25/25 Core + 15/15 OOD，并用 v0.3 评分器重算写入 `docs/RESULTS_leaderboard.md` 与 `results/leaderboard_v03.json`，单 `seed=42`）。
2. **`cases_v03`（110 + 24 条）尚无任何真实学习模型跑过**（仅 `_tmp/v03_smoke/` 有 16 条 `oracle`/`static` 冒烟）。
3. **主文档严重滞后**：`README.md`、`docs/RESULTS.md`、`docs/PORTFOLIO_zh.md` 仍停留在 v0.2 旧覆盖数（如 Yume 19/25、Wan 12/25、`static 23.7 > yume 20.0`），与最新 `docs/RESULTS_leaderboard.md`（全 25/25+15/15、`static 2.8 vs yume 20.0`）矛盾。

### 2.3 模型适配器现状
- `oracle` / `static`：跑通 v0.2（25+15）+ v0.3 16 条冒烟。
- `yume`（Yume-5B，当前唯一有真实分数的交互式世界模型）：RTX 5060 Ti 16GB 跑通 v0.2（25+15），降配运行（`544×960 / 4 steps / seed=42`，单 2s chunk ~191s），未跑 v0.3 / `pitch_ud` / 多 seed。
- `wan`（Wan2.1-T2V-1.3B 负对照）：跑通 v0.2（25+15），但 text encoder 系本地 fp8→bf16 非官方微调版，且未实现 `meta()`。
- `matrix_game_space`（Matrix-Game 3.5）：几何与 fake client 已验证，**真实推理 0 条**（HF ZeroGPU 配额 120s/天 < 最小请求 278s；且 Space 上限 160 帧 ≈ 10s 会截断 18s `drift`）。
- 其余主流模型（Matrix-Game 2.0/3.0、HY-WorldPlay、LingBot-World、Oasis、CameraCtrl、Wan2.1-I2V 官方权重等）：仅在 `docs/LANDSCAPE.md` 记录，均未接入。

---

## 3. 2025–2026 外部竞争格局与准入标准结论

### 3.1 `world-model-benchmarks.github.io` 与直接竞品
- **综述背景**：`world-model-benchmarks.github.io` 是 2026.09 综述 *A Survey of World Model Benchmarks*（DOI: `10.20944/preprints202609.0665`，梳理 102 个基准）的伴生站。其核心论断是存在 **Evidence Gap**（评测目标转向闭环控制、反事实与长期记忆，但绝大多数基准仍是开环视频打分），与 WorldLoop 定位高度契合。收录前提为：**公开技术报告（arXiv/顶会）+ 可复现代码/数据链接 + 四维分类标注**。
- **2026 直接竞品密集出现（高危预警）**：
  - **MIND**（2026.02，UE5 250 条闭环记忆与动作控制）；
  - **R2M-Bench**（2026.08，300 条离开-返回轨迹 + `MemoryGain/NMR` 防慢动作刷分）；
  - **WorldMemBench**（2026.10，260 例/23 类，静态记忆 + 离屏动态状态持久性 + **方环平移/旋转回访** + RPE 相机精度）；
  - **World-in-World**（ICLR 2026 Oral，闭环下游任务成功率）。
- **结论**：2026 年底仅靠“360° 全景原地旋转”已无独家性，必须突出 **解析真值反事实动作分叉 + 6-DoF 平移/遮挡显露 + 评测诊断审计发现**。

### 3.2 主流标杆基准的硬性准入门槛
综合 WorldScore（19 模型/3,000 例）、WorldModelBench（14 模型/67k 人工标注）、WBench（289 多轮/人类对齐 Spearman ρ ≥ 0.94）、WorldMemBench（9 模型/260 例）、WorldArena（14 模型/独立 Human Track）、VBench-2.0 提炼出的门槛：
1. **规模**：闭环轨迹 ≥ 250–300 条，含难度分层与 Private Holdout；
2. **模型覆盖**：首发榜 ≥ 8–10 个代表性开源/闭源模型（≥ 3 seeds）；
3. **维度**：支持 6-DoF 视差/遮挡 + 防捷径校准 + 视觉画质解耦；
4. **人类对齐**：补齐 300–500+ 对 pairwise 人类评估（报告 Spearman ρ / Kendall τ，目标 ρ ≥ 0.85）；
5. **发布四件套**：arXiv 报告 + HF Dataset（Croissant 元数据）+ 一键评测包/Docker（标准化 Adapter）+ HF Space Leaderboard。

### 3.3 路径选择建议
- **主走路径 A（独立 Benchmark）**：发布四件套 → 收录进 `world-model-benchmarks.github.io` 与 `Awesome-World-Models` → 上线 HF Space Leaderboard → 冲刺 **NeurIPS E&D / ICLR / CVPR**。
- **轻量兼容路径 B（融入现有生态）**：
  - `lmms-eval` / `VLMEvalKit` 仅面向 VLM 理解问答，**不适合放闭环生成主赛道**（仅可选拆出一个“反事实/回访视频判别 VQA 子集”提 PR 引流）；
  - 针对 `WorldScore` / `VBench` / `WBench` 生态，应**对齐 Model Adapter 接口**降低模型作者接入成本，并**复用 VBench / Q-Align 子指标**补齐画质维度。

---

## 4. WorldLoop 核心壁垒与缺口清单（带文件定位）

### 已有亮点（论文与开源传播的王牌）
- **方法论自觉**：三明治标定（Oracle / Static / 无动作负对照）、负样本地板归一化揭穿 OOD 18 分虚高幻觉、`frame_integrity` 抓出导出器静默回放帧抬分 bug、`revisit_dino_est_pose` 证伪“只是增益偏了没忘”、静止狂漂 25 px/帧与增益超调 559° 的实证洞察。
- **零标注零付费裁判**：解析重投影提供闭式光流与精确回访位姿。

### P0 缺口（决定学术界与开源圈能否认可）
1. **3-DoF 纯旋转存在“2D 全景作弊”致命漏洞**（`worldloop/pano.py:35-42`, `worldloop/actions.py:23-30`）：单图补全静态 360° 全景 + 传统针孔投影即可拿 ~98 分。
   - **解法（Track-B 设计方案）**：将现有 3-DoF 定位为 **Track-A（Rotational Memory）**，新增 **Track-B（6-DoF Spatial Navigation）**——基于开源照片级 **3DGS 场景（DL3DV / ScanNet++ / Mip-NeRF 360 `.ply`）+ `gsplat`** 构建 `worldloop/gs_env.py`，渲染照片级 RGB + 精确深度图 → 闭式 3D 重投影光流与遮挡显露掩码，设计 `square_loop`、`peek_and_return`、`cf_move`、`long_walk` 四大镜像协议，最大化复用现有 `runner.py`、`ClosedLoopModel` 与评分框架。
2. **真实交互模型覆盖严重不足**（`docs/RESULTS_leaderboard.md`）：仅 Yume-5B 1 个模型且跑在 v0.2 旧集降配单 seed。需租云端卡跑齐 8–10 个主流模型（含键盘类、位姿类、官方 I2V 基线）在 v0.3/v1.0 全集 + ≥3 seeds。
3. **指标体系盲区与零人工对齐**：
   - `World Score = sqrt(Control × Memory)`（`worldloop/report.py:252`）完全未计入 `Stability` 与 `Causality`；
   - 缺画质/时序闪烁指标（VBench / MUSIQ / Q-Align）与实例级探针（当前 `cases.py:68-99` 为 Sobel 梯度块）；
   - 零人类偏好对齐实验（Spearman ρ / Kendall τ）。
4. **记忆地板过旋转污染**（`worldloop/metrics/protocol.py:702`）：按指令角 ≥120° 挑负样本，但增益超调模型（如 Yume 实转 499°–559°）在指令 240° 时已转回起点附近，会将真实回访帧错算进负样本拉高 floor。

### P1 缺口（现有 v0.3 代码与统计债，立即可修）
1. **已算未上榜**：`revisit_dino_est_pose`（`protocol.py:558-618`）、`rollout_dino_auc`、`drift_loop{1,2,3}_dino`、`recon_dino/ssim` 未接入 `report.py` 榜单输出。
2. **防作弊未闭环**：`frame_integrity` 仅在 `cli.py:255-272` 打终端 warning，未写入 `aggregate` 或在 `report.py` 标红/拒收。
3. **协议等权失真**：`report.py:155-180` 对 `CONTROL_PROTOS` 均值等权平均，导致小样本 `drift` 单条权重过高且 Core/OOD 不可横向直比。
4. **两处口径 bug + 校准缺失**：
   - `worldloop/adapters/wan_t2v.py` 未实现 `meta()`，致 18s `drift` chunk 边界错位，`chunk_jump` 被误报为 `0.000`；正式榜需替换官方 text encoder 权重；
   - `s/chunk`（`base.py:82`, `report.py:1056`）直接平均 2s/4s/18s 不同长度调用耗时，口径失真；
   - 已有 `scripts/calibrate_gain.py` 尚未作为标准前置校准协议纳入 `worldloop` CLI，导致键盘模型与显式位姿模型在 `flow_gain_score` 上难公平对照。
5. **文档与 Git 未同步**：同步更新 `README.md`、`docs/RESULTS.md`、`docs/PORTFOLIO_zh.md`，并收口提交 `v0.3.0`。

### P2 缺口（工程可复现与开源传播门槛）
1. **防污染与校验**：预留 Private Holdout 测试集；新增 `worldloop verify` 校验第三方提交包完整性。
2. **跨平台与打包**：清除旧 `cases.json` 中的 Windows 反斜杠路径；锁定 `Raft_Large_Weights` 具体版本（`worldloop/metrics/features.py:111` 避免 `DEFAULT`）；补 `Dockerfile`、GitHub Actions CI、PyPI 发布、HF Dataset（Croissant 元数据）。
3. **吞吐与易用性**：将 `features.py:123-142` 的 RAFT `batch=1` 改为批处理；增加多卡分片 `--shard k/N` 与 `WorldLoop-Mini`（~20 条快速体检档）；新增**单页 HTML 可视化体检报告 + 多模型同屏翻车对比 GIF 生成器**（冲 GitHub 1000 星的关键抓手）。

---

## 5. “一鱼两吃”分阶段执行路线图

### Phase 1：收口 v0.3 + 低成本市场试错（第 1–2 周）
- **目标**：先打第一波开源曝光（目标 200–500 星），验证社区反馈并抢占时间戳，再决定是否重投 2 个月冲顶会。
- **动作**：
  1. 清零全部 P1 代码/统计/文档债，加入 RAFT 批处理、`--shard`、`WorldLoop-Mini`、Dockerfile 与 CI，提交干净的 `v0.3.0`；
  2. 开发一键 **HTML 诊断体检报告** + **多模型同屏闭环对比 GIF/视频生成器**（产品化定位：“世界模型体检仪 / 宣传片打假仪”）；
  3. 租云端 A100/H100 集中跑通 **5–6 个当下最热门开源世界模型**（如 Yume、Matrix-Game、HY-WorldPlay、LingBot-World、CameraCtrl / Wan2.1-I2V 官方权重）；
  4. 同步发布 GitHub `v0.3.0` + HF Space Leaderboard + 同屏对比动图至 X / Reddit / Hacker News / 知乎，并提 PR 至 `Awesome-World-Models`。

### Phase 2：补齐顶会三大硬门票（第 3–6 周）
- **目标**：升级 `v1.0`，堵死全部审稿人一票否决点，借大版本发布与热点模型持续更新冲破 **1,000 Stars**。
- **动作**：
  1. 实现 **Track-B（`gs_env.py`：3DGS + `gsplat` 6-DoF 平移 + 遮挡显露 + 离屏持久）**，总用例扩至 250–300+ 条并预留 30–50 条 Private Holdout；
  2. 模型榜扩至 **10+ 个主流模型（≥3 seeds）**，补齐 VBench / Q-Align 画质维度；
  3. 搭简易 Gradio 双盲打分页完成 **300–500 对人类偏好对齐实验**（验证 Spearman ρ ≥ 0.85），沉淀世界模型失败模式图谱（Failure Taxonomy）。

### Phase 3：论文与权威生态收割（第 7–8 周）
- 发布 **arXiv 技术报告**（叙事定位：*闭环反事实诊断基准 + 现有世界模型评测的隐蔽捷径与失效审计*）+ **HF Dataset（Croissant 元数据）** + **HF Space Leaderboard**；
- 正式提交收录至 **`world-model-benchmarks.github.io`**；
- 投稿 **NeurIPS E&D Track / ICLR / CVPR**；视情况切出一个轻量反事实 VQA 子集提 PR 到 `lmms-eval` 做二次引流。

---

## 6. 下个 Session 接手指令建议

新开 Session 时，可直接让 Agent 读取本文档（`docs/HANDOFF.md`），并在确认用户的预算/时间约束后，按以下顺序择一启动：

- **选项 A（最快出活，推荐先做）**：立即动手修复 `§4` 中的全部 **P1 列表**（`report.py` 总分与新指标上榜、`frame_integrity` 闭环、`protocol.py:702` 过旋转 floor、`wan_t2v.py` `meta()`、`s/chunk` 口径、RAFT 批量化与 `--shard`），跑通全部 `pytest` 单测并同步文档，整理提交 `v0.3.0`。
- **选项 B（冲星核心武器）**：设计并实现 `worldloop viz` / HTML 单页体检报告与多模型同屏对比视频/GIF 生成管线。
- **选项 C（冲顶会核心壁垒）**：搭建 **Track-B（`worldloop/gs_env.py`）** 原型，跑通单个 3DGS `.ply` 场景的 `gsplat` 6-DoF 渲染 + 深度图 + 闭式 3D 重投影光流 + `oracle` 闭环验证。

---

## 7. 进度更新（2026-12-02：Phase 1 代码清理与可视化已收口）

`§4` 与 `§6` 中的 **选项 A（全部 P1/P2 代码、统计、工程与文档债 + P0 #4 过旋转 floor）** 和 **选项 B（`worldloop viz` 可视化诊断体检报告与多模型同屏对比 GIF/MP4 管线）** 均已完成、对齐并通过全量单测：

### 已完成交付项
1. **四支柱 `World Score` 与样本等权聚合**（`worldloop/report.py`）：
   - 升级为四支柱加权几何平均 `World Score = C^0.30 × M^0.30 × S^0.20 × Ca^0.20`（缺省辅助支柱时动态重归一化，并列保留 v0.2 `Ctrl×Mem`）；
   - `_extract()` 与 `stratified_bootstrap_ci()` 全面切换为**样本等权（case-weighted）**，消除单条 `drift` 权重畸高与 Core/OOD 横向口径失真；
   - 重生成 `docs/RESULTS_leaderboard.md` 与 `results/leaderboard_v03.json`（全 25/25 Core + 15/15 OOD：`oracle_sim 96.9 / 97.2`、`yume_5b 22.8 / 27.3`、`static 0.0 / 0.0`、`wan_t2v 0.0 / 0.0`）。
2. **过旋转负样本地板防污染（P0 #4）**（`worldloop/metrics/protocol.py`）：
   - 负样本选取叠加光流积分大圆角距过滤（yaw ≥90° / pitch ≥40°），并记录 `revisit_floor_source` 与 `revisit_floor_excluded_overrot`。
3. **v0.3 诊断指标全量上榜 & `frame_integrity` 硬门禁（P1 #1/#2）**：
   - `revisit_dino_est_pose`、`revisit_ssim_est_pose`、`rollout_dino_auc`、`drift_loop{1,2,3}_dino`、`recon_dino/ssim`、`flow_cos_decay_slope` 全部上榜；
   - `summarize_frame_integrity()` 写入 `aggregate.frame_integrity`（`PASS` / `FLAGGED` / `UNVERIFIED`，识别 `intentional_freeze`），`worldloop report` 增加 `Integrity` 列、告警横幅与 `--strict-integrity` 拒收模式。
4. **适配器、耗时口径与 CLI 工具链（P1 #4 + P2）**：
   - `worldloop/adapters/wan_t2v.py` 补齐 `meta()`，修复 `drift` chunk 边界错位；
   - 耗时统一增加时长加权归一化 `s/vid-s`（`total_latency_s / total_video_s`）；
   - `worldloop calibrate`（前置相机增益校准）、`worldloop verify`（第三方提交包 RFC 8259 / 覆盖率 / 完整性校验）、`--shard k/N`（多卡分片）、`--mini`（~20 条 `WorldLoop-Mini` 快检）；
   - 锁定 `Raft_Large_Weights.C_T_SKHT_V2` + RAFT 批处理（`batch_size=8`）；清除 `cases*/cases.json` Windows 反斜杠；剥离 `pyproject.toml` UTF-8 BOM；新增 `Dockerfile`、`.github/workflows/ci.yml` 与 `tests/test_cleanup.py`。
5. **`worldloop viz` 可视化体检套件（选项 B）**：
   - 新建 `worldloop/viz/`（`data.py`, `charts.py`, `html_report.py`, `video.py`, `cli.py`）并接入主命令 `worldloop viz {report,compare,showcase}`；
   - `worldloop/viz/data.py` 与 `worldloop/report.py` 严格对齐（四支柱 `World Score`、`Ctrl×Mem`、样本等权、`s/vid-s`、`frame_integrity` 状态精确到小数点后 1 位 / 机器精度）；
   - 已产出离线交互式体检报告（`results/viz/diagnostic_report_{core,ood,all}.html`）及 4 组多模型同屏对比 GIF/MP4（`results/viz/compare_*.{gif,mp4}`），配套 `tests/test_viz.py`。
6. **全仓文档同步（P1 #5）**：
   - 已同步 `README.md`、`docs/RESULTS.md`、`docs/PORTFOLIO_zh.md`、`docs/PROTOCOL.md` 与本文档，消除全部 v0.2 过期数字矛盾。

### 下一阶段待办（Phase 1.5 / Phase 2）
- **Phase 1.5（云端多模型跑批 + 开源发布）**：
  1. 整理提交 `v0.3.0` release 与上传 HF Dataset / HF Space Leaderboard；
  2. 租用云端 A100/H100 在 `cases_v03`（110 + 24 条，含 `pitch_ud`）跑通 5–8 个主流开源世界模型（≥3 seeds：Matrix-Game 3.0/3.5、HY-WorldPlay、LingBot-World、Yume 全配、官方 Wan2.1-I2V 等），替换 `wan_t2v` 非官方 text encoder。
- **Phase 2（冲顶会硬门票，即选项 C）**：
  1. 实现 **Track-B（`worldloop/gs_env.py`：3DGS `.ply` + `gsplat` 6-DoF 平移 + 深度图 + 遮挡显露 + 闭式 3D 重投影光流）**，扩至 250–300+ 条轨迹并预留 Private Holdout；
  2. 接入 VBench / Q-Align 画质与时序闪烁维度；
  3. 开展 300–500 对双盲人类偏好对齐实验（验证 Spearman ρ ≥ 0.85），撰写并发布 arXiv 技术报告，提交收录至 `world-model-benchmarks.github.io`。
