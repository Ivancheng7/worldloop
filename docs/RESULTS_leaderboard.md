# WorldLoop leaderboard

## Coverage

| model | cases | integrity | per protocol |
|---|---|---|---|
| `oracle_sim` | 25 | PASS | counterfactual 6, drift 1, loop360 6, null_action 6, occlusion 6 |
| `static` | 25 | PASS | counterfactual 6, drift 1, loop360 6, null_action 6, occlusion 6 |
| `wan_t2v` | 25 | PASS | counterfactual 6, drift 1, loop360 6, null_action 6, occlusion 6 |
| `yume_5b` | 25 | PASS | counterfactual 6, drift 1, loop360 6, null_action 6, occlusion 6 |
| `oracle_sim_ood` | 15 | PASS | counterfactual 3, loop360 4, null_action 4, occlusion 4 |
| `static_ood` | 15 | PASS | counterfactual 3, loop360 4, null_action 4, occlusion 4 |
| `yume_5b_ood` | 15 | PASS | counterfactual 3, loop360 4, null_action 4, occlusion 4 |
| `wan_t2v_ood` | 15 | PASS | counterfactual 3, loop360 4, null_action 4, occlusion 4 |

## Raw metrics

| model | Flow dir. cos | Flow mag. ratio | Axis purity | Switch latency (f) | Flow gain score | Revisit DINO | Revisit DINO floor | Revisit DINO (floor-rel.) | Revisit DINO (est. pose) | Revisit SSIM | Revisit SSIM floor | Revisit SSIM (floor-rel.) | Revisit LPIPS | Permanence DINO | Permanence floor | Permanence (floor-rel.) | Recon DINO | Recon SSIM | Rollout DINO AUC | Flow decay / s | Drift loop 1 | Drift loop 2 | Drift loop 3 | Drift / s | Null motion px | Chunk jump | CF action sep | CF L/R sep | CF dir score | CF null drift | ASR (legacy) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `oracle_sim` | 0.997 | 0.999 | 1.000 | 1.00 | 0.983 | 1.000 | 0.507 | 0.999 | 0.993 | 0.990 | 0.406 | 0.982 | 0.005 | 0.988 | 0.359 | 0.980 | 0.983 | 0.741 | 0.644 | -0.000 | 0.999 | 0.999 | 0.999 | -0.008 | 0.023 | 0.009 | 0.263 | 0.318 | 1.000 | 0.000 | 100 |
| `static` | 0.002 | 0.000 | - | - | 0.000 | 1.000 | 0.514 | 0.999 | 0.997 | 0.990 | 0.418 | 0.981 | 0.005 | 0.988 | 0.359 | 0.980 | 1.000 | 0.989 | 1.000 | 0.001 | 0.999 | 0.999 | 0.999 | -0.000 | 0.023 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `wan_t2v` | 0.168 | 0.023 | 0.551 | - | 0.006 | 0.087 | 0.223 | 0.024 | 0.091 | 0.536 | 0.483 | 0.109 | 0.752 | 0.183 | 0.192 | 0.016 | 1.000 | 0.989 | 0.140 | -0.002 | 0.083 | 0.268 | 0.080 | 0.031 | 1.09 | 0.236 | 0.000 | 0.000 | 0.000 | 0.810 | 0.000 |
| `yume_5b` | 0.959 | 1.07 | 0.996 | 5.00 | 0.692 | 0.331 | 0.374 | 0.049 | 0.324 | 0.547 | 0.488 | 0.129 | 0.752 | 0.214 | 0.214 | 0.014 | 0.970 | 0.689 | 0.437 | -0.009 | 0.366 | 0.269 | 0.227 | 0.095 | 42.13 | 0.033 | 0.212 | 0.256 | 0.764 | 0.540 | 99.81 |
| `oracle_sim_ood` | 1.000 | 0.999 | 1.000 | 1.00 | 0.986 | 0.999 | 0.432 | 0.999 | 0.992 | 0.989 | 0.532 | 0.974 | 0.005 | 0.981 | 0.364 | 0.967 | 0.979 | 0.780 | 0.540 | 0.000 | - | - | - | -0.008 | 0.026 | 0.003 | 0.483 | 0.613 | 1.000 | 0.000 | 100 |
| `static_ood` | 0.004 | 0.000 | - | - | 0.000 | 0.999 | 0.482 | 0.999 | 0.997 | 0.989 | 0.528 | 0.974 | 0.005 | 0.981 | 0.364 | 0.967 | 0.999 | 0.989 | 0.999 | 0.002 | - | - | - | -0.000 | 0.026 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `yume_5b_ood` | 0.856 | 0.789 | 0.997 | 4.50 | 0.591 | 0.317 | 0.374 | 0.093 | 0.261 | 0.622 | 0.572 | 0.103 | 0.684 | 0.223 | 0.232 | 0.003 | 0.978 | 0.796 | 0.447 | -0.049 | - | - | - | 0.120 | 15.94 | 0.015 | 0.322 | 0.384 | 0.879 | 0.207 | 100 |
| `wan_t2v_ood` | 0.114 | 0.060 | 0.434 | - | 0.011 | 0.215 | 0.296 | 0.071 | 0.236 | 0.575 | 0.583 | 0.048 | 0.726 | 0.198 | 0.183 | 0.021 | 0.999 | 0.989 | 0.211 | 0.000 | - | - | - | 0.025 | 12.07 | 0.299 | 0.000 | 0.000 | 0.000 | 0.702 | 0.000 |

## Group scores (0-100, higher is better)

| model | Integrity | Control | Memory | Stability | Causality | Ctrl×Mem (v0.2) | **World Score** |
|---|---|---|---|---|---|---|---|
| `oracle_sim` | PASS | 96.4 [96.0, 96.5] | 98.7 [98.5, 98.8] | 92.3 [87.5, 97.6] | 100.0 [82.1, 100.0] | 97.5 [97.3, 97.7] | 96.9 [92.6, 98.0] |
| `static` | PASS | 0.1 [0.1, 0.1] | 98.7 [98.5, 98.8] | 99.9 [99.9, 99.9] | 0.0 [0.0, 0.0] | 3.3 [2.6, 3.8] | 0.0 [0.0, 0.0] |
| `wan_t2v` | PASS | 24.2 [20.1, 27.9] | 5.0 [3.3, 6.5] | 41.3 [32.9, 51.6] | 0.0 [0.0, 0.0] | 11.0 [8.4, 13.0] | 0.0 [0.0, 0.0] |
| `yume_5b` | PASS | 75.5 [72.2, 78.6] | 6.4 [3.4, 9.4] | 26.0 [23.7, 28.1] | 22.3 [8.1, 24.9] | 22.0 [15.9, 26.7] | 22.8 [16.6, 25.7] |
| `oracle_sim_ood` | PASS | 96.5 [96.5, 96.6] | 98.0 [97.4, 98.5] | 94.1 [83.7, 98.9] | 100.0 | 97.3 [97.0, 97.5] | 97.2 [94.9, 98.1] |
| `static_ood` | PASS | 0.2 [0.1, 0.3] | 98.0 [97.4, 98.5] | 99.9 [99.9, 99.9] | 0.0 | 4.5 [3.8, 5.2] | 0.0 [0.0, 0.0] |
| `yume_5b_ood` | PASS | 72.1 [67.9, 76.8] | 6.6 [3.2, 10.3] | 30.0 [28.9, 31.1] | 48.1 | 21.8 [15.3, 27.1] | 27.3 [21.9, 31.2] |
| `wan_t2v_ood` | PASS | 18.7 [16.5, 20.6] | 4.6 [2.8, 6.3] | 16.7 [4.7, 51.4] | 0.0 | 9.3 [7.2, 11.0] | 0.0 [0.0, 0.0] |

## Diagnostics & Long-Horizon Decay (v0.3)

| model | Revisit DINO (est. pose) | Revisit SSIM (est. pose) | Recon DINO | Recon SSIM | Rollout DINO AUC | Flow decay / s | Drift loop 1 | Drift loop 2 | Drift loop 3 |
|---|---|---|---|---|---|---|---|---|---|
| `oracle_sim` | 0.993 | 0.657 | 0.983 | 0.741 | 0.644 | -0.000 | 0.999 | 0.999 | 0.999 |
| `static` | 0.997 | 0.914 | 1.000 | 0.989 | 1.000 | 0.001 | 0.999 | 0.999 | 0.999 |
| `wan_t2v` | 0.091 | 0.532 | 1.000 | 0.989 | 0.140 | -0.002 | 0.083 | 0.268 | 0.080 |
| `yume_5b` | 0.324 | 0.544 | 0.970 | 0.689 | 0.437 | -0.009 | 0.366 | 0.269 | 0.227 |
| `oracle_sim_ood` | 0.992 | 0.753 | 0.979 | 0.780 | 0.540 | 0.000 | - | - | - |
| `static_ood` | 0.997 | 0.910 | 0.999 | 0.989 | 0.999 | 0.002 | - | - | - |
| `yume_5b_ood` | 0.261 | 0.633 | 0.978 | 0.796 | 0.447 | -0.049 | - | - | - |
| `wan_t2v_ood` | 0.236 | 0.596 | 0.999 | 0.989 | 0.211 | 0.000 | - | - | - |

## 95% Stratified Bootstrap Confidence Intervals

| model | Control | Memory | Stability | Causality | World Score | Flow cos | Flow gain | Revisit DINO (norm) | Revisit DINO (est.) | Chunk jump | CF L/R sep | CF dir |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `oracle_sim` | 96.4 [96.0, 96.5] | 98.7 [98.5, 98.8] | 92.3 [87.5, 97.6] | 100.0 [82.1, 100.0] | 96.9 [92.6, 98.0] | 0.997 [0.991, 1.000] | 0.983 [0.977, 0.987] | 0.999 [0.998, 0.999] | 0.993 [0.990, 0.995] | 0.009 [0.005, 0.013] | 0.318 [0.313, 0.324] | 1.000 [1.000, 1.000] |
| `static` | 0.1 [0.1, 0.1] | 98.7 [98.5, 98.8] | 99.9 [99.9, 99.9] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.002 [0.001, 0.003] | 0.000 [0.000, 0.000] | 0.999 [0.998, 0.999] | 0.997 [0.996, 0.998] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| `wan_t2v` | 24.2 [20.1, 27.9] | 5.0 [3.3, 6.5] | 41.3 [32.9, 51.6] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.168 [0.124, 0.216] | 0.006 [0.005, 0.008] | 0.024 [0.010, 0.039] | 0.091 [0.020, 0.172] | 0.236 [0.196, 0.275] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| `yume_5b` | 75.5 [72.2, 78.6] | 6.4 [3.4, 9.4] | 26.0 [23.7, 28.1] | 22.3 [8.1, 24.9] | 22.8 [16.6, 25.7] | 0.959 [0.914, 0.991] | 0.692 [0.620, 0.766] | 0.049 [0.004, 0.111] | 0.324 [0.255, 0.392] | 0.033 [0.024, 0.043] | 0.256 [0.112, 0.401] | 0.764 [0.699, 0.829] |
| `oracle_sim_ood` | 96.5 [96.5, 96.6] | 98.0 [97.4, 98.5] | 94.1 [83.7, 98.9] | 100.0 | 97.2 [94.9, 98.1] | 1.000 [1.000, 1.000] | 0.986 [0.984, 0.987] | 0.999 [0.998, 0.999] | 0.992 [0.991, 0.994] | 0.003 [0.002, 0.005] | 0.613 | 1.000 |
| `static_ood` | 0.2 [0.1, 0.3] | 98.0 [97.4, 98.5] | 99.9 [99.9, 99.9] | 0.0 | 0.0 [0.0, 0.0] | 0.004 [0.003, 0.006] | 0.000 [0.000, 0.000] | 0.999 [0.998, 0.999] | 0.997 [0.997, 0.997] | 0.000 [0.000, 0.000] | 0.000 | 0.000 |
| `yume_5b_ood` | 72.1 [67.9, 76.8] | 6.6 [3.2, 10.3] | 30.0 [28.9, 31.1] | 48.1 | 27.3 [21.9, 31.2] | 0.856 [0.791, 0.921] | 0.591 [0.483, 0.719] | 0.093 [0.017, 0.180] | 0.261 [0.149, 0.345] | 0.015 [0.010, 0.020] | 0.384 | 0.879 |
| `wan_t2v_ood` | 18.7 [16.5, 20.6] | 4.6 [2.8, 6.3] | 16.7 [4.7, 51.4] | 0.0 | 0.0 [0.0, 0.0] | 0.114 [0.072, 0.146] | 0.011 [0.006, 0.017] | 0.071 [0.023, 0.122] | 0.236 [0.136, 0.312] | 0.299 [0.263, 0.337] | 0.000 | 0.000 |

## Cost (same GPU unless noted)

| model | s/vid-s | realtime factor | s/chunk (raw) | peak VRAM (GB) |
|---|---|---|---|---|
| `oracle_sim` | 0.730 | 1.37 | 2.28 | - |
| `static` | 0.002 | 455 | 0.007 | - |
| `wan_t2v` | 36.81 | 0.027 | 122 | 4.73 |
| `yume_5b` | 89.46 | 0.011 | 191 | 13.62 |
| `oracle_sim_ood` | 0.731 | 1.37 | 1.86 | - |
| `static_ood` | 0.002 | 459 | 0.006 | - |
| `yume_5b_ood` | 90.65 | 0.011 | 197 | 13.62 |
| `wan_t2v_ood` | 35.62 | 0.028 | 92.82 | 4.73 |

## Per-protocol detail

| model | protocol | flow_cos | flow_gain | flow_mag | int_yaw_deg | int_pitch_deg | revisit_ssim | revisit_ssim_norm | revisit_dino | revisit_dino_norm | est_pose_dino | permanence | permanence_norm | recon_dino | auc | chunk_jump | drift/s | null px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `oracle_sim` | counterfactual | 1.000 | 0.988 | 1.000 | -0.081 | 0.125 | 0.987 | 0.982 | 1.000 | 0.998 | 0.994 | 0.992 | 0.982 | 1.000 | 0.888 | 0.007 | 0.035 | - |
| `oracle_sim` | drift | 1.000 | 0.988 | 0.999 | 360 | 0.418 | 0.987 | 0.984 | 0.999 | 0.998 | 0.990 | 0.995 | 0.981 | 0.983 | 0.806 | 0.008 | 0.001 | - |
| `oracle_sim` | loop360 | 0.994 | 0.979 | 0.999 | 360 | 0.422 | 0.990 | 0.982 | 1.000 | 0.999 | 0.990 | 0.988 | 0.980 | 0.966 | 0.623 | 0.021 | -0.011 | - |
| `oracle_sim` | null_action | - | - | - | -0.034 | 0.064 | - | - | - | - | - | - | - | 1.000 | 1.000 | 0.000 | -0.000 | 0.023 |
| `oracle_sim` | occlusion | 1.000 | 0.987 | 1.000 | -0.103 | 0.140 | 0.990 | 0.981 | 1.000 | 0.999 | 0.996 | 0.989 | 0.980 | 0.966 | 0.637 | 0.009 | -0.008 | - |
| `static` | counterfactual | 0.004 | 0.000 | 0.000 | -0.033 | 0.026 | 0.987 | 0.982 | 1.000 | 0.998 | 0.998 | 0.992 | 0.982 | 1.000 | 1.000 | 0.000 | -0.000 | - |
| `static` | drift | 0.000 | 0.000 | 0.000 | -0.015 | -0.008 | 0.987 | 0.984 | 0.999 | 0.997 | 0.999 | 0.995 | 0.981 | 0.999 | 0.999 | 0.000 | 0.000 | - |
| `static` | loop360 | 0.000 | 0.000 | 0.000 | -0.051 | 0.096 | 0.990 | 0.981 | 1.000 | 0.999 | 0.997 | 0.988 | 0.980 | 1.000 | 1.000 | 0.000 | -0.000 | - |
| `static` | null_action | - | - | - | -0.034 | 0.064 | - | - | - | - | - | - | - | 1.000 | 1.000 | 0.000 | -0.000 | 0.023 |
| `static` | occlusion | 0.005 | 0.000 | 0.000 | -0.051 | 0.096 | 0.990 | 0.981 | 1.000 | 0.999 | 0.997 | 0.989 | 0.980 | 1.000 | 1.000 | 0.000 | -0.000 | - |
| `wan_t2v` | counterfactual | 0.096 | 0.004 | 0.018 | -1.56 | 2.19 | 0.386 | 0.071 | 0.213 | 0.032 | 0.235 | 0.250 | 0.026 | 1.000 | 0.199 | 0.236 | 0.006 | - |
| `wan_t2v` | drift | 0.000 | 0.000 | 0.006 | 0.060 | -0.049 | 0.271 | 0.005 | 0.083 | 0.000 | 0.077 | 0.330 | 0.000 | 0.999 | 0.224 | 0.000 | 0.016 | - |
| `wan_t2v` | loop360 | 0.113 | 0.003 | 0.027 | -1.53 | 4.36 | 0.558 | 0.013 | 0.087 | 0.045 | 0.092 | 0.183 | 0.016 | 1.000 | 0.133 | 0.372 | 0.032 | - |
| `wan_t2v` | null_action | - | - | - | 0.623 | 2.36 | - | - | - | - | - | - | - | 1.000 | 0.164 | 0.001 | 0.062 | 1.09 |
| `wan_t2v` | occlusion | 0.250 | 0.011 | 0.022 | -1.53 | 4.36 | 0.558 | 0.222 | 0.087 | 0.007 | 0.092 | 0.184 | 0.016 | 1.000 | 0.133 | 0.372 | 0.032 | - |
| `yume_5b` | counterfactual | 0.660 | 0.636 | 1.02 | 119 | 4.18 | 0.413 | 0.077 | 0.428 | 0.161 | 0.476 | 0.285 | 0.026 | 0.967 | 0.577 | 0.016 | 0.109 | - |
| `yume_5b` | drift | 0.998 | 0.772 | 0.895 | 301 | -2.26 | 0.254 | 0.000 | 0.366 | 0.050 | 0.239 | 0.263 | 0.000 | 0.958 | 0.365 | 0.026 | 0.028 | - |
| `yume_5b` | loop360 | 0.994 | 0.709 | 1.26 | 499 | -7.21 | 0.562 | 0.016 | 0.245 | 0.024 | 0.184 | 0.185 | 0.009 | 0.971 | 0.428 | 0.020 | 0.112 | - |
| `yume_5b` | null_action | - | - | - | 77.94 | 0.733 | - | - | - | - | - | - | - | 0.970 | 0.631 | 0.047 | 0.164 | 42.13 |
| `yume_5b` | occlusion | 0.918 | 0.662 | 0.914 | 89.18 | 7.33 | 0.580 | 0.262 | 0.411 | 0.075 | 0.478 | 0.243 | 0.019 | 0.971 | 0.457 | 0.051 | 0.090 | - |
| `oracle_sim_ood` | counterfactual | 1.000 | 0.985 | 0.999 | -0.100 | 0.258 | 0.990 | 0.978 | 1.000 | 0.999 | 0.995 | 0.980 | 0.971 | 1.000 | 0.794 | 0.004 | 0.064 | - |
| `oracle_sim_ood` | loop360 | 1.000 | 0.985 | 0.999 | 360 | 0.349 | 0.989 | 0.974 | 0.999 | 0.999 | 0.991 | 0.983 | 0.970 | 0.961 | 0.549 | 0.003 | -0.005 | - |
| `oracle_sim_ood` | null_action | - | - | - | -0.039 | 0.068 | - | - | - | - | - | - | - | 0.999 | 0.999 | 0.000 | 0.000 | 0.026 |
| `oracle_sim_ood` | occlusion | 1.000 | 0.987 | 0.999 | -0.143 | 0.167 | 0.989 | 0.974 | 0.999 | 0.999 | 0.994 | 0.980 | 0.964 | 0.961 | 0.532 | 0.007 | -0.010 | - |
| `static_ood` | counterfactual | 0.008 | 0.000 | 0.000 | -0.074 | 0.176 | 0.990 | 0.978 | 1.000 | 0.999 | 0.997 | 0.980 | 0.971 | 1.000 | 1.000 | 0.000 | -0.000 | - |
| `static_ood` | loop360 | 0.000 | 0.000 | 0.000 | -0.059 | 0.102 | 0.989 | 0.974 | 0.999 | 0.999 | 0.997 | 0.983 | 0.970 | 0.999 | 0.999 | 0.000 | -0.000 | - |
| `static_ood` | null_action | - | - | - | -0.039 | 0.068 | - | - | - | - | - | - | - | 0.999 | 0.999 | 0.000 | 0.000 | 0.026 |
| `static_ood` | occlusion | 0.008 | 0.000 | 0.000 | -0.059 | 0.102 | 0.989 | 0.974 | 0.999 | 0.999 | 0.997 | 0.980 | 0.964 | 0.999 | 0.999 | 0.000 | -0.000 | - |
| `yume_5b_ood` | counterfactual | 0.744 | 0.573 | 0.745 | 33.52 | -8.34 | 0.695 | 0.039 | 0.336 | 0.226 | 0.217 | 0.291 | 0.043 | 0.990 | 0.700 | 0.003 | 0.126 | - |
| `yume_5b_ood` | loop360 | 0.994 | 0.704 | 0.831 | 333 | -6.24 | 0.618 | 0.070 | 0.258 | 0.062 | 0.166 | 0.208 | 0.006 | 0.973 | 0.431 | 0.018 | 0.128 | - |
| `yume_5b_ood` | null_action | - | - | - | 13.50 | 2.01 | - | - | - | - | - | - | - | 0.979 | 0.884 | 0.025 | 0.041 | 15.94 |
| `yume_5b_ood` | occlusion | 0.718 | 0.478 | 0.747 | 79.92 | 2.25 | 0.625 | 0.136 | 0.376 | 0.124 | 0.355 | 0.238 | 0.000 | 0.973 | 0.463 | 0.011 | 0.112 | - |
| `wan_t2v_ood` | counterfactual | 0.040 | 0.003 | 0.042 | 5.88 | 4.23 | 0.686 | 0.000 | 0.356 | 0.181 | 0.335 | 0.238 | 0.036 | 1.000 | 0.319 | 0.535 | 0.002 | - |
| `wan_t2v_ood` | loop360 | 0.054 | 0.004 | 0.063 | -6.04 | -0.983 | 0.575 | 0.005 | 0.215 | 0.103 | 0.236 | 0.197 | 0.020 | 0.999 | 0.211 | 0.359 | 0.025 | - |
| `wan_t2v_ood` | null_action | - | - | - | 4.46 | -11.46 | - | - | - | - | - | - | - | 0.999 | 0.166 | 0.001 | 0.069 | 12.07 |
| `wan_t2v_ood` | occlusion | 0.175 | 0.019 | 0.056 | -6.04 | -0.983 | 0.575 | 0.090 | 0.215 | 0.039 | 0.236 | 0.200 | 0.021 | 0.999 | 0.211 | 0.359 | 0.025 | - |

## Counterfactual detail (per group)

| model | group | action sep | L/R sep | dir score | dir ok | null drift | return gap | legacy ASR |
|---|---|---|---|---|---|---|---|---|
| `oracle_sim` | abandoned_bakery__cf | 0.169 | 0.324 | 1.000 | 1.00 | 0.000 | 0.154 | 100 |
| `oracle_sim` | empty_warehouse_01__cf | 0.357 | 0.313 | 1.000 | 1.00 | 0.000 | 0.324 | 100 |
| `static` | abandoned_bakery__cf | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `static` | empty_warehouse_01__cf | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `wan_t2v` | abandoned_bakery__cf | 0.000 | 0.000 | 0.000 | 0.000 | 0.957 | 0.000 | 0.000 |
| `wan_t2v` | empty_warehouse_01__cf | 0.000 | 0.000 | 0.000 | 0.000 | 0.663 | 0.000 | 0.000 |
| `yume_5b` | abandoned_bakery__cf | 0.356 | 0.401 | 0.829 | 1.00 | 0.581 | 0.526 | 100 |
| `yume_5b` | empty_warehouse_01__cf | 0.068 | 0.112 | 0.699 | 1.00 | 0.500 | 0.190 | 99.63 |
| `oracle_sim_ood` | hotel_room__cf | 0.483 | 0.613 | 1.000 | 1.00 | 0.000 | 0.438 | 100 |
| `static_ood` | hotel_room__cf | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `yume_5b_ood` | hotel_room__cf | 0.322 | 0.384 | 0.879 | 1.00 | 0.207 | 0.645 | 100 |
| `wan_t2v_ood` | hotel_room__cf | 0.000 | 0.000 | 0.000 | 0.000 | 0.702 | 0.000 | 0.000 |

_Component definitions (WorldLoop v0.3, all mapped to 0-100, 100 = a perfect analytic renderer; summary metrics use case-weighted aggregation across active protocols so small-sample protocols like `drift` do not receive inflated per-case weight):_
_Control_ = mean(flow_cos, axis_purity, max(0, 1 − switch_latency/8), flow_gain_score). `flow_gain_score` = mean over moving segments of `min(ρ, 1/ρ)` for `ρ > 0` (else `0`), where `ρ = ⟨pred, gt⟩ / |gt|²` is the signed least-squares gain projection onto analytic GT flow (0.5× and 2.0× both score 0.50; reversed or frozen motion scores 0.0). `axis_purity` aligns to each segment's commanded axis (horizontal for yaw, vertical for pitch). 
_Memory_ = mean(revisit_dino_norm, revisit_ssim_norm, permanence_dino_norm), each a similarity scored *relative to a negative-pair floor* measured with the same instrument on non-revisit frames (≥120° commanded yaw or ≥50° pitch, filtered by flow-estimated pose ≥90°/≥40° to prevent over-rotation revisit contamination; cross-probe patches for permanence; analytic 180° panorama fallback for frozen-frame baselines). Raw values and flow-estimated-pose revisit (`revisit_dino_est_pose`) stay in the tables for audit. 
_Stability_ = mean(max(0, 1 − null_motion/8), max(0, 1 − |drift/s|/0.05), max(0, 1 − chunk_jump/0.15)). `chunk_jump` (`chunk_boundary_dino_jump`) measures the excess DINOv2 step discontinuity at chunk seams above the local interior median (max of left/right neighbours to avoid false alarms at legitimate action switches). 
_Causality_ = `sqrt(clip01(cf_action_sep / 0.25) × clip01(cf_lr_sep / 0.25)) × clip01(cf_dir_score) × 1 / (1 + cf_null_drift / 0.25)`: action branches must separate from the no-op branch *and* from each other (`cf_lr_sep`), turn in the commanded optical-flow direction (`cf_dir_score`, geometric mean across action branches so cheating or wrong-way turns score 0), *and* keep the no-op branch still (`cf_null_drift`). Legacy `ASR` is audit-only. `-` means counterfactual was not run. 
_Timing:_ `s/vid-s` reports wall-clock seconds per generated video second (`1 / realtime_factor`), eliminating distortion from averaging raw `s/chunk` across heterogeneous 2 s / 4 s / 18 s rollouts. 
_Uncertainty:_ brackets `[lo, hi]` report 95% stratified percentile bootstrap confidence intervals (resampled within each protocol stratum with case-weighted pooling and coupled counterfactual groups; omitted when fewer than 2 independent units contribute). When multiple seeds are aggregated, `± std` gives the cross-seed sample standard deviation (`ddof=1`). 
_**World Score = Control^0.30 × Memory^0.30 × Stability^0.20 × Causality^0.20** (4-pillar weighted geometric mean, renormalized over active pillars when counterfactual/stability is absent; v0.2 `Ctrl×Mem = sqrt(Control × Memory)` is shown alongside for comparison). Raw metrics remain the primary record._
