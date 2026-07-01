# new_hw_jaw_lower_upper_20260627_04 采后分析

## 1. Delta Baseline 选择
推荐 baseline：使用本 campaign 全部 `54` 条 hardware_neutral anchor 的 **median blendshape / median landmark**。
代表样本：`eyelids_600` sample_index `304`，anchor_group `middle`，repeat `1`。
保存文件：
- `delta_baseline_new_hw_jaw_lower_upper_20260627_04.npz`
- `post_capture_analysis.json`

baseline 下偏置最高的 blendshape：
- `mouthPucker`: 0.3216
- `browOuterUpLeft`: 0.2827
- `eyeLookOutLeft`: 0.1887
- `eyeLookInRight`: 0.1800
- `eyeSquintLeft`: 0.1401
- `browInnerUp`: 0.1308
- `eyeSquintRight`: 0.1105
- `browOuterUpRight`: 0.1073
- `eyeLookDownLeft`: 0.1027
- `eyeLookDownRight`: 0.0910
- `eyeLookUpRight`: 0.0804
- `mouthShrugLower`: 0.0687

## 2. Blendshape 偏置与区域响应
结论：绝对 BS 有明显偏置，训练建议使用 `bs_delta = bs - baseline`；嘴部/眉毛都不要直接使用绝对值。

### Jaw / S19
- S19 open_amount vs `jawOpen`: corr=0.649 delta_range=[0.0135, 0.0896] std=0.0118
- S19 open_amount vs `mouthPucker`: corr=0.438 delta_range=[0.3656, 0.6022] std=0.0220
- S19 open_amount vs `mouthFunnel`: corr=0.570 delta_range=[0.0071, 0.0455] std=0.0057
- S19 open_amount vs `mouthRollUpper`: corr=0.586 delta_range=[0.0312, 0.1686] std=0.0219
- S19 open_amount vs `mouthLowerDownLeft`: corr=0.625 delta_range=[0.0002, 0.0007] std=0.0001
- S19 open_amount vs `mouthLowerDownRight`: corr=0.639 delta_range=[0.0002, 0.0009] std=0.0001
- S19 open_amount vs `mouthClose`: corr=0.657 delta_range=[0.0015, 0.0084] std=0.0011
判断：S19 对嘴部有响应，但 MediaPipe 不只把它解释成 `jawOpen`，还明显混入 `mouthPucker/mouthRoll` 等项；后续嘴部训练应优先用 landmark/几何嘴高 + BS delta。

### Brows / S1-S4
total_brow_up_like_corr:
- `browOuterUpLeft`: corr=-0.283 std=0.0498
- `browOuterUpRight`: corr=0.018 std=0.0068
- `browInnerUp`: corr=-0.593 std=0.0143
- `browDownLeft`: corr=0.288 std=0.0057
- `browDownRight`: corr=0.147 std=0.0038
left_brow_up_like_corr:
- `browOuterUpLeft`: corr=-0.423 std=0.0498
- `browOuterUpRight`: corr=0.352 std=0.0068
- `browInnerUp`: corr=-0.374 std=0.0143
- `browDownLeft`: corr=0.380 std=0.0057
- `browDownRight`: corr=-0.034 std=0.0038
right_brow_up_like_corr:
- `browOuterUpLeft`: corr=0.339 std=0.0498
- `browOuterUpRight`: corr=-0.508 std=0.0068
- `browInnerUp`: corr=-0.057 std=0.0143
- `browDownLeft`: corr=-0.270 std=0.0057
- `browDownRight`: corr=0.203 std=0.0038
判断：眉毛区域的主要动态集中在 `browOuterUpLeft`，`browInnerUp` 有变化但较弱；左右眉在 MediaPipe 命名上可能存在相机镜像/模型偏置，训练阶段建议用局部 eyebrow landmark 几何量校准。

### eyelids_600 top dynamic BS
- `eyeBlinkLeft`: std=0.1495
- `eyeSquintRight`: std=0.1237
- `eyeBlinkRight`: std=0.1122
- `eyeSquintLeft`: std=0.1055
- `mouthPucker`: std=0.0819
- `browInnerUp`: std=0.0743
- `browOuterUpLeft`: std=0.0715
- `eyeLookDownLeft`: std=0.0640

### eyeballs_600 top dynamic BS
- `eyeLookOutRight`: std=0.1366
- `eyeLookInLeft`: std=0.0977
- `eyeLookOutLeft`: std=0.0813
- `eyeSquintLeft`: std=0.0778
- `eyeSquintRight`: std=0.0643
- `mouthPucker`: std=0.0619
- `browOuterUpLeft`: std=0.0514
- `eyeLookInRight`: std=0.0490

### lower_1000 top dynamic BS
- `mouthPucker`: std=0.2137
- `jawOpen`: std=0.0984
- `mouthDimpleLeft`: std=0.0844
- `mouthRollUpper`: std=0.0534
- `browOuterUpLeft`: std=0.0352
- `browInnerUp`: std=0.0279
- `mouthPressLeft`: std=0.0226
- `mouthFunnel`: std=0.0191

### upper_600 top dynamic BS
- `eyeBlinkLeft`: std=0.1503
- `eyeSquintRight`: std=0.1119
- `eyeLookOutRight`: std=0.1081
- `eyeBlinkRight`: std=0.1050
- `eyeLookOutLeft`: std=0.0974
- `eyeSquintLeft`: std=0.0897
- `browOuterUpLeft`: std=0.0894
- `mouthPucker`: std=0.0890

## 3. 电机上下限覆盖
- `S1` full: soft=[90,150], neutral=90, active_body=[90,150], hit_min=True, hit_max=True, coverage=1.00, runs=brows_600,upper_600
- `S2` full: soft=[50,90], neutral=90, active_body=[50,90], hit_min=True, hit_max=True, coverage=1.00, runs=brows_600,upper_600
- `S3` full: soft=[90,135], neutral=90, active_body=[90,135], hit_min=True, hit_max=True, coverage=1.00, runs=brows_600,upper_600
- `S4` full: soft=[60,90], neutral=90, active_body=[60,90], hit_min=True, hit_max=True, coverage=1.00, runs=brows_600,upper_600
- `S5` full: soft=[90,116], neutral=105, active_body=[90,116], hit_min=True, hit_max=True, coverage=1.00, runs=eyeballs_600,upper_600
- `S6` full: soft=[70,108], neutral=80, active_body=[70,108], hit_min=True, hit_max=True, coverage=1.00, runs=eyeballs_600,upper_600
- `S7` full: soft=[69,102], neutral=85, active_body=[69,102], hit_min=True, hit_max=True, coverage=1.00, runs=eyeballs_600,upper_600
- `S8` full: soft=[85,105], neutral=85, active_body=[85,105], hit_min=True, hit_max=True, coverage=1.00, runs=eyeballs_600,upper_600
- `S9` partial_one_side: soft=[25,74], neutral=65, active_body=[25,71], hit_min=True, hit_max=False, coverage=0.94, runs=eyelids_600,upper_600
- `S10` full: soft=[85,145], neutral=102, active_body=[85,145], hit_min=True, hit_max=True, coverage=1.00, runs=eyelids_600,upper_600
- `S11` full: soft=[65,92], neutral=92, active_body=[65,92], hit_min=True, hit_max=True, coverage=1.00, runs=lower_1000
- `S12` full: soft=[83,115], neutral=83, active_body=[83,115], hit_min=True, hit_max=True, coverage=1.00, runs=lower_1000
- `S13` full: soft=[65,113], neutral=90, active_body=[65,113], hit_min=True, hit_max=True, coverage=1.00, runs=lower_1000
- `S14` full: soft=[86,106], neutral=94, active_body=[86,106], hit_min=True, hit_max=True, coverage=1.00, runs=lower_1000
- `S15` full: soft=[75,111], neutral=97, active_body=[75,111], hit_min=True, hit_max=True, coverage=1.00, runs=lower_1000
- `S16` full: soft=[87,110], neutral=110, active_body=[87,110], hit_min=True, hit_max=True, coverage=1.00, runs=lower_1000
- `S17` full: soft=[70,108], neutral=70, active_body=[70,108], hit_min=True, hit_max=True, coverage=1.00, runs=lower_1000
- `S18` full: soft=[62,95], neutral=62, active_body=[62,95], hit_min=True, hit_max=True, coverage=1.00, runs=lower_1000
- `S19` full: soft=[170,205], neutral=205, active_body=[170,205], hit_min=True, hit_max=True, coverage=1.00, runs=jaw_300,lower_1000
- `S20` not_sampled: soft=[122,147], neutral=137, active_body=[None,None], hit_min=False, hit_max=False, coverage=NA, runs=无
- `S21` not_sampled: soft=[178,178], neutral=178, active_body=[None,None], hit_min=False, hit_max=False, coverage=NA, runs=无

说明：`active_body` 只统计该通道实际参与采样的 run；S20/S21 没参与采样，因此不判定为采集失败。