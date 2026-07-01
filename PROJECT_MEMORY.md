# Mapping 项目记忆文件

更新时间：2026-07-01

这个文件用于新对话快速恢复项目状态。旧硬件采集数据和旧采集诊断不再作为当前依据。

## 新对话约束

你正在协作推进 `/Users/ray/Developer/mapping` 项目。开始任务前先读本文件，再读自己模块相关文档。

项目拆成三个长期模块：

- 数据采集 agent：维护 `dataset_capture/`、采集配置、Windows 实机采集、`dataset/` 数据整理和诊断。
- 模型 agent：维护 `mapping_model/`、特征提取、数据审计、训练、评估和预测脚本。
- 链路整合 agent：维护 Morpheus/audio2blendshape 到模型、再到实机串口命令的播放链路。

通用规则：

- 每次完成关键任务后，只更新自己模块进度和共享事实，不覆盖其他模块结论。
- 说明文档和备注优先使用中文。
- 没有用户明确要求时，不主动 SSH/SCP Windows，不主动做真实串口发送，不主动同步数据。
- 长时间采集/训练不需要频繁刷进度；只在阶段完成、异常、阻塞或有实质结果时汇报。
- 真实硬件、删除数据、长时间采集、模型输出实机执行前，要先确认当前硬件/数据状态并保留日志。

## 当前项目目标

项目聚焦机器人人头表情 mapping。近期目标是基于新硬件重新采集数据，优先解决 lower/audio-mouth，使机器人能较好跟随音频做嘴部和下半脸表情。

## 2026-06-30 Demo 最终结构

当前 demo 已整理为只跑第三版 lower-mouth 逆向模型：

- 正式入口：`demo/demo.py`。
- 兼容入口：`demo/demo_v2.py`，实现仍在这里；`demo/demo.py` 是薄包装。
- 当前逆向模型：`demo/models/lower_inverse_v3/checkpoint.pt`。
- 当前 adapter：`demo/models/lower_inverse_v3/adapter_config.json`。
- Morpheus 权重：`demo/models/morpheus/model.pth`。
- 旧 demo 第一版模型、strong 模型和中间 mouth-repair 模型已移出 demo：
  `model_archive/lower_inverse_legacy_20260630/`。
- 历史调试输出已移出 demo：
  `run_archive/demo_outputs_20260630/`。
- 旧 `demo.py` 入口备份：
  `run_archive/legacy_demo_entrypoints_20260630/demo_v1_original.py`。

当前第三版默认 runtime 参数：

```text
mouth_open_floor       = 0.40
mouth_open_gamma       = 0.85
mouth_open_knee        = 0.78
mouth_open_high_ratio  = 0.82
mouth_open_cap         = 0.92
lower_lip_sync         = 0.88

mouth_corner_shaping       = enabled
mouth_corner_threshold     = 0.12
mouth_corner_stretch_gain  = 0.72
mouth_corner_gamma         = 0.58
```

验证记录：

```text
/opt/miniconda3/envs/mediapipe/bin/python demo/demo.py \
  --audio-wav demo/sample_audio/news2.wav \
  --blendshape-npy run_archive/demo_outputs_20260630/verify_lower_v2_news2_skip_morpheus/morpheus_bs_raw.npy \
  --name verify_clean_final_demo_20260630 \
  --generate-only --device cpu

result: rows=451 clipped=0 frozen={}
```

## 2026-07-01 目录整理

详见：`project_memory/CODEBASE_CLEANUP_20260701.md`。

本次固定了两个目录职责：

- `dataset_capture/`：只保留采集源码、配置、限位和空输出占位；历史诊断输出移到 `dataset/robot_real_capture_quality_reports_new_hw_20260627/`。
- `mapping_model/`：只保留 lower mapping 开发代码；历史伪数据生成/训练报告移到 `dataset/pseudo_motor_sequence_trainsets/`，历史 runtime 诊断 JSON 移到 `model_archive/lower_mapping_runtime_diagnostics_20260701/`。

新增根目录 `.gitignore`，忽略 Python 缓存、demo 输出、采集输出和本地历史归档输出。数据集、模型权重和 Morpheus 依赖是否进入协作仓库，后续封 git 前单独决定。

## 2026-06-29 Lower-Mouth V2 状态

详见：`project_memory/LOWER_MOUTH_V2_20260629.md`。

当前 lower/audio-mouth 可用最新版本是 `mouth_primitives_v2 + physical output`：

- 伪数据在 4090 生成，不在 Mac 训练/生成。
- 使用 forward label version：`bs_all_geo_aux_lower_base`。
- 生成数据：`651 clips / 69959 frames`。
- 训练模型：`wide physical MLP`，输入 `32D lower adapter BS`，输出 `9D S11-S19 motor_delta`。
- 输出层物理约束：S11/S16/S19 只能非正，S12/S17/S18 只能非负，S13/S14/S15 双向。
- v2 伪标签加入 jaw/lip/corner mouth priors；S19 张嘴方向为负 delta。
- 训练结果：best epoch `151`，test loss `0.01760`，test MAE `0.02909`，S17/S18/S19 test MAE 约 `0.0140/0.0200/0.0232`，pred invalid ratio `0`。
- 本地 demo 入口现在统一为：`demo/demo.py`。
- v2/第三版实现入口仍保留：`demo/demo_v2.py`。
- 当前权重目录：`demo/models/lower_inverse_v3/`。
- 旧入口和旧权重已归档，不再作为 demo 默认链路。
- v2 默认关闭旧 runtime 的 `jaw_s19` 与 `lower_lip` 手写补偿；当前额外启用张嘴/嘴角 runtime shaping。

当前建议技术路线，不是强制唯一方案：

```text
Morpheus/A2F 52D blendshape
-> 标准脸或等价标准几何目标
-> 低维可解释 landmark geometry 目标
-> Forward model: motor_delta -> robot_low_dim_geometry_delta
-> inverse optimization 搜索 motor
-> 后续蒸馏实时逆模型
```

原则：

- 不把 Morpheus 52D blendshape 直接当机器人 MediaPipe blendshape 真值。
- 不直接用 478 个 landmark 点一一对应训练；如果使用 landmark，建议先压成低维、可解释的局部几何量。
- 训练输入/目标要尽量使用相对变化：`当前观测 - baseline/neutral 观测`。
- 新硬件必须重新采集、重新审计、重新生成 baseline、sample weight 和 feature weight。

## Blendshape 通用注意

- MediaPipe 输出的是 ARKit 风格 52 维 blendshape，但它和 Morpheus/A2F 的 52 维名字、尺度、语义不保证完全一致，不能默认一一等价。
- 机器人静态脸会让 MediaPipe blendshape 出现明显偏置；因此训练时更建议使用 delta：`当前观测 - baseline 观测`，而不是直接使用 raw blendshape 绝对值。
- raw MediaPipe blendshape 仍然可以作为一个候选输入/目标做基线实验，但要先做偏置、动态范围、通道相关性审计。
- landmark geometry 是当前建议路线之一：把 MediaPipe landmarks 转成少量可解释几何量，例如嘴巴开合、嘴角左右/上下、唇宽、眉毛高度、眼皮开合等，再做 motor 到几何变化的建模。
- 不强制模型任务必须使用 landmark geometry。模型任务可以并行比较三种方案：raw/delta blendshape、低维 landmark geometry、二者混合特征。
- 如果使用 landmark geometry，不要直接拿标准人脸 478 点和机器人 478 点逐点对应；应使用低维几何量，降低脸型差异和检测噪声的影响。

## 按采集部位的 Blendshape 响应分析

来源：`dataset_capture/diagnostics/new_hw_jaw_lower_upper_20260627_04/post_capture_analysis.md` 和同目录 `post_capture_analysis.json`。这是采集后诊断结论，主要用于模型任务理解数据质量和选择特征，不是强制训练方案。

注意：这份分析来自 S15 neutral 改为 `109` 之前的 campaign，其中部分 run 仍记录 S15 neutral=`97`。用于理解各区域响应可以参考；若训练严格依赖 S15 neutral，应重新审计当前整理包。

Baseline 结论：

- 推荐诊断 baseline 是该 campaign 全部 `54` 条 `hardware_neutral` anchor 的 median blendshape / median landmark。
- 代表样本：`eyelids_600` sample_index `304`，anchor_group=`middle`，repeat=`1`。
- baseline 下偏置最高的 BS：`mouthPucker=0.3216`、`browOuterUpLeft=0.2827`、`eyeLookOutLeft=0.1887`、`eyeLookInRight=0.1800`、`eyeSquintLeft=0.1401`、`browInnerUp=0.1308`。
- 结论：raw BS 绝对值偏置明显，模型应优先看 delta 和动态范围，不要直接把静态 raw BS 当目标真值。

Jaw / S19 结论：

- S19 open_amount 与 `jawOpen` 有中等相关：corr≈`0.649`，delta_range≈`0.0135-0.0896`。
- S19 同时会被 MediaPipe 解释成其他嘴部项：`mouthFunnel` corr≈`0.570`，`mouthRollUpper` corr≈`0.586`，`mouthPucker` corr≈`0.438`，`mouthClose` corr≈`0.657`。
- 判断：S19 确实驱动嘴部/下巴响应，但 MediaPipe 不只表现为 `jawOpen`；训练时不要只盯一个 `jawOpen`，建议同时审计嘴高、嘴唇卷动、pucker/funnel 等相关特征。

Lower / S11-S19 结论：

- `lower_1000` 动态最大的 BS：`mouthPucker std=0.2137`、`jawOpen std=0.0984`、`mouthDimpleLeft std=0.0844`、`mouthRollUpper std=0.0534`。
- 在 lower 组合采样里，S19 与 `jawOpen` corr≈`0.475`，与 `mouthFunnel` corr≈`0.490`，与 `mouthRollUpper` corr≈`0.303`，与 `mouthPucker` corr≈`0.192`。
- 判断：lower 对嘴部整体有明显响应，是音频嘴部 mapping 的重点数据；但 `mouthPucker` 偏置和动态都很大，需要重点审计其是否真实反映机器人嘴形。

Brows / S1-S4 结论：

- `brows_600` 主要动态集中在 `browOuterUpLeft std=0.0498`，`browInnerUp std=0.0143` 较弱。
- 眉毛相关 corr 存在方向和左右不直观的问题，例如 total_brow_up_like 与 `browInnerUp` corr≈`-0.593`，与 `browOuterUpLeft` corr≈`-0.283`。
- 判断：眉毛区域在 MediaPipe 命名上可能有相机镜像/模型偏置；若训练眉毛，建议单独做左右和方向校准，或用眉毛局部几何量辅助审计。

Eyelids / S9-S10 结论：

- `eyelids_600` 动态最大的 BS：`eyeBlinkLeft std=0.1495`、`eyeSquintRight std=0.1237`、`eyeBlinkRight std=0.1122`、`eyeSquintLeft std=0.1055`。
- 同时存在非眼皮项泄漏：`mouthPucker std=0.0819`、`browInnerUp std=0.0743`、`browOuterUpLeft std=0.0715`。
- 判断：眼皮通道的 BS 响应明显，但 MediaPipe 会混入嘴/眉偏置；训练眼皮前要做区域过滤或特征权重审计。

Eyeballs / S5-S8 结论：

- `eyeballs_600` 动态最大的 BS：`eyeLookOutRight std=0.1366`、`eyeLookInLeft std=0.0977`、`eyeLookOutLeft std=0.0813`。
- 同时有 `eyeSquintLeft/Right` 和 `mouthPucker` 动态，说明眼球数据也带一定眼皮/嘴部检测耦合。
- 判断：眼球相关 BS 有响应，但这不是当前 audio-mouth 优先训练重点，可作为后续上半脸任务再审计。

Upper / S1-S10 结论：

- `upper_600` 动态最大项包括 `eyeBlinkLeft std=0.1503`、`eyeSquintRight std=0.1119`、`eyeLookOutRight std=0.1081`、`eyeBlinkRight std=0.1050`、`eyeLookOutLeft std=0.0974`、`browOuterUpLeft std=0.0894`。
- `mouthPucker std=0.0890` 也出现在 upper 动态前列，说明上半脸采样里仍有嘴部 BS 偏置/检测泄漏。
- 判断：upper 可用于后续上半脸 mapping，但当前音频嘴部训练不应优先依赖它。

电机覆盖结论：

- 该分析中参与采样的 S1-S8、S10-S19 基本跑满软限位；S9 是 partial_one_side，coverage≈`0.94`，未打到 soft_max。
- S20/S21 没参与采样，不算采集失败。

## 当前硬件事实

- 协议保留 S1-S21 共 21 个通道。
- 当前串口帧仍按 `AA + mode + 21 servo bytes + 55`。
- 2026-06-26 用户已更换新硬件。
- 当前软限位以 `dataset_capture/limits_manual.json` 为准。
- S15 是右嘴角控制1。2026-06-27 已把当前新硬件 `neutral` 确认为 `109`，并写入 `limits_manual.json`；旧 run 如记录 S15 neutral 为 `97`，要标记为 S15 neutral 更新前数据。
- S20 是脖子通道，当前采集固定在 `neutral=137`。
- S21 当前无功能，固定在 `neutral=178`。
- S19 是下巴/嘴巴开合通道，已加入 `lower` 和 `jaw`；嘴巴不含下巴的区域叫 `mouth_no_jaw`。
- S7/S8 不沿用旧硬件损坏结论；新硬件是否采眼球，要通过 eye/eyeball 小样本 scan 重新判断。
- 本轮重点采集 lower/audio-mouth：S11-S19。
- `neutral` 在代码里表示硬件安全默认/未采样通道保持位，不等同于最终语义上的中性表情。

## 当前实机环境

- Mac 项目目录：`/Users/ray/Developer/mapping`
- Windows SSH 别名：`slai_lab_workcomputer`
- Windows 项目目录：`C:\Users\sshuser\mapping`
- Windows Python：`C:\Users\57862\.conda\envs\mapping_capture\python.exe`
- 串口：当前实测 USB 控制板为 `COM5`；`COM4` 在 Windows 端显示 Unknown，不作为采集端口。
- 相机：Logi，OpenCV 参数 `--camera-id 0 --camera-backend dshow`
- 相机请求规格：`1920x1080@30fps`
- MediaPipe 置信度：`0.85`

远程命令只在用户明确要求时使用：

```bash
ssh slai_lab_workcomputer "cd /d C:\Users\sshuser\mapping && C:\Users\57862\.conda\envs\mapping_capture\python.exe dataset_capture\collect.py --dry-run --region mouth_no_jaw --samples 5"
```

## 当前代码结构

采集工具位于 `dataset_capture/`：

- `collect.py`：主采集脚本。
- `campaign_collect.py`：批量采集编排。
- `config.py`：通道、分区、默认参数、冻结通道。
- `limits_manual.json`：手动软限位权威来源。
- `hardware.py`：串口协议和 clamp。
- `camera.py`、`extractor.py`、`storage.py`：相机、MediaPipe、落盘。
- `camera_probe.py`、`camera_mediapipe_check.py`、`mediapipe_stream.py`：相机/MediaPipe 预检。
- `alignment_check.py`：重发样本指令检查图像/命令对齐。
- `analyze_anchor_drift.py`：anchor 漂移分析，生成 `sample_quality.csv/npz`。
- `prepare_dataset_export.py`：把 Windows raw run 过滤、合并、按任务整理成 `dataset/` 下的训练数据包。
- `send_pose.py`：发送命名姿态。
- `blendshape_render_probe.py`、`blender_render_arkit.py`：可选 blendshape 可视化诊断工具，非主采集链路。

建模数据目录：

- `dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/`：当前可用的新硬件整理数据包，模型任务优先从这里读取。
- `dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/<region>_<N>/dataset.npz`：每个任务的训练数据。
- `dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/<region>_<N>/manifest.json`：每个任务的来源 run 和过滤规则。
- `dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/<region>_<N>/diagnostics/`：该任务对应的精简对齐抽检和 anchor 诊断。
- `dataset/README.md`：当前数据入口说明。

## 当前采集配置

默认参数：

- `DEFAULT_CAMERA_ID = 0`
- `DEFAULT_CAMERA_BACKEND = "dshow"`
- `DEFAULT_MEDIAPIPE_CONFIDENCE = 0.85`
- `DEFAULT_STABILIZE_WAIT = 1.2`
- `DEFAULT_CAMERA_FLUSH_FRAMES = 12`
- `DEFAULT_REST_EVERY_SAMPLES = 300`
- `DEFAULT_REST_SECONDS = 180`
- `DEFAULT_COMMAND_ORDER_STRATEGY = "nearest"`
- `DEFAULT_MAX_STEP_DELTA = 10`
- `DEFAULT_STEP_WAIT_SECONDS = 0.04`
- `DEFAULT_EXTREME_SAMPLE_PROBABILITY = 0.08`
- `DEFAULT_LOCAL_SCAN_SPAN = 0`，表示 baseline_scan 按通道默认局部窗口
- baseline_scan 局部窗口：S1-S4 眉毛 `24`；S5-S10 眼球/眼皮 `16`；S11-S18 脸颊/嘴巴 `24`；S19 下巴 `16`。如果 neutral 靠近软限位，窗口整体推到可走方向，尽量扫满 16/24 区间。
- `DEFAULT_ANCHOR_REPEATS = 3`
- 2026-06-28 新增 `edge_scan` 采样模式：软限位两端附近专项扫描；实际执行仍通过路径展开并受 `max_step_delta` 限制，不做 max 直接跳 min。

当前区域：

- `upper`: S1-S10
- `lower`: S11-S19
- `all`: S1-S19
- `baseline_scan`: S1-S19，baseline 附近局部扫动区域；campaign 中按 `local_scan`
- `mouth_no_jaw`: S13-S18，嘴角和嘴唇，不含下巴
- `jaw`: S19
- `brows`: S1-S4
- `eyeballs`: S5-S8
- `eyelids`: S9/S10

## 当前数据状态

- 旧硬件数据已删除。
- 旧硬件诊断结果、baseline、manifest 不再使用。
- 新硬件已有若干诊断/采集 run，但 S15 neutral 已在 2026-06-27 更新为 `109`；更新前 run 不应直接混入最终训练，除非 manifest 明确标注并在训练中按旧 neutral 差异处理。
- `baseline_scan_800` 的低 blendshape 候选结果：`sample_index=377`，`body_sample_index=374`，`sampling_mode=local_scan`，`moving_channels=S9|S15`，主要电机值含 `S9=73`、`S15=109`，blendshape 51D RMS 约 `0.05634`。本次只采纳 S15=109；S9 不因此改 neutral。
- `dataset_capture/diagnostics/new_hw_jaw_lower_upper_20260627_04/` 是 S15 更新前的诊断/采集结果，可用于排查，但不建议作为 S15=109 配置下的最终训练基准。
- 2026-06-27 已从 Windows 拉回整理数据包：`dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/`。该包不包含 raw `samples/preview/fresh/original/pairs` 图片目录，只保留处理后的 `dataset.npz`、`dataset.csv`、`manifest.json` 和精简诊断文件。
- 整理规则：所有任务只保留主体采样模式，排除 `anchor` 和 `anchor_transition`；使用 `sample_quality.train_mask`；第一次 lower run `new_hw_full_20260627_01_04_lower_1000` 整体丢弃；第一次 jaw run `new_hw_full_20260627_01_03_jaw_600` 只保留 `quality_weight >= 0.9` 的样本。
- 当前整理后样本数：`baseline_scan_800`、`mouth_no_jaw_600`、`jaw_634`、`lower_1000`、`brows_600`、`eyelids_600`、`eyeballs_600`、`upper_600`。
- `jaw_634` 来源：第一次 jaw 保留 334 条高权重样本，加第二次 jaw 300 条。
- `lower_1000` 只来自第二次 lower；第一次 lower 已按用户要求整批排除。
- 这版整理包仍需模型任务做特征审计和 baseline/delta 策略确认；不要把它理解为已完成最终模型训练的数据闭环。
- 2026-06-27 追加采集了一批 Windows 端 lower 数据，尚未拉回 Mac、尚未合并进 `dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/`。run 路径：`C:\Users\sshuser\mapping\dataset_capture\runs\lower_800_20260627_s15n109_01`。
- 追加 lower run 采集结果：主体 `random=800`，另有 `anchor=9`、`anchor_transition=7`，总 `dataset.npz` 行数 `816`；MediaPipe detection_rate min/mean 都是 `1.0`；S15 使用新 neutral=`109`，S20 固定 `137`，S21 固定 `178`。
- 追加 lower run anchor 诊断：`dataset_capture\diagnostics\anchor_drift_lower_800_20260627_s15n109_01_20260627_231921`，状态 `ok`；`max_blend_mean_abs=0.0048767`，`max_landmark_mean_l2=0.0034993`；`trainable_samples=807`，`excluded_samples=9`，`warn_weighted_samples=1`。
- 2026-06-28 启动 `audio_mouth_focus_20260628_01` 采集，按用户要求只完成 Task 1/2 后停止。Windows run root：`C:\Users\sshuser\mapping\dataset_capture\runs\audio_mouth_focus_20260628_01`；diagnostics：`C:\Users\sshuser\mapping\dataset_capture\diagnostics\audio_mouth_focus_20260628_01`。
- `audio_mouth_focus_20260628_01_01_baseline_scan_800` 已完成：主体 `800`，anchor_transition `3`，anchor `9`，总 `812`；失败 `0`；检测率 min/mean `1.0/1.0`；anchor 质量 `ok`，`max_blend_mean_abs=0.0063858`，`max_landmark_mean_l2=0.0019619`；trainable `803`，excluded `9`；对齐抽检完成。
- `audio_mouth_focus_20260628_01_02_mouth_no_jaw_800` 已完成：主体 `800`，anchor_transition `3`，anchor `9`，总 `812`；失败 `0`；检测率 min/mean `1.0/1.0`；anchor 质量 `ok`，`max_blend_mean_abs=0.0034056`，`max_landmark_mean_l2=0.0015638`；trainable `803`，excluded `9`；对齐抽检完成。通道范围：S13 `65-113`，S14 `86-106`，S15 `75-111`，S16 `87-110`，S17 `70-108`，S18 `62-95`；S19 固定 `205`，S20/S21 固定。
- `audio_mouth_focus_20260628_01` 自动短暂进入 Task 3 `jaw_500`，用户要求停止后已中断；未完成的 Task 3 run 目录已删除，不作为有效数据。
- 重要读取注意：整理后的每个 `dataset.npz` 已内嵌逐样本 `quality_weight` 和 `train_mask`，长度与样本数一致。权重不是只能从 `diagnostics/sample_quality.npz` 找。
- 重要读取注意：整理包还内嵌 `source_run` 和 `source_sample_index`，用于追溯每条样本来自哪个原始 Windows run 和原始 sample index。
- 重要读取注意：现有 `mapping_model/direct_inverse/common.py` 旧逻辑主要查外部 `sample_quality.npz`；对于当前整理包，模型任务应先修改/确认 loader 优先读取 `dataset.npz` 内的 `quality_weight/train_mask`，否则可能把权重误当成全 1。
- 当前采集任务预设：`new_hardware_full_v1`，主体样本共 5400 条：
  1. `baseline_scan` 800 条，`local_scan`，按 16/24 局部窗口扫 baseline 附近。
  2. `mouth_no_jaw` 600 条，`scan`，完整软限位单/双通道扫描路径。
  3. `jaw` 600 条，`scan`，完整软限位单通道扫描路径。
  4. `lower` 1000 条，`random`，完整软限位随机路径采样。
  5. `brows` 600 条，`scan`，完整软限位单/双通道扫描路径。
  6. `eyelids` 600 条，`random`。
  7. `eyeballs` 600 条，`random`。
  8. `upper` 600 条，`random`。
- random/scan 任务不再先生成远目标再靠串口层白走过渡；采样计划会把远目标展开成连续路径点，路径点都会拍照并进入 dataset，目标相邻样本单电机变化尽量不超过 `10`。
- anchor 前后的回中路径会保存为 `sampling_mode=anchor_transition`，避免为了采 anchor 产生无图白走；这些是额外样本，`--samples` 仍表示主体样本数。
- campaign 正式 run 输出到 `dataset_capture/runs/<campaign-name>/<run-name>/`，避免 probe/失败 run 混在顶层。
- 2026-06-26 晚采集曾启动 `new_hw_full_20260626_03`，用户观察到 baseline 变化幅度太小后已停止；未形成正式有效数据，后续采集要使用更新后的采样策略。

## 数据质量策略待对齐

当前已实现：

- 命令排序：`nearest` 减少相邻姿态跳变。
- 转场保护：生成计划本身尽量保证相邻样本单电机变化不超过 `10`；`max_step_delta=10` 只作为真实发送兜底，避免异常跳变。
- 相机缓冲保护：发指令后等待 `1.2s`，丢弃 `12` 帧再采 burst。
- anchor：开头/中间/结尾各 `3` 条 `hardware_neutral`。
- 漂移分析：`analyze_anchor_drift.py` 输出 `sample_quality.csv/npz`，包含 `train_mask` 和 `quality_weight`。
- 对齐抽检：`alignment_check.py` 重发样本指令，生成原图/fresh 图对比。
- burst 内稳定性：每条样本记录 `burst_blend_std_mean`、`burst_blend_std_max`、`burst_landmark_mean_l2_std`、`burst_landmark_max_l2_std`；同一姿态 5 帧差异过大时，`sample_quality` 会降权或剔除。

建议新增或强化，但需要用户确认后再实现：

- 每个 run 自动生成 `quality_report.md`，汇总漂移、对齐、检测率、失败样本、通道覆盖。
- 新增 neutral/baseline 选择脚本：从一批候选样本中找“稳定、接近低表情强度、远离软限位、仍有双向动态空间”的 baseline，而不是直接改硬件 neutral。
- 新增 per-feature audit：判断每个几何特征是否有足够变化、是否被合理通道稳定驱动，生成 `feature_weights.json`。
- 新增 sample final weight：合并 drift、MediaPipe 检测率、图像质量、是否超限/裁剪、通道跳变风险。

## 后续针对性补采建议

来源：`mapping_model/morpheus_adapter_pseudo_inverse/reports/scale_mapping_v1/` 的尺度映射初始分析。该分析使用当前 robot 整理数据 `mapping_model/new_hw_bs_landmark_hybrid/reports/prepared_v1/datasets/bs_all.npz` 和 Morpheus raw BS，发现部分嘴部细节在 Morpheus 输出里有明显动态，但 robot 现有采集数据里对应 MediaPipe delta BS 变化接近噪声。

当前需要重点补采/专项验证的 weak_robot 嘴部 BS：

- `mouthFrownLeft`
- `mouthFrownRight`
- `mouthStretchLeft`
- `mouthStretchRight`
- `mouthUpperUpLeft`
- `mouthUpperUpRight`
- `mouthLowerDownLeft`

这些通道不要理解为“不重要”。它们与嘴角下压、嘴角横向拉伸、上唇上提、下唇下压等情绪/发音细节有关，对后续 Morpheus adapter 和音频表情是有价值的。当前问题是：现有 robot 数据没证明这些 BS 可以被稳定控制。

后续采集应增加一个嘴角/唇部细节专项任务，目标是判断这些语义能否由 S13-S18/S19 的组合稳定表达：

- 嘴角下压/抿嘴：重点观察 `mouthFrownLeft/Right`、`mouthPressLeft/Right`、`mouthShrugLower`。
- 嘴角横向拉伸：重点观察 `mouthStretchLeft/Right`、`mouthSmileLeft/Right`、`mouthDimpleLeft/Right`。
- 上唇上提：重点观察 `mouthUpperUpLeft/Right`、`mouthRollUpper`、`mouthShrugUpper`。
- 下唇下压：重点观察 `mouthLowerDownLeft/Right`、`jawOpen`、`mouthClose`、`mouthRollLower`。

采集策略建议：

- 不只做随机 lower；增加 S13-S18 的单通道、双通道、左右对称、左右反向组合扫描。
- 对 S15/S16/S17/S18 做更密的局部扫描，尤其靠近视觉变化明显的位置。
- 每个专项姿态应保留足够 anchor 和 burst 稳定性指标，避免把 MediaPipe 噪声误判为可控 BS。
- 每次专项采集后先跑 per-feature audit；只有当这些 weak_robot 通道的 robot delta 明显高于噪声，才把它们作为独立 adapter target。
- 如果专项采集后仍无法拉动这些 BS，应在 adapter 中把它们标记为 `semantic_only/remap_required`，用 `mouthDimple`、`mouthPress`、`mouthShrug`、`jawOpen` 等可达通道近似表达。

## 模型任务当前建议

- 不使用旧硬件数据训练。
- 当前优先使用 `dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/` 做数据审计和第一版 lower/audio-mouth forward model。
- 建议优先尝试 low-dimensional landmark geometry，但不是强制；模型任务应和 raw/delta blendshape 基线做对比。
- 不直接信任 robot MediaPipe raw blendshape 绝对值；若使用 blendshape，优先使用 baseline 后的 delta，并先审计偏置和动态范围。
- 已有整理包包含 anchor drift 的 `sample_quality` 结果；模型任务仍需要重新做 baseline/delta 选择、geometry audit 和 `feature_weights.json`。
- 训练时先重点看 `mouth_no_jaw_600`、`jaw_634`、`lower_1000`，再决定是否纳入 brows/eyelids/eyeballs/upper。
- 训练前必须验证样本权重实际生效：打印每个 run 的 `quality_weight min/mean/max`，其中 `jaw_634` 的最小值应约为 `0.9001`，不能全部变成 1。
- 若使用现有 direct/forward 训练脚本，优先修正数据加载逻辑：`dataset.npz` 内嵌权重优先，外部 `sample_quality.npz` 只作为 raw run 回退方案。
- 模型 agent 启动时优先读：
  - `PROJECT_MEMORY.md`
  - `mapping_model/forward_inverse_model/README.md`
  - `mapping_model/forward_inverse_model/LANDMARK_GEOMETRY_PILOT.md`
  - `dataset/README.md`

## 新硬件 BS/Landmark Hybrid 正向模型进度（2026-06-27）

用户确认本轮先不做逆向模型，只做正向模型；同时保留两条对照：

```text
BS-only forward
BS + landmark geometry auxiliary forward
```

已新增目录：

```text
mapping_model/new_hw_bs_landmark_hybrid/
```

已实现文件：

- `README.md`
- `feature_sets.py`
- `geometry_features.py`
- `models.py`
- `prepare_training_data.py`
- `train_forward.py`
- `validate_prepared_data.py`

当前训练输入：

```text
motor_delta = S1-S19，按当前 limits_manual.json neutral/soft limits 归一化
S20/S21 不训练
```

当前 baseline：

```text
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/baseline_scan_800
sample_index = 68
source_sample_index = 71
method = exact_current_neutral
S15 = 109
```

baseline 样本质量：

```text
quality_weight = 1.0
detection_rate = 1.0
burst_blend_std_mean = 0.002894631
burst_landmark_mean_l2_std = 0.0005942443
```

当前准备脚本输出：

```text
mapping_model/new_hw_bs_landmark_hybrid/reports/prepared_v1/
  baseline.json
  blendshape_audit.json
  landmark_feature_spec.json
  prepare_summary.json
  validation_summary.json
  validation_report.md
  datasets/
    bs_all.npz
    bs_all_geo_aux.npz
    bs_reliable_broad.npz
    bs_reliable_strict.npz
    bs_reliable_broad_geo_aux.npz
```

准备结果：

```text
samples = 5434
bs_all: input=19, bs=51, geo=0
bs_all_geo_aux: input=19, bs=51, geo=37
bs_reliable_broad: input=19, bs=43, geo=0
bs_reliable_strict: input=19, bs=17, geo=0
bs_reliable_broad_geo_aux: input=19, bs=43, geo=37
```

S15 混合状态已记录但不改原始 motor：

```text
current_neutral = 37
moving_or_other = 1363
old_hold = 4034
```

训练脚本默认使用 region-aware loss mask：

```text
upper/brows/eyelids/eyeballs 样本不参与 lower/mouth BS loss
lower/mouth/jaw 样本不参与 upper BS loss
baseline_scan 样本按每行 moving_channels 只参与对应区域 loss
```

训练脚本已支持三种 `model_scope`：

```text
full  = S1-S19 -> 全脸目标，使用 region-aware loss mask
upper = S1-S10 -> brow/eyelid/eyeball 目标，只保留上半脸有效样本
lower = S11-S19 -> mouth/jaw/cheek/nose 目标，只保留下半脸有效样本
```

输出路径为：

```text
mapping_model/new_hw_bs_landmark_hybrid/reports/train_v1/<variant>/<model_scope>/<arch>/
```

2026-06-27 二次审计修复：

- 原先 `baseline_scan` 整体参与全区域 loss，可能污染网络；已改为 sample-level mask。
- `training_log.md` 已改为人可读 Markdown，包含训练参数、数据 split、S15 状态、mask 覆盖率、target scale、epoch loss 表格和最终 summary。
- 新增 `validate_prepared_data.py`，正式训练前检查 shape、NaN/Inf、sample weight、mask 覆盖、target 动态范围、每个 feature 监督样本数。

当前 validation 结果：

```text
prepared_v1 validation: ok
errors = 0
warnings = 2
warning: bs_all 和 bs_all_geo_aux 中 cheekSquintLeft/Right、noseSneerLeft/Right 接近零动态范围
bs_reliable_broad / bs_reliable_strict / bs_reliable_broad_geo_aux: no warnings
```

当前 BS variants：

```text
bs_all = 除 _neutral 外所有 51D BS
bs_all_geo_aux = 除 _neutral 外所有 51D BS + 37D landmark geometry auxiliary
bs_reliable_broad = 43D，覆盖嘴部/眼皮/眼球/眉毛，弱 BS 低权重
bs_reliable_strict = 17D，强审计可靠 BS
bs_reliable_broad_geo_aux = 43D BS + 37D landmark geometry auxiliary
```

2026-06-27 更新：

- 新增 `bs_all_geo_aux`，用于“全部 BS + landmark geometry auxiliary”的对照。
- `bs_all` 和 `bs_all_geo_aux` 的 BS feature weight 均为 1.0；`bs_reliable_strict` 内部特征权重为 1.0；`bs_reliable_broad` 继续按 high/mid/low 加权。
- full/upper/lower scope 都在训练前裁剪输入通道、target 特征和有效样本，避免 upper/lower 独立模型被无关区域样本污染。
- 2026-06-27 参数审查后，当前主实验训练 8 个模型：`bs_all/full`、`bs_all/upper`、`bs_all/lower`、`bs_all_geo_aux/full`、`bs_all_geo_aux/upper`、`bs_all_geo_aux/lower`、`bs_reliable_broad/full`、`bs_reliable_strict/full`。
- 当前默认训练参数已改为更适合 Mac/小数据的设置：`batch_size=256`、`geo_loss_weight=0.35`、`min_delta=1e-5`、`ReduceLROnPlateau(factor=0.5, patience=15, min_lr=1e-5)`、`grad_clip=1.0`。
- 当前 `/opt/miniconda3/envs/mediapipe` 检查结果：`torch=2.12.1`、`mps_built=True`、`mps_available=False`。如果用户要用 `--device mps`，需先确认其终端里 `torch.backends.mps.is_available()` 为 True。
- 已新增 `mapping_model/new_hw_bs_landmark_hybrid/requirements.txt`，用于新 conda 环境安装训练依赖。
- 已新增 `mapping_model/new_hw_bs_landmark_hybrid/train_8_mps.sh`，默认按 MPS 顺序训练上述 8 个模型；可用环境变量覆盖 `PYTHON_BIN`、`DEVICE`、`ARCH`、`EPOCHS`、`BATCH_SIZE`、`OUT_ROOT`。
- 已新增 `mapping_model/new_hw_bs_landmark_hybrid/visual_report.py`，从 `metrics.json` 和 `training_curve.csv` 生成纯 HTML 可视化报告；`train_forward.py` 训练结束会自动写 `visual_report.html`，`train_8_mps.sh` 最后会生成总入口 `visual_index.html`。

已做本地 smoke training，不是正式训练：

```text
bs_all/small, epochs=1, CPU: pass
bs_reliable_broad/small, epochs=1, CPU: pass
bs_reliable_strict/small, epochs=1, CPU: pass
bs_reliable_broad_geo_aux/small, epochs=2, CPU: pass
```

smoke 输出：

```text
mapping_model/new_hw_bs_landmark_hybrid/reports/smoke_train_v3/
```

已做 scope smoke training，不是正式训练：

```text
bs_all/full|upper|lower, small, epochs=1, CPU: pass
bs_reliable_broad_geo_aux/full|upper|lower, small, epochs=1, CPU: pass
bs_all_geo_aux/full|upper|lower, small, epochs=1, CPU: pass
```

scope smoke 输出：

```text
mapping_model/new_hw_bs_landmark_hybrid/reports/smoke_scope_v1/
```

参数更新后已做 smoke training，不是正式训练：

```text
bs_all_geo_aux/lower/small, epochs=2, CPU: pass
```

参数 smoke 输出：

```text
mapping_model/new_hw_bs_landmark_hybrid/reports/smoke_params_v1/
```

当前 `reports/train_v1` 下 8 个正式训练目录已生成可视化报告：

```text
mapping_model/new_hw_bs_landmark_hybrid/reports/train_v1/visual_index.html
mapping_model/new_hw_bs_landmark_hybrid/reports/train_v1/<variant>/<scope>/base/visual_report.html
```

## Threshold Adapter V1 进度（2026-06-28）

用户决定先暂不做连续尺度映射，改试阈值触发方案：

```text
Morpheus BS <= threshold -> robot target = 0
Morpheus BS > threshold  -> robot target = robot top3/bottom3 方向极限
```

已新增：

```text
mapping_model/new_hw_bs_landmark_hybrid/threshold_adapter.py
```

当前规则：

- neutral 默认 Morpheus 全 0 对应 robot target delta 全 0，不做每段音频 baseline。
- 阈值来自 `Morpheus-Software/result_mapping_diag/*.npy` 的 Morpheus BS 分布，默认 positive values 的 p80，且限制在 `[0.03, 0.75]`。
- 机器人目标最大值来自 `prepared_v1/datasets/bs_all.npz` 中 lower BS 的 top3/bottom3 均值；`threshold_adapter.py` 默认 `--robot-range-mode topk --robot-extreme-k 3`。如需退回旧规则可用 `--robot-range-mode percentile`。
- 方向判断：优先看机器人 delta p50 符号；p50 绝对值小于 `1e-3` 时，看 top3/bottom3 哪边绝对值更大。
- target 生成方式默认 `hard`：超过阈值直接给方向最大值；脚本也保留 `--activation ramp` 调试选项。
- 输出 target 是 lower 32D robot BS target，关闭的特征保留为 0。

默认启用 lower/mouth broad feature set：

```text
jawOpen, mouthPucker, mouthFunnel, mouthRollUpper, mouthShrugLower,
mouthRollLower, mouthPressLeft, mouthPressRight, mouthClose, mouthShrugUpper,
mouthDimpleLeft, mouthDimpleRight, mouthLeft, mouthRight,
mouthSmileLeft, mouthSmileRight, mouthStretchLeft, mouthStretchRight,
mouthUpperUpLeft, mouthUpperUpRight, mouthLowerDownLeft, mouthLowerDownRight,
mouthFrownLeft, mouthFrownRight
```

默认关闭：

```text
cheekPuff, cheekSquintLeft/Right, noseSneerLeft/Right,
jawForward, jawLeft, jawRight
```

已生成测试输出：

```text
mapping_model/new_hw_bs_landmark_hybrid/reports/adapter_threshold_v1/ted1/
mapping_model/new_hw_bs_landmark_hybrid/reports/adapter_threshold_v1/happy/
```

输出文件：

```text
adapter_target.npz
adapter_config.json
adapter_report.html
```

当前观察：

- `ted1`: 643 frames, lower target dim 32, enabled 24, active features 24。
- `happy`: 117 frames, lower target dim 32, enabled 24, active features 22。
- 使用 top3/bottom3 后，`mouthSmileLeft/Right` target 上限约从 p99 的 `0.0024/0.0015` 提高到 top3 mean 的 `0.0214/0.0142`，微笑 target 明显增强。

下一步正式训练建议：

```text
1. bs_all / full, arch=base, epochs=400
2. bs_all / upper, arch=base, epochs=400
3. bs_all / lower, arch=base, epochs=400
4. bs_all_geo_aux / full, arch=base, epochs=400
5. bs_all_geo_aux / upper, arch=base, epochs=400
6. bs_all_geo_aux / lower, arch=base, epochs=400
7. bs_reliable_broad / full, arch=base, epochs=400
8. bs_reliable_strict / full, arch=base, epochs=400
```

正式训练前如要上 4090，需同步：

```text
mapping_model/new_hw_bs_landmark_hybrid/
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/
```

## 链路整合当前建议

- 旧硬件播放/训练结果只作历史参考，不直接用于新硬件。
- 新硬件未重新训练前，不要用旧模型输出真实控制命令。
- 链路整合 agent 启动时优先读：
  - `PROJECT_MEMORY.md`
  - `全链路技术方案.md`
  - 当前模型 agent 给出的最新 checkpoint/feature 配置说明

## 下一步

数据采集模块优先级：

1. 等模型任务完成当前整理包的数据审计后，再决定是否需要补采。
2. 下次用户明确要求同步/采集时，先确保 Windows 端 `limits_manual.json` 和采集代码包含 S15 `neutral=109`。
3. 若补采，优先 lower/audio-mouth：`mouth_no_jaw`、`jaw`、`lower`；每批继续做对齐抽检和 anchor 分析。
4. 若模型审计发现某些通道/几何特征无效，再按问题区域做局部补采，不直接重跑全量 campaign。

## Morpheus 伪逆向数据准备（2026-06-28）

EmotionTalk 已整理第一版强情绪偏置统计子集：

```text
dataset/morpheus_audio_to_raw_blendshape_targets/emotiontalk_selected_640clips_scale_stats_v1/
```

用途：

```text
先生成 Morpheus raw BS，再用于尺度映射、中性/deadzone、强情绪动态范围分析
```

抽样结果：

```text
total:    640
neutral:  120
anger:    120
surprise: 100
happy:     90
sad:       70
disgust:   70
fear:      70
```

质量：

```text
audio readable: 640/640
duration range: 0.806s - 7.994s
mean duration: 3.453s
```

核心文件：

```text
manifest.jsonl
manifest.csv
summary.json
subset_report.html
audio/*.wav
```

生成 Morpheus BS 时必须保持 raw：

```text
no random blink
no smoothing
no emotion post-policy
no micro-expression strategy
no adapter remap
```

当前 weak_robot feature 临时策略：

```text
默认封锁，不直接映射到 robot target
direct_target_weight = 0
adapter_output = 0
```

对应 feature：

```text
mouthFrownLeft
mouthFrownRight
mouthStretchLeft
mouthStretchRight
mouthUpperUpLeft
mouthUpperUpRight
mouthLowerDownLeft
```

如后续嘴部表情仍显不足，可以试极低权重 remap，但单个 source 总权重不超过 `0.08`；不允许把 `mouthFrownLeft/Right` 强映射到 smile，因为这是机械相关而不是语义一致。

### Raw BS 生成完成

已生成 EmotionTalk 第一版 Morpheus raw BS：

```text
dataset/morpheus_audio_to_raw_blendshape_targets/emotiontalk_selected_640clips_scale_stats_v1/morpheus_bs_raw/
```

数量：

```text
EmotionTalk raw BS: 640 npy
Morpheus local raw BS: 11 npy
combined raw stats: 651 clips
total frames: 69,959
approx duration: 38.866 min @ 30fps
quality_status: ok 651/651
```

统一入口：

```text
dataset/morpheus_audio_to_raw_blendshape_targets/morpheus_bs_stats_v1/
manifest.jsonl
summary.json
validation_report.html
```

注意：

```text
raw_bs_stats_v1 只保存引用路径，不复制音频或 npy。
EmotionTalk wav 占 371MB，raw BS 只占 15MB。
生成脚本已改为默认 --no-copy-audio，避免后续音频重复拷贝导致体积翻倍。
```

基于 651 clips 重跑尺度映射报告：

```text
mapping_model/morpheus_adapter_pseudo_inverse/reports/scale_mapping_emotiontalk_v1/lower/
mapping_model/morpheus_adapter_pseudo_inverse/reports/scale_mapping_emotiontalk_v1/upper/
mapping_model/morpheus_adapter_pseudo_inverse/reports/scale_mapping_emotiontalk_v1/all/
```

结果：

```text
lower: 24 features, ok 17, weak_robot 7
upper: 19 features, ok 19
all:   43 features, ok 36, weak_robot 7
```

weak_robot 仍为：

```text
mouthFrownLeft
mouthFrownRight
mouthStretchLeft
mouthStretchRight
mouthUpperUpLeft
mouthUpperUpRight
mouthLowerDownLeft
```

判断：

```text
强情绪 Morpheus 数据进入后，weak feature 没有变化，说明主要短板在 robot 当前可达空间/正向模型监督，而不是 Morpheus 没有输出。
后续伪标签生成时这些 weak_robot 不做同名 direct target，但允许 very_low_weight_remap。
```

### Scale Adapter EmotionTalk V1

已基于 651 clips / 69,959 frames 生成第一版尺度 adapter 配置：

```text
mapping_model/morpheus_adapter_pseudo_inverse/configs/scale_adapter_emotiontalk_v1/
```

主配置：

```text
all/adapter_config.json
all/adapter_report.html
all/ADAPTER_ANALYSIS.md
all/evaluation/projection_report.html
```

中性值选择：

```text
robot neutral = delta 0
Morpheus neutral = raw BS 0
effective neutral = per-feature deadzone
```

理由：

```text
robot 数据已经按硬件 baseline 做 delta；
Morpheus raw BS 的理论中性是 0；
不选某条音频/某一帧做中性，避免每段语音都要人工 baseline；
Morpheus 的 residual bias 通过每个 feature 的 deadzone 压回 0。
```

尺度映射：

```text
positive deadzone = Morpheus positive p10, min 0.01
positive high     = Morpheus positive p99
robot target      = robot top3/bottom3 mean，按可达方向选正/负
negative mapping  = 默认关闭，只保留 eyeBlinkLeft/Right 的 bidirectional
gamma             = 1.0
```

weak_robot 策略已从封锁改为极低权重 remap：

```text
direct_target_weight = 0
max_total_weight_per_source = 0.02
```

语义：

```text
weak feature 不直接生成同名 robot target；
只把自己的 normalized activation 以 1.5%-2.0% 注入相关可达 feature。
```

投影检查结果：

```text
zero input max abs output = 0.0
weak max abs contribution = 0.01748
weak targets = jawOpen, mouthLowerDownRight, mouthPucker, mouthRollLower, mouthShrugLower, mouthShrugUpper
```

判断：

```text
这版 weak 权重足够低，主要增加细节，不应主导嘴部运动。
如果实机觉得细节仍完全不可见，可以把 weak max_total_weight_per_source 从 0.02 提到 0.03；
如果出现乱动，先降回 0.01 或关闭 weak remap。
```

### Deadzone Review 与 Micro Pseudo Dataset（2026-06-28）

用户要求重新判断 deadzone 是否过大，以及先尝试生成微型伪数据集。

结论：

```text
v1 的 lower deadzone=p10/min0.01 偏保守，会吞掉嘴部低幅细节。
v2_detail 改为 lower p05/min0.005，upper 仍 p10/min0.01。
```

配置：

```text
mapping_model/morpheus_adapter_pseudo_inverse/configs/scale_adapter_emotiontalk_v2_detail/
```

审查报告：

```text
mapping_model/morpheus_adapter_pseudo_inverse/configs/scale_adapter_emotiontalk_v2_detail/DEADZONE_REVIEW.md
mapping_model/morpheus_adapter_pseudo_inverse/configs/scale_adapter_emotiontalk_v2_detail/deadzone_comparison.csv
```

关键对比：

```text
jawOpen:        deadzone 0.0269 -> 0.0179
mouthPucker:    deadzone 0.0401 -> 0.0314
mouthSmileLeft: deadzone 0.0528 -> 0.0286
mouthRight:     deadzone 0.0100 -> 0.0050
```

静音 probe：

```text
dataset/morpheus_audio_to_raw_blendshape_targets/silence_audio_morpheus_bs_probe/
```

发现：

```text
纯静音 Morpheus 仍会输出明显 BS。
因此静音防噪不能靠继续加大 deadzone，否则会牺牲正常说话细节；
必须在 adapter/pseudo/runtime 中加入 audio-energy gate。
```

已生成正式 lower 时序伪逆向数据集：

```text
dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/
```

布局：

```text
manifest_all.jsonl           1302 rows
summary.json
quality_report.html
run_config.json
generation.log
bs_all_lower_base/
  manifest.jsonl             651 rows
  clips/*.npz
  optimization_curves/*.json
  summary.json
bs_all_geo_aux_lower_base/
  manifest.jsonl             651 rows
  clips/*.npz
  optimization_curves/*.json
  summary.json
```

数据规模：

```text
source clips = 651
pseudo samples = 1302
frames = 139918
size ~= 98M
forward models:
  bs_all_lower_base
  bs_all_geo_aux_lower_base
```

每个 npz 的关键字段：

```text
model_input_bs_delta [T, 32]  # 逆向模型输入
label_motor_delta    [T, 9]   # 逆向模型标签
morpheus_bs_raw      [T, 52]  # 原始 Morpheus 输出，无 blink/micro/smoothing
forward_pred_bs      [T, 32]
abs_error            [T, 32]
speech_gate          [T]
commands             [T, 21]
```

正式 pseudo_lower_v1 参数：

```text
adapter = scale_adapter_emotiontalk_v2_detail/lower
target_gain = 0.70
motor_limit = 1.00
motor_l2 = 0.003
velocity_weight = 0.04
saturation_l2 = 0.002
saturation_start = 0.95
saturation_run_l2 = 0.50
steps = 300
audio gate = max(1e-4, 0.03 * clip_energy_p95)
```

饱和项实现注意：

```text
saturation loss 现在按 (abs(motor)-start)/(motor_limit-start) 归一化。
这样 0.95-1.00 区间的连续贴边惩罚才有实际约束力。
```

判断标准：

```text
允许少量电机短促冲到接近 1；
不要求完全不贴边；
主要避免连续很多帧顶在 1 附近。
```

质量，bs_all_lower_base：

```text
clips = 651
frames = 69959
recon_abs_mean mean = 0.01627
recon_abs_p95 mean = 0.07324
motor_abs_p95 mean = 0.96999
global motor >= 0.98 = 2.76%
global motor >= 0.99 = 0.40%
max motor = 0.9973
max consecutive >= 0.98 = 1 frame
```

质量，bs_all_geo_aux_lower_base：

```text
clips = 651
frames = 69959
recon_abs_mean mean = 0.01546
recon_abs_p95 mean = 0.07475
motor_abs_p95 mean = 0.95715
global motor >= 0.98 = 1.40%
global motor >= 0.99 = 0.27%
max motor = 0.9972
max consecutive >= 0.98 = 1 frame
```

训练注意：

```text
同一个 source clip 对应两个 forward_model_id，会有两套 pseudo label。
数据文件已经按正向模型分成两个目录。
根目录 manifest_all.jsonl 是总索引；每个模型目录里有自己的 manifest.jsonl。
后续训练若不做 teacher ensemble，不建议盲目混合两个 forward_model_id 的同 clip 标签。
```

### Pseudo Lower MLP 逆向建模（2026-06-28）

已新增 MLP 逆向模型代码：

```text
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/
```

核心文件：

```text
models.py
train_mlp_inverse.py
README.md
MODEL_REASONABLENESS.md
```

任务定义：

```text
input  = model_input_bs_delta [T, 32]
output = label_motor_delta    [T, 9] 默认 S11-S19
```

模型结构：

```text
MLP-base = 32 -> 128 -> 128 -> 64 -> 9, tanh
MLP-wide = 32 -> 256 -> 256 -> 128 -> 9, tanh
```

如果 runtime 不希望驱动 S19：

```text
train_mlp_inverse.py 支持 --drop-motor-channels S19
此时 output = S11-S18, 8 dims
```

默认训练策略：

```text
两个 label 版本分开训练：
  dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/bs_all_lower_base/
  dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/bs_all_geo_aux_lower_base/

split = clip-level, emotion-stratified
train/val/test = 80/10/10 by clip
loss = SmoothL1(beta=0.05)
frame_weight = 0.5 + 0.5 * speech_gate
batch_size = 2048
lr = 1e-3
weight_decay = 1e-4
dropout = 0.03
patience = 45
epochs = 300
```

训练命令，先跑 geo_aux teacher：

```bash
/opt/miniconda3/envs/mediapipe/bin/python -m mapping_model.morpheus_adapter_pseudo_inverse.inverse_mlp.train_mlp_inverse \
  --dataset-dir dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/bs_all_geo_aux_lower_base \
  --out-dir mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/pseudo_lower_v1/bs_all_geo_aux_lower_base/base \
  --arch base \
  --device mps
```

再跑 bs_all teacher：

```bash
/opt/miniconda3/envs/mediapipe/bin/python -m mapping_model.morpheus_adapter_pseudo_inverse.inverse_mlp.train_mlp_inverse \
  --dataset-dir dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/bs_all_lower_base \
  --out-dir mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/pseudo_lower_v1/bs_all_lower_base/base \
  --arch base \
  --device mps
```

输出报告：

```text
checkpoint.pt
summary.json
training.log
metrics.csv
training_report.html
run_config.json
```

已完成 smoke test：

```text
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/smoke_bs_all_geo_aux_lower_base/base/
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/smoke_bs_all_lower_base/base_drop_s19/
```

smoke test 只验证链路，不作为正式训练结果。

建模合理性结论：

```text
每个 teacher 有 651 clips / 69959 frames，足够训练 MLP-base。
有效独立单位仍是 651 条音频，所以必须按 clip 分割，不可随机按帧分割。
伪标签已经由 forward model 反解到可达 motor，因此 MLP 训练阶段不再做 reachable subspace。
MLP 是 frame-wise baseline，后续 TCN 仍可复用同一数据格式。
两个 teacher label 不能默认混训，先分别训练和实机比较。
S19 当前幅度较弱，默认保留；如实机不使用 S19，可训练 8 维 drop_s19 版本。
```

### 4090 正式训练结果：Pseudo Lower MLP（2026-06-28）

已将数据集和训练代码传到 4090：

```text
host = Slai_Lab_4090
remote = /home/hailab/yaorui/mapping_training/
env = yaorui_mapping_training
gpu = NVIDIA GeForce RTX 4090 24GB
torch = 2.12.1+cu130
```

远端训练脚本：

```text
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/run_4090_pseudo_lower_v1.sh
```

训练参数：

```text
epochs = 1000
patience = 160
batch_size = 4096
lr = 1e-3
weight_decay = 1e-4
dropout = 0.03
loss = SmoothL1(beta=0.05)
frame_weight = mixed_gate = 0.5 + 0.5 * speech_gate
device = cuda
split = clip-level, emotion-stratified, train/val/test = 521/65/65 clips
```

已拉回本地：

```text
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/remote_4090_pseudo_lower_v1/
```

包含：

```text
checkpoint.pt
summary.json
training.log
stdout.log
metrics.csv
training_report.html
comparison_summary.json
comparison_report.html
```

四个训练结果：

```text
bs_all_geo_aux_lower_base / wide
  best_epoch = 235
  val_mae = 0.03038
  test_mae = 0.03009
  test_mae_p95 = 0.10811
  raw_pred_invalid_side_ratio = 17.10%

bs_all_geo_aux_lower_base / base
  best_epoch = 585
  val_mae = 0.03035
  test_mae = 0.03040
  test_mae_p95 = 0.10911
  raw_pred_invalid_side_ratio = 18.90%

bs_all_lower_base / wide
  best_epoch = 196
  val_mae = 0.03441
  test_mae = 0.03034
  test_mae_p95 = 0.11682
  raw_pred_invalid_side_ratio = 19.91%

bs_all_lower_base / base
  best_epoch = 426
  val_mae = 0.03486
  test_mae = 0.03108
  test_mae_p95 = 0.11775
  raw_pred_invalid_side_ratio = 12.60%
```

当前推荐 checkpoint：

```text
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/remote_4090_pseudo_lower_v1/bs_all_geo_aux_lower_base/wide/checkpoint.pt
```

推荐理由：

```text
1. test_mae 最低：0.03009
2. test_mae_p95 最低：0.10811
3. geo_aux teacher 明显优于 bs_all teacher
4. wide 相比 base 有小幅提升，但差距不大；若追求 runtime 简洁，base 也可作为备选
```

重要判断：

```text
这次重训使用的是 bounded pseudo label，标签本身已按 limits_manual 的物理可行电机方向约束。
数据集 bounds audit：invalid_count = 0, invalid_ratio = 0.0。
raw MLP 输出仍会有少量单边通道越到无效侧，主要是接近 0 的小噪声；runtime 默认只做 physical feasible clamp，不做 sign-invert。
优先试 geo_aux/wide；若实机出现过拟合/抖动，再试 geo_aux/base。
```

链路整合 handoff：

```text
project_memory/CHAIN_INTEGRATION_HANDOFF_20260628.md
```

## 链路整合：Pseudo Lower Runtime（2026-06-28）

当前 runtime 已接通：

```text
Morpheus raw BS [T,52]
-> lower scale adapter v2 detail
-> pseudo inverse MLP geo_aux/wide
-> motor delta S11-S19
-> S1-S21 command timeline
```

runtime 脚本：

```text
mapping_model/morpheus_adapter_pseudo_inverse/runtime_lower_inverse.py
```

运行说明：

```text
mapping_model/morpheus_adapter_pseudo_inverse/RUNTIME_INTEGRATION.md
```

speech 模块交接契约：

```text
输入 audio_wav + Morpheus raw BS。
raw BS 可以是 .npy，也可以是 .npz。
.npz 推荐字段名 morpheus_bs_raw；runtime 也兼容 morpheus_bs/raw_bs/bs_raw/prediction 等明确 52D 字段。
不要把机器人采集得到的 MediaPipe blendshape 直接作为 Morpheus raw BS 输入。
```

默认策略：

```text
checkpoint = bs_all_geo_aux_lower_base/wide/checkpoint.pt
fallback = bs_all_geo_aux_lower_base/base/checkpoint.pt
input_fps = 30
output_fps = 50, capped at 50
target_gain = 0.70
motor_smooth_sec = 0.08
post_smooth_sec = 0.04
max_step_delta = 6
prepend_neutral_sec = 0.50
append_neutral_sec = 0.45
hardware audio_offset = 0.50
limit_direction_correction = false
primary_negative_direction_correction = false
jaw_s19_compensation = false by default, only optional diagnostic fallback
feasible_motor_clamp = true, clamp invalid physical side to feasible motor-delta interval; no sign inversion
```

当前只输出 lower 相关通道：

```text
MLP 输出 S11-S19
S1-S10、S20-S21 按 neutral 回填
S20/S21 frozen 不允许变化
```

已本地生成并校验：

```text
happy_bounded_geo_aux_wide_no_special:
  csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/happy_bounded_geo_aux_wide_no_special/commands_timeline_geo_aux_wide.csv
  rows = 246
  transitions = 4
  end_sec = 4.806667
  clipped_rows = 0
  frozen_changed = {}
  limit_direction_correction = false
  jaw_s19_compensation = false
  S19 range = 200..205

ted1_bounded_geo_aux_wide_no_special:
  csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/ted1_bounded_geo_aux_wide_no_special/commands_timeline_geo_aux_wide.csv
  rows = 1136
  transitions = 17
  end_sec = 22.34
  clipped_rows = 0
  frozen_changed = {}
  limit_direction_correction = false
  jaw_s19_compensation = false
  S19 range = 194..205

angry1_bounded_geo_aux_wide_no_special:
  csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/angry1_bounded_geo_aux_wide_no_special/commands_timeline_geo_aux_wide.csv
  rows = 238
  transitions = 6
  end_sec = 4.606667
  clipped_rows = 0
  frozen_changed = {}
  limit_direction_correction = false
  jaw_s19_compensation = false
  S19 range = 203..205
```

判断：

```text
no_special runtime 链路已确认不使用 sign-invert，也不使用 S19 手写补偿。
S19 在无补偿下仍偏弱，说明新 MLP 虽然学到了正确负方向，但 jawOpen 分配强度不足；这不是串口问题。
如果用户只要求视觉演示，可以临时打开 --jaw-s19-compensation 做对照；但默认集成链路保持关闭。
后续真正解决应通过重新生成/加权 pseudo label 或训练 channel-specific constrained output，而不是 runtime * -1。
```

实机策略：

```text
1. 优先发送 happy_bounded_geo_aux_wide_no_special 做短样例。
2. 如果实机表现有抖动或过拟合感，再生成并发送 happy_bounded_geo_aux_base_no_special 对照。
3. 如果 wide/base 都偏锐，先提高 motor_smooth_sec 或降低 motor_output_scale，不重新训练。
4. 长样例 ted1_bounded_geo_aux_wide_no_special 只在短样例安全后再发。
```

当前阻塞：

```text
本地 runtime 已完成；Windows 实机发送前需要把 CSV/summary 同步到 slai_lab_workcomputer。
上一次 scp 被审批层中断；后续必须等用户明确同意后再执行复制和真实串口发送。
2026-06-28 已同步 no_special 新模型链路和 happy_bounded_geo_aux_wide_no_special CSV 到 Windows，并完成一次 COM5 真实输出。
Windows 端 limits_manual.json 仍是新硬件配置：S15 neutral=109，S19 neutral=205，S20/S21 frozen。
```

实机发送记录（2026-06-28）：

```text
以下是历史发送记录，不代表当前默认 no_special 重训模型已经同步并发送：

已同步：
  mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/happy_geo_aux_wide_50fps/commands_timeline_geo_aux_wide.csv
  mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/happy_geo_aux_wide_50fps/runtime_lower_inverse_summary.json

已补同步远端缺失的硬件播放脚本：
  mapping_model/direct_inverse/hardware_eval/play_audio_timeline_demo.py

COM4 打开失败：Windows 端不存在该端口。
串口枚举：
  COM1 = system communication port
  COM3 = Intel AMT SOL
  COM5 = USB device, VID:PID=CAFE:4011

已用 COM5 成功发送 happy_geo_aux_wide_50fps：
  rows = 248
  transition_rows = 6
  clipped_rows = 0
  frozen_changed = {}
  audio_offset = 0.5
  final_neutral = sent

当前实机默认串口应使用 COM5，而不是 COM4。

2026-06-28 no_special bounded geo_aux/wide 远端输出：
  sample = happy_bounded_geo_aux_wide_no_special
  csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/happy_bounded_geo_aux_wide_no_special/commands_timeline_geo_aux_wide.csv
  rows = 246
  transition_rows = 4
  clipped_rows = 0
  frozen_changed = {}
  audio_offset = 0.5
  audio_start_row = 28/246
  port = COM5
  final_neutral = sent
  sign-invert = false
  jaw_s19_compensation = false

2026-06-28 S19 手写补偿版远端输出：
  sample = happy_bounded_geo_aux_wide_s19_comp
  csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/happy_bounded_geo_aux_wide_s19_comp/commands_timeline_geo_aux_wide.csv
  rows = 248
  transition_rows = 6
  clipped_rows = 0
  frozen_changed = {}
  audio_offset = 0.5
  audio_start_row = 28/248
  port = COM5
  final_neutral = sent
  sign-invert = false
  jaw_s19_compensation = true
  S19 local command range = 171..205

2026-06-28 中文音频 S19 手写补偿版远端输出：
  sample = chinese_qa2_long_bounded_geo_aux_wide_s19_comp
  audio = dataset/demo_audio_and_morpheus_bs_cache/chinese_qa2_long.wav
  csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/chinese_qa2_long_bounded_geo_aux_wide_s19_comp/commands_timeline_geo_aux_wide.csv
  audio_duration_sec = 11.810
  rows = 654
  transition_rows = 15
  clipped_rows = 0
  frozen_changed = {}
  audio_offset = 0.5
  audio_start_row = 31/654
  port = COM5
  final_neutral = sent
  sign-invert = false
  jaw_s19_compensation = true
  S19 local command range = 188..205

2026-06-28 中文音频 S19 手写补偿 gain=2 远端输出：
  sample = chinese_qa2_long_bounded_geo_aux_wide_s19_comp_gain2
  audio = dataset/demo_audio_and_morpheus_bs_cache/chinese_qa2_long.wav
  csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/chinese_qa2_long_bounded_geo_aux_wide_s19_comp_gain2/commands_timeline_geo_aux_wide.csv
  audio_duration_sec = 11.810
  rows = 654
  transition_rows = 15
  clipped_rows = 0
  frozen_changed = {}
  audio_offset = 0.5
  audio_start_row = 31/654
  port = COM5
  final_neutral = sent
  sign-invert = false
  jaw_s19_compensation = true
  jaw_s19_gain = 2.0
  S19 local command range = 175..205

2026-06-28 换音频 malaya S19 手写补偿远端输出：
  sample = malaya_bounded_geo_aux_wide_s19_comp
  audio = Morpheus-Software/audio/malaya.wav
  csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/malaya_bounded_geo_aux_wide_s19_comp/commands_timeline_geo_aux_wide.csv
  audio_duration_sec = 10.058
  rows = 568
  transition_rows = 17
  clipped_rows = 0
  frozen_changed = {}
  audio_offset = 0.5
  audio_start_row = 30/568
  port = COM5
  final_neutral = sent
  sign-invert = false
  jaw_s19_compensation = true
  jaw_s19_gain = 1.0
  raw jawOpen p95 ~= 0.509
  S19 local command range = 170..205

2026-06-28 中文音频 S17/S18 runtime 补偿远端输出：
  sample = chinese_qa2_long_bounded_geo_aux_wide_s19_s17s18_comp_v1
  source = chinese_qa2_long_bounded_geo_aux_wide_s19_comp_gain2
  audio = dataset/demo_audio_and_morpheus_bs_cache/chinese_qa2_long.wav
  csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/chinese_qa2_long_bounded_geo_aux_wide_s19_s17s18_comp_v1/commands_timeline_geo_aux_wide.csv
  rows = 655
  transition_rows = 16
  clipped_rows = 0
  frozen_changed = {}
  max_step = 6
  audio_offset = 0.5
  audio_start_row = 31/655
  port = COM5
  final_neutral = sent
  compensation = S17/S18 positive compensation from S19 open_norm
  s17_gain = 1.05
  s18_gain = 1.15
  S17 local command range = 70..104
  S18 local command range = 62..95
  S19 local command range = 175..205

2026-06-28 多段中文音频 S17/S18 runtime 补偿远端输出：
  先为 8 段中文 demo 生成 Morpheus raw BS：
    dataset/demo_audio_and_morpheus_bs_cache/morpheus_bs_raw/demo/{chat,chat2,news,news2,qa,qa2,story,story2}.npy
  按 jawOpen p95 选择更强的 3 段：
    news2 jawOpen p95 ~= 0.307
    story jawOpen p95 ~= 0.303
    qa    jawOpen p95 ~= 0.249
  共同策略：
    jaw_s19_compensation = true
    jaw_s19_gain = 2.0
    S17/S18 positive compensation from S19 open_norm
    s17_gain = 1.05
    s18_gain = 1.15
    sign-invert = false
    port = COM5
  news2:
    audio = dataset/demo_audio_and_morpheus_bs_cache/news2.wav
    sample = chinese_demo_news2_bounded_geo_aux_wide_s19_s17s18_comp_v1
    rows = 463
    transition_rows = 21
    clipped_rows = 0
    frozen_changed = {}
    S17 = 70..108
    S18 = 62..95
    S19 = 170..205
    final_neutral = sent
  story:
    audio = dataset/demo_audio_and_morpheus_bs_cache/story.wav
    sample = chinese_demo_story_bounded_geo_aux_wide_s19_s17s18_comp_v1
    rows = 376
    transition_rows = 19
    clipped_rows = 0
    frozen_changed = {}
    S17 = 70..108
    S18 = 62..95
    S19 = 170..205
    final_neutral = sent
  qa:
    audio = dataset/demo_audio_and_morpheus_bs_cache/qa.wav
    sample = chinese_demo_qa_bounded_geo_aux_wide_s19_s17s18_comp_v1
    rows = 578
    transition_rows = 26
    clipped_rows = 0
    frozen_changed = {}
    S17 = 70..108
    S18 = 62..95
    S19 = 170..205
    final_neutral = sent
```

## Runtime 电机方向修正（2026-06-28）

实机排查确认：嘴巴不张开不是串口问题，而是当前 geo_aux MLP 输出的 S19 delta 多为正数；但新硬件 S19 配置是：

```text
S19 soft_min=170, neutral=205, soft_max=205
张嘴方向 = command 从 205 往 170 下降
```

因此 S19 正 delta 会被夹在 205，物理上等于不动。

当时在 runtime 中增加过排查开关：

```text
file = mapping_model/morpheus_adapter_pseudo_inverse/runtime_lower_inverse.py

调试参数：
  --jaw-s19-compensation
  --limit-direction-correction = false
  --primary-negative-direction-correction = false
```

当前统一定义：

```text
motor_delta > 0  => command 大于 neutral，往 soft_max 方向走
motor_delta = 0  => command 等于 neutral
motor_delta < 0  => command 小于 neutral，往 soft_min 方向走
```

runtime 规则：

```text
1. S11-S19 都保留 MLP 原始物理 motor_delta，不做符号反转。
2. 当前 bounded 重训后，--jaw-s19-compensation 默认关闭，只作为可选诊断 fallback。
3. sign-invert 版本已废弃，不再作为默认实机版本。
4. 默认只保留 feasible_motor_clamp，夹掉无效侧小噪声，不做 * -1。
```

本地验证：

```text
历史调试样例 = happy_geo_aux_wide_physical_s19jaw_fix
status = ok
rows = 252
transition_rows = 10
clipped_rows = 0
frozen_changed = {}
S19 range = 172..205
limit_direction_correction = false

历史调试样例 = chinese_qa2_long_physical_s19jaw_fix
status = ok
rows = 663
transition_rows = 24
clipped_rows = 0
frozen_changed = {}
S19 range = 196..205
limit_direction_correction = false
```

后续重训建议：

```text
后续若继续重训，必须保持 label_motor_delta 是物理电机坐标。
不要把 BS 语义方向混进 motor_delta 标签定义，也不要 runtime 统一反相。
当前 bounded label 已保持物理方向；如果 S19 仍弱，应在伪标签生成/损失权重里加强 jawOpen->S19，而不是恢复 runtime sign-invert。
```

## Runtime 方向问题进一步定位（2026-06-28）

用户观察：`physical_s19jaw_fix` 实机效果反而不如之前 `sign_invert_fix` 版本。

进一步诊断结论：

```text
问题根因不是串口/播放脚本，而是当前 pseudo label/逆向 MLP 已被不可达电机方向污染。

motor_delta 物理定义仍然正确：
  + = command 往 soft_max 方向
  - = command 往 soft_min 方向

但部分 lower 电机在当前 limits_manual 下是单边可动：
  S11 [-1, 0]
  S12 [0, 1]
  S13 [-1, 1]
  S14 [-1, 1]
  S15 [-1, 1]
  S16 [-1, 0]
  S17 [0, 1]
  S18 [0, 1]
  S19 [-1, 0]

当前 MLP 在这些单边通道上大量输出无效方向。
无效方向会在 denormalize/clip 时回到 neutral，所以实机看起来弱或不动。
```

已记录完整诊断：

```text
mapping_model/morpheus_adapter_pseudo_inverse/DIRECTION_DIAGNOSIS_20260628.md
```

关键证据：

```text
当前 geo_aux/wide physical runtime 原始 MLP 输出无效方向比例：

happy:
  S11 32.5%, S12 53.8%, S16 72.6%, S17 53.8%, S18 93.2%, S19 98.3%

chinese_qa2_long:
  S11 75.5%, S12 23.1%, S16 53.8%, S17 36.3%, S18 32.1%, S19 95.8%

ted1:
  S11 63.1%, S12 9.0%, S16 52.4%, S17 16.2%, S18 62.2%, S19 77.0%
```

解释：

```text
之前 sign-invert 看起来更好，是因为它把一部分无效方向的输出偶然翻到了可动物理方向。
这属于临时视觉补偿，不是正确标签定义。

正确修法：
  1. 生成 pseudo motor label 时必须按 limits_manual 约束每个电机的可行 delta 范围。
  2. 重新生成 pseudo dataset。
  3. 用 corrected pseudo dataset 重训 inverse MLP。
  4. runtime 只保留 invalid-side audit/clamp；不要长期依赖统一 sign-invert。

短期若还要继续看效果：
  可以做 one-sided fold fallback：
    S11/S16/S19 -> -abs(raw)
    S12/S17/S18 -> +abs(raw)
    S13/S14/S15 保持双向
  这只适合当前坏标签模型的演示，不应作为最终方案。
```

## Pseudo Lower Label 重生成：物理可行方向约束版（2026-06-28）

已完成按 `limits_manual.json` 物理可行方向重生成 lower pseudo labels，并覆盖本地正式路径：

```text
dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/
```

执行位置：

```text
host = Slai_Lab_4090
remote_root = /home/hailab/yaorui/mapping_training
env = yaorui_mapping_training
device = cuda
```

远端处理：

```text
1. 同步本地修正后的 pseudo generation 脚本、limits_manual.json、config.py。
2. 同步缺失的 dataset/morpheus_audio_to_raw_blendshape_targets 到 4090。
3. 安装 soundfile，确保 audio-energy gate 生效。
4. 先生成 smoke 数据集并审计通过。
5. 正式生成到 remote:
   dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628_bounded_tmp
6. 远端 bounds audit + label semantics audit 通过后：
   old remote pseudo_lower_v1 -> pseudo_lower_v1_unbounded_backup_20260628
   pseudo_lower_v1_bounded_tmp -> pseudo_lower_v1
7. rsync 拉回本地覆盖：
   dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/
```

新增/修改脚本：

```text
mapping_model/morpheus_adapter_pseudo_inverse/generate_pseudo_micro_dataset.py
mapping_model/morpheus_adapter_pseudo_inverse/generate_temporal_pseudo_dataset.py
mapping_model/morpheus_adapter_pseudo_inverse/audit_pseudo_motor_bounds.py
mapping_model/morpheus_adapter_pseudo_inverse/diagnose_pseudo_label_semantics.py
```

核心修正：

```text
旧逻辑：
  motor = motor_limit * tanh(z)
  等价于所有电机都按 [-1, 1] 双向搜索。

新逻辑：
  直接优化 motor_delta 参数。
  每一步 Adam 后投影/clamp 到每个通道的真实物理可行 delta 区间。

可行区间：
  S11 [-1, 0]
  S12 [0, 1]
  S13 [-1, 1]
  S14 [-1, 1]
  S15 [-1, 1]
  S16 [-1, 0]
  S17 [0, 1]
  S18 [0, 1]
  S19 [-1, 0]
```

正式生成参数保持旧 pseudo_lower_v1 一致，唯一关键变化是加入 feasible motor bounds：

```text
dataset_name = pseudo_lower_temporal_v1_bounded
source_clips = 651
label versions = 2
total npz files = 1302
frames = 139918
target_gain = 0.70
steps = 300
lr = 0.04
motor_l2 = 0.003
velocity_weight = 0.04
motor_limit = 1.0
saturation_l2 = 0.002
saturation_start = 0.95
saturation_run_l2 = 0.50
audio gate = max(1e-4, 0.03 * clip_energy_p95)
```

本地覆盖后最终审计：

```text
audit = dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/bounds_audit_local.json
report = dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/bounds_audit_local.html

files = 1302
frames = 139918
values = 1259262
invalid_count = 0
invalid_ratio = 0.0
```

语义诊断：

```text
semantic report = dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/label_semantics_local.html
semantic json = dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/label_semantics_local.json

S19 label range = [-1, 0]
bs_all_lower_base jawOpen -> S19:
  corr = -0.2025
  coef = -0.2800

bs_all_geo_aux_lower_base jawOpen -> S19:
  corr = -0.0480
  coef = -0.0526
```

重要注意：

```text
1. 新数据解决的是“物理无效方向 label 污染”问题。
2. 它不保证 forward model 的语义分配完全理想；例如 jawOpen 仍可能更多分配到嘴角/嘴唇相关通道。
3. 已基于这个 bounded pseudo_lower_v1 在 4090 重新训练 inverse MLP，并拉回覆盖 `remote_4090_pseudo_lower_v1`。
4. 当前 runtime 默认关闭 sign-invert/fold，也关闭 S19 jawOpen 手工补偿；只保留 invalid-side audit/clamp 防线。
5. no_special 验证能跑通但 S19 仍偏弱：happy 200..205, ted1 194..205, angry1 203..205。
```

## Upper Geo-Aux Inverse 训练完成（2026-06-29）

完整记录见：

```text
project_memory/UPPER_GEO_AUX_INVERSE_TRAINING_20260629.md
```

本轮保持 lower 当前版本不动，只新增 upper 的 landmark+bs 教师版伪数据和逆模型：

```text
teacher = bs_all_geo_aux/upper/base
dataset = dataset/pseudo_motor_sequence_trainsets/pseudo_upper_geo_aux_v1/
label version = bs_all_geo_aux_upper_base
inverse input_dim = 19 upper BS
inverse output_dim = 10 motors
motor_channels = S1-S10
clips = 651
frames = 69959
```

伪标签审计：

```text
bounds audit = dataset/pseudo_motor_sequence_trainsets/pseudo_upper_geo_aux_v1/bounds_audit_local.html
invalid_count = 0
invalid_ratio = 0.0
recon_abs_mean.mean = 0.037148
recon_abs_p95.mean = 0.148806
global motor >=0.98 ratio = 0.064711
max run >=0.98 = 17 frames
```

训练结果：

```text
base checkpoint:
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/remote_4090_pseudo_upper_geo_aux_v1/bs_all_geo_aux_upper_base/base/checkpoint.pt
best_epoch = 357
test_mae = 0.048797
test_mae_p95 = 0.212902

wide checkpoint:
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/remote_4090_pseudo_upper_geo_aux_v1/bs_all_geo_aux_upper_base/wide/checkpoint.pt
best_epoch = 209
test_mae = 0.047387
test_mae_p95 = 0.207644
```

关键注意：

```text
1. 当前建议优先试 wide，base 保留为对照。
2. upper runtime 必须启用 physical feasible clamp；raw MLP prediction 仍有约 8-9% 小幅无效方向漂移。
3. checkpoint 加载时必须按 run_config.dropout=0.03 构建模型；eval 模式下 dropout 不随机生效。
4. S7/S8 仍在 limits_manual.json 标记 calibrated=false；本轮按完整 S1-S10 训练，后续硬件不可用时再训练 drop S7,S8 版本。
5. upper 伪标签贴边较多，若实机过激，下一版优先重新生成 upper pseudo dataset，降低 target_gain 到 0.55-0.60 或增强 saturation penalty。
```

## Full-Face Upper+Lower 实机测试（2026-06-29）

新增 full-face runtime：

```text
mapping_model/morpheus_adapter_pseudo_inverse/runtime_full_inverse.py
```

本次测试：

```text
audio = dataset/source_audio_chinese_public_mscene_samples/MSceneSpeech_public_samples/audio/demo/news2.wav
morpheus_bs = dataset/demo_audio_and_morpheus_bs_cache/morpheus_bs_raw/demo/news2.npy
output = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_full_inverse/news2_full_upper_lower_morpheus_blink_v1/
csv = commands_timeline_full_geo_aux.csv
summary = runtime_full_inverse_summary.json
```

模型组合：

```text
upper = remote_4090_pseudo_upper_geo_aux_v1 / bs_all_geo_aux_upper_base / wide
lower = remote_4090_pseudo_lower_v1 / bs_all_geo_aux_lower_base / wide
```

runtime 参数：

```text
upper_target_gain = 0.70
lower_target_gain = 0.70
feasible_motor_clamp = true
morpheus_blink = true
morpheus_blink_seed = 20260629
jaw_s19_compensation = true
jaw_s19_gain = 2.0
lower_lip_open_compensation = true
s17_open_gain = 1.05
s18_open_gain = 1.15
motor_smooth_sec = 0.08
post_smooth_sec = 0.04
max_step_delta = 6
output_fps = 50
```

本地/远端安全检查：

```text
rows = 498
transition_rows = 56
clipped_rows = 0
frozen_changed = {}
audio_offset_sec = 0.483
audio_start_row = 26/498
```

命令范围：

```text
S1 90..139
S2 54..90
S3 90..135
S4 60..90
S5 91..116
S6 70..107
S7 69..90
S8 85..86
S9 57..74
S10 86..111
S11 87..92
S12 83..115
S13 66..91
S14 92..106
S15 96..111
S16 88..110
S17 70..108
S18 62..95
S19 170..205
```

Morpheus blink：

```text
events = 2
start_frames = 19, 175
eyeBlink max = 0.9559
```

Windows 实机：

```text
host = slai_lab_workcomputer
serial = COM5
remote csv/audio path = C:\Users\sshuser\mapping\mapping_model\morpheus_adapter_pseudo_inverse\reports\runtime_full_inverse\news2_full_upper_lower_morpheus_blink_v1\
status = sent ok, final neutral sent
```

## Full-Face Runtime 眼部锁定实机测试（2026-06-29）

目的：隔离上半脸模型里眼球/眼皮通道对观感的影响。使用同一条 full-face 链路，但关闭 Morpheus blink，并在最终 CSV 中把眼球/眼皮通道锁定到 manual neutral。

测试输入：

```text
audio = dataset/source_audio_chinese_public_mscene_samples/MSceneSpeech_public_samples/audio/demo/qa.wav
raw_bs = dataset/demo_audio_and_morpheus_bs_cache/morpheus_bs_raw/demo/qa.npy
local output = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_full_inverse/qa_full_upper_lower_eye_locked_v1/
remote output = C:\Users\sshuser\mapping\mapping_model\morpheus_adapter_pseudo_inverse\reports\runtime_full_inverse\qa_full_upper_lower_eye_locked_v1\
```

锁定通道：

```text
S5  = 105  # left eyeball
S6  = 80   # left eyeball
S7  = 85   # right eyeball
S8  = 85   # right eyeball
S9  = 65   # right eyelid
S10 = 102  # left eyelid
```

本地和 Windows dry-run 均通过：

```text
rows = 585
transition_rows = 33
clipped_rows = 0
frozen_changed = {}
audio_offset_sec = 0.482
audio_start_row = 26/585
```

锁定后通道范围：

```text
S1 90..119
S2 60..90
S3 90..135
S4 60..90
S5 105..105
S6 80..80
S7 85..85
S8 85..85
S9 65..65
S10 102..102
S11 89..92
S12 83..115
S13 66..91
S14 90..106
S15 97..111
S16 88..110
S17 70..108
S18 62..95
S19 170..205
S20 137..137
S21 178..178
```

Windows 实机：

```text
host = slai_lab_workcomputer
serial = COM5
status = sent ok, final neutral sent
```

## 项目结构清理与 demo 重建（2026-06-29）

完整记录：

```text
project_memory/CLEAN_PROJECT_STRUCTURE_20260629.md
```

当前决策：

```text
upper mapping 放弃
full/all-face mapping 放弃
项目拆成 lower mapping 和微表情策略两块
```

当前有效入口：

```text
lower mapping = mapping_model/lower_mapping/
微表情策略 = mapping_model/微表情策略/
demo = demo/demo.py
structure doc = PROJECT_STRUCTURE.md
```

Demo 当前整理状态：

```text
demo/ 已做成自包含运行包，不再包含 dataset_capture/ 数据采集代码。
demo/runtime_core/ 只保留舵机限位和串口协议。
demo/morpheus_runtime/ 是 Morpheus 最小推理代码，用于 audio -> raw 52D BS，不是训练模块。
demo/sample_audio/qa.wav 和 demo/sample_audio/news2.wav 可直接用于验证。
```

Demo 舵机方向约定：

```text
demo/runtime_core/hardware_config.py 的 ServoSpec 已结构化记录舵机方向：
decrease_effect / increase_effect / soft_min_effect / soft_max_effect / direction_status。

这些字段描述的是舵机数值变小/变大的物理方向，不是 blendshape delta 的正负方向。
关键例子：
S9 数值变大 = 右眼皮睁开，变小 = 右眼皮闭合。
S10 数值变小 = 左眼皮睁开，变大 = 左眼皮闭合。
S19 数值变小 = 张嘴，变大 = 闭嘴/回中性。
```

Demo 链路：

```text
audio wav
-> Morpheus raw 52D BS, no Morpheus post-processing/random blink
-> lower inverse MLP
-> micro-expression overlay
-> S1-S21 CSV
-> dry-run / serial send
```

已删除旧目录：

```text
mapping_model/direct_inverse/
mapping_model/forward_inverse_model/
mapping_model/morpheus_adapter_pseudo_inverse/
mapping_model/new_hw_bs_landmark_hybrid/
dataset/pseudo_motor_sequence_trainsets/pseudo_upper_geo_aux_v1/
upper/brows/eyeballs/eyelids prepared datasets
```

验证：

```text
py_compile passed
demo full audio -> Morpheus -> lower -> micro-expression -> CSV passed
demo dry-run playback passed
rows = 574
clipped_rows = 0
frozen_changed = {}
audio_offset_sec = 0.500
```

Windows demo 环境（2026-06-29）：

```text
host = slai_lab_workcomputer
project = C:\Users\sshuser\mapping
demo dir = C:\Users\sshuser\mapping\demo
demo zip = C:\Users\sshuser\mapping\demo.zip
conda env = demo
python = C:\ProgramData\miniconda3\envs\demo\python.exe
installed = torch cpu, numpy, scipy, soundfile, tqdm, transformers==4.26.0, pyserial
Morpheus HF cache = C:\Users\sshuser\mapping\Morpheus-Software\.hf_cache
```

Windows 验证：

```text
demo env import passed
news2.wav generate-only passed
rows = 462
clipped_rows = 0
frozen_changed = {}

news2.wav dry-run passed
transition_rows = 20
audio_offset_sec = 0.500
final_neutral = true
```

Windows 运行 demo 必须使用：

```bat
cd /d C:\Users\sshuser\mapping
C:\ProgramData\miniconda3\envs\demo\python.exe demo\demo.py --audio-wav demo\sample_audio\news2.wav --serial --port COM5 --device cpu
```

## Lower Mouth Model Optimization（2026-06-29）

完整记录：

```text
mapping_model/lower_mapping/MOUTH_MODEL_OPTIMIZATION_20260629.md
```

诊断结论：

```text
旧模型 jawOpen target -> raw MLP S19 corr = -0.086
伪标签 jawOpen -> S19 corr = -0.048
问题是 pseudo label 监督太弱，不是训练轮数不足。
```

新增训练能力：

```text
mapping_model/lower_mapping/training/train_mlp_inverse.py 支持 mouth-label-repair：
--mouth-label-repair jaw_lip_open
--mouth-repair-s19-gain
--mouth-repair-s17-gain
--mouth-repair-s18-gain
--channel-loss-weights
```

当前推荐候选：

```text
mapping_model/lower_mapping/models/bs_all_geo_aux_lower_wide_mouth_repair_strong/checkpoint.pt
```

候选训练参数：

```text
arch = wide
epochs = 500, early stop at best_epoch=296
mouth_repair_s19_gain = 2.00
mouth_repair_s17_gain = 1.05
mouth_repair_s18_gain = 1.15
channel_loss_weights = S19=3.0,S17=2.0,S18=2.0
bound_penalty = 0.5
test_mae = 0.029043
test_mae_p95 = 0.106322
```

news2 本地验证：

```text
strong 新模型，无 runtime jaw/lip 补偿：
S17 range = 70..107
S18 range = 62..95
S19 range = 170..205
jawOpen target -> raw MLP S19 corr = -0.953
jawOpen target -> smoothed S19 corr = -0.954
dry-run passed, clipped=0, frozen={}
```

历史实机测试建议，已过期：

```text
strong checkpoint 已归档到 model_archive/lower_inverse_legacy_20260630/v2_strong/。
当前 demo 不再使用 demo/models/lower_inverse/checkpoint.pt。
当前正式模型是 demo/models/lower_inverse_v3/checkpoint.pt。
```
