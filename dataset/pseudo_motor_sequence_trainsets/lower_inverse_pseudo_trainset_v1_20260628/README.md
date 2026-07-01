# pseudo_lower_temporal_v1_bounded

正式 lower 时序伪逆向数据集。数据按 `forward_model_id` 拆成两个 label 版本目录。

`manifest_all.jsonl` 是总索引；每个模型子目录下有自己的 `manifest.jsonl`、`clips/` 和 `optimization_curves/`。

训练逆向模型时，默认输入 `model_input_bs_delta`，标签 `label_motor_delta`。
如果不做多教师融合，不要把不同 `forward_model_id` 的同一 clip 当成完全独立且等价的标签盲目混训。
