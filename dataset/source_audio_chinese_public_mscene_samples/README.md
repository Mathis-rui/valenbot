# Chinese Audio

本目录保存从公开网页下载的中文表达性/对话场景音频样例。

当前来源：

```text
MSceneSpeech_public_samples/
```

## MSceneSpeech Public Samples

来源页面：

```text
https://speechai-demo.github.io/MSceneSpeech/
```

选择规则：

```text
包含:
  /demo/
  /infer_fix_decoder/
  /zero_shot_esd/

排除:
  /english_demo/
  /音色实验/
```

当前数量：

```text
53 个 wav
总时长约 412.73 秒
```

分组：

```text
dataset_demo_scene: 8 个，约 66.08 秒
dialogue_scene_prosody_transfer: 31 个，约 281.90 秒
zero_shot_esd_emotional_style: 14 个，约 64.76 秒
```

用途：

```text
用于后续 Morpheus BS 输出尺度统计、adapter deadzone / morpheus_high 分析、以及伪数据链路测试。
```

当前这些音频还没有过 Morpheus 生成 BS。

