# Inverse Dataset Staging

本目录当前保存 Morpheus 现有音频生成出的 raw blendshape 数据。

## 内容

```text
source_audio/
  Morpheus-Software/audio 中的现有音频副本

morpheus_bs_raw/
  每条音频对应的 Morpheus raw 52D blendshape npy

manifest_raw.json
  音频路径、npy 路径、shape、生成参数
```

当前已生成 11 条：

```text
angry1, angry2, disgust, fearful, happy, malaya, sad,
ted1, ted1_chunk0, ted1_chunk1, ted2
```

## 重要说明

这里生成的是 raw Morpheus BS：

```text
post_processing = false
```

也就是说没有使用 Morpheus demo 里的随机眨眼和 Savitzky-Golay 平滑。
当前生成脚本也是 raw-only，不再提供后处理参数，避免后续误生成带随机眨眼/平滑的数据。

原因：

- 后续要用这些数据分析 Morpheus 输出尺度。
- 随机眨眼会污染 upper 通道统计。
- 眨眼和微表情应在后续策略层单独加入。

当前还没有生成 motor，也没有做正向模型反推。
