# 微表情策略

上半张脸当前不再走 mapping 模型，采用手写策略：

- `S5-S8` 眼球默认锁定 neutral。
- `S9/S10` 眼皮负责自然 blink、说话轻微睁眼、静音轻微垂眼。
- `S1-S4` 眉毛按情绪模板做小幅度叠加。
- 嘴部 `S11-S19` 不在这里改，由 lower mapping 输出。

支持的情绪模板：

```text
neutral, friendly, happy, concern, sad, angry, surprise
```

这部分是 runtime overlay，不参与训练，也不写入伪数据集。
