# Demo Model Assets

这个目录保存 demo 运行所需的全部模型资产。

```text
lower_inverse_v3/
```

当前选定的 lower-mouth 逆向模型：

- `checkpoint.pt`
- `adapter_config.json`

```text
morpheus/
```

Morpheus 音频到 raw blendshape 的权重：

- `model.pth`

`model.pth` 单文件超过 GitHub LFS 2GB 限制，不随 git 提交。协作者需要从共享盘、NAS、Release、网盘或其它模型仓库单独下载，然后放到 `demo/models/morpheus/model.pth`。

```text
huggingface/
```

Morpheus 推理依赖的两个本地 HuggingFace 模型：

- `jonatasgrosman_wav2vec2-large-xlsr-53-english/`
- `r-f_wav2vec-english-speech-emotion-recognition/`

`demo/morpheus_runtime/a2fmodel.py` 会优先读取这里的本地模型；只有目录缺失时才回退到 HuggingFace cache/repo。
