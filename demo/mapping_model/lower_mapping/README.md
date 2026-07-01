# Lower Mapping Runtime Utilities

这个目录保留当前 demo 仍需要的通用 lower-face 运行工具：

- `adapter.py`：Morpheus BS 到 robot BS target 的 adapter。
- `blendshape_names.py`：Morpheus 52D BS 名称顺序。
- `runtime.py`：旧 lower runtime 中仍复用的通用舵机转换、平滑、CSV 工具。
- `serial_player.py`：播放音频并按 timeline 发送串口。

当前正式逆向模型不在这里，而在：

```text
demo/models/lower_inverse_v3/
```

当前正式入口是：

```text
demo/demo.py
```
