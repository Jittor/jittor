# 张量在哪个设备上计算

[返回目录](index.md) · [English](device-placement.en.md)

新张量的默认设备由当前设置决定，未指定位置的延迟计算可能随执行环境选择设备。需要固定位置时显式复制并同步。需要把数据交给另一台设备时，使用复制操作的返回值。先在 CPU 上建一个张量，再用第一张可见的 NVIDIA GPU 完成计算。

```python
import jittor as jt

with jt.flag_scope(use_cuda=0):
    x = jt.array([1.0, 2.0]).cpu().sync()
with jt.flag_scope(use_cuda=1):
    y = x.cuda(0)
    z = (y * 3).sync()
    assert str(x.device) == "cpu"
    assert str(z.device).startswith("cuda")
    result = z.cpu()
    assert result.tolist() == [3.0, 6.0]
    print(x.device, y.device, result.device)
```

这里的 0 表示当前进程能看到的第一张卡。启动器可能只让进程看到一部分 GPU。检查 `x.device` 和 `y.device` 比猜测物理编号可靠。

## 遇到设备不一致时

1. 检查模型参数、输入、标签和临时张量的位置，包括循环里新建的常量。
2. 在同一设备上创建参与运算的张量。若要复制，请接住返回值。跨设备操作可能在构图时就报错。
3. 在批次边界移动数据，尽量减少循环内的主机读回。多卡训练见[进程和设备分配](../guides/distributed/distributed-training.md)。

其他加速器有独立的工具链和算子范围，按[平台说明](../guides/hardware/platform-support.md)选择。
