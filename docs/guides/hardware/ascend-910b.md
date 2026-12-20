# 昇腾 910B 单卡训练

[返回目录](../index.md) · [English](ascend-910b.en.md)

部分支持。使用 Linux、昇腾驱动和与 910B 配套的 CANN 9 工具包。ACL 负责在 NPU 上执行算子，HCCL 负责多卡通信。先完成单卡检查，再配置多卡。

## 准备设备

1. 用厂商的 `npu-smi` 确认当前账号能看到分配到的设备，记录芯片型号。容器内也要能访问驱动。
2. 在运行 Python 的终端加载所安装 CANN 的 `set_env.sh`，检查 `atc` 与算子包来自同一套安装。集群已加载环境时跳过此步。
3. 安装 [Jittor 核心包](../../getting-started/installation.md)。多种后端共存时，在导入前用 `JT_BACKEND=acl` 指定后端。`jt.compiler.has_acl` 表示编译时已选中 ACL，`jt.flags.use_acl` 控制加速器执行。

## 检查是否切换到 CPU

先运行下面的诊断。它在没有 ACL 的主机上明确报告缺少后端。在 ACL 主机上它启用设备并检查一组逐元素运算的结果。

```python
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks

if not jt.compiler.has_acl:
    print("ACL unavailable")
else:
    assert jt.get_device_count() > 0, "No visible device"
    jt.flags.use_acl = 1
    with forbid_backend_fallbacks():
        y = jt.ones((2, 3)) + 1
        jt.sync_all(True)
        assert y.location() == "device"
        assert y.sum().item() == 12
        print(y.device)
```

只有预检阶段判定不支持的操作才可能请求回退。`jt.runtime.backend_fallback` 选择 `error` 时会拒绝这类请求。`warn` 和 `allow` 是调试策略，会允许部分工作在 CPU 执行。若模型停在某个算子，先缩小到同样形状和类型的单次调用，再检查这个算子的设备支持。

[310P 推理](ascend-310p.md)需要不同的精度设置。950PR 用户需按本机驱动与 CANN 版本核对所用模型。

## 根据报错定位问题

在 910B3 上先用 `npu-smi info` 核对设备。保留报错中的算子名、返回码、输入形状和类型。用 `backend_fallback=error` 拒绝回退，比较计算前后的 `jt.core.backend_fallback_count()`。即使回退被拒绝，计数也能帮助发现请求。

| 报错或现象 | 下一步 |
| --- | --- |
| `aclnn workspace-size query failed` | 申请临时空间之前查询已失败。先查 CANN 版本和该算子的输入限制。 |
| `ACL workspace allocation failed` | 查看 `workspace requested bytes` 和 `workspace allocator`。减小批量，对比 `before-workspace`、`after-workspace` 和进程退出后的显存。 |
| `ACL operator has no registered launcher` | 该操作缺少已注册的实现。核对包版本和算子名。 |
| `current fused operator input` | 从融合操作的输入向前检查数据类型、形状和设备。 |
| 错误在后续调用才出现 | 临时用 `sync_run=1` 让 `aclrtSynchronizeStream` 更早报告错误，和 `sync_run=0` 对照。定位后恢复默认值。 |
