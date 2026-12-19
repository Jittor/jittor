# 查看设备和运行设置

[返回目录](../index.md) · [English](runtime-introspection.en.md)

要区分三个问题：框架能看到哪些设备、创建新张量时使用什么设置、某个张量实际上在哪里。前两个可以用只读的 `jt.introspection` 查询，最后一个看张量的 `device`。

```python
import jittor as jt

inventory = jt.introspection.capabilities.devices("cuda")
if inventory.capability.failed:
    raise RuntimeError(inventory.capability.reason)
print(inventory.count, inventory.devices)
view = jt.introspection.policy
before = view.snapshot()
with jt.runtime.scope(no_grad=not before.runtime["no_grad"]):
    assert view.runtime.no_grad != before.runtime["no_grad"]
assert view.runtime.no_grad == before.runtime["no_grad"]
```

`devices` 返回当前进程可见的逻辑设备。查询失败时查看原因，数量未知与没有设备是两种情况。查询本身不会把当前计算切到 GPU，实际运行请用[安装自检](../../getting-started/installation.md)。

`policy.startup` 包含编译器、缓存等启动设置，`policy.runtime` 反映当前作用域的设置。`snapshot()` 保留查询当时的值。排查问题时可比较进入和退出作用域前后的状态。
