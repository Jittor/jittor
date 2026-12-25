# jittor.enable_grad

`class jittor.enable_grad(**jt_flags)`

<!-- implementation -->

在外层关闭梯度记录的情况下，为作用域内的新计算重新启用求导。常见用途是推理时临时计算某个分数对输入的梯度，用来分析模型对输入变化的敏感性。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `**jt_flags` | 运行时关键字参数 | 无额外选项 | 可选的局部运行时设置。该上下文在执行期间将 `no_grad` 设为 0。 |

## 返回值和使用条件

返回上下文管理器，退出时恢复外层设置。重新开启求导不会重建之前跳过的计算，也不会解冻已调用 `stop_grad()` 的参数。若输入本身不再跟踪梯度，需要先决定是否用 [start_grad](var-start-grad.md) 从当前值重新开始求导。

## 示例：只对中间一步求导

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([-2., 3.])
with jt.no_grad():
    preview = x * x
    with jt.enable_grad():
        score = (x * x).sum()
        dx = jt.grad(score, x)
    summary = x + 1

assert preview.is_stop_grad() and summary.is_stop_grad()
assert dx.tolist() == [-4., 6.]
assert not (x + 1).is_stop_grad()
print(dx.tolist())
```

必须把 `x * x` 放到内层重新计算。只对外面的 `preview` 求和无法恢复它到 x 的梯度路径。两侧的计算都不跟踪梯度，而整个 [no_grad](no-grad.md) 作用域结束后又能正常记录。
