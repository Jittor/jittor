---
jupytext:
  formats: md:myst,ipynb
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.3
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 用余弦相似度检索向量，再分块核对结果

模型把图片或文本编码成向量后，怎样为每条查询找出最相似的两个条目？先用五个二维方向做一个能手算的例子。再让数据库分块参与计算，检查每次返回的都是数据库中的原编号。全程使用 CPU 和本地生成的数据。

## 一行表示一个条目

数据库有五条记录，查询有三条。每行两个数表示向东和向北的分量。行号就是数据库编号，`names` 把编号翻译成方向名称。特意让向量的长度不同，检索时只看方向。

```{code-cell} ipython3
import numpy as np
import jittor as jt
from jittor.nn import functional as F

jt.flags.use_cuda = 0
names = ["east", "north", "northeast", "west", "south"]
catalog = np.array([[2, 0], [0, 3], [1, 1], [-1, 0], [0, -4]], dtype=np.float32)
requests = np.array([[4, 1], [-1, 5], [1, -3]], dtype=np.float32)
assert len(names) == len(catalog)
assert np.all(np.linalg.norm(catalog, axis=1) > 0)
assert np.all(np.linalg.norm(requests, axis=1) > 0)
print(catalog.shape, requests.shape)
```

零向量没有方向。本例提前拒绝零向量，真实系统可以在入库前过滤，或为无有效特征的输入返回空结果。若过滤改变了行号，记得另外保存原编号。

## 把余弦相似度变成一次矩阵乘法

每行除以自身的欧氏长度。两个单位向量的点积就是它们的余弦相似度。查询矩阵 `(3, 2)` 左乘转置后的数据库 `(2, 5)`，得到分数矩阵 `(3, 5)`。第 i 行第 j 列表示第 i 个查询与数据库第 j 项的相似度。

```{code-cell} ipython3
items = F.normalize(jt.array(catalog), dim=1)
queries = F.normalize(jt.array(requests), dim=1)
scores = jt.matmul(queries, items.transpose(0, 1))
assert tuple(scores.shape) == (3, 5)
unit_items = catalog / np.linalg.norm(catalog, axis=1, keepdims=True)
unit_queries = requests / np.linalg.norm(requests, axis=1, keepdims=True)
reference = unit_queries @ unit_items.T
np.testing.assert_allclose(scores.numpy(), reference, atol=1e-6)
print(scores.numpy().round(3))
```

第一条查询是 `[4, 1]`。它与正东方向的相似度约为 `4 / √17 ≈ 0.970`，与东北方向的相似度约为 `5 / √34 ≈ 0.857`。一行中最大的两个分数应来自这两个方向。

## 沿数据库轴选出前 k 项

`dim=1` 表示对每一行分别排序。`topk` 依次返回分数与索引，两者都是 `(3, 2)`。下面用 NumPy 进行独立的全排序并核对索引到分数的对应关系。

```{code-cell} ipython3
k = 2
values, ids = jt.topk(scores, k, dim=1)
want_ids = np.argsort(-reference, axis=1)[:, :k]
np.testing.assert_array_equal(ids.numpy(), want_ids)
np.testing.assert_allclose(values.numpy(), np.take_along_axis(reference, want_ids, axis=1),
                           atol=1e-6)
print([[names[i] for i in row] for row in ids.tolist()])
```

预计三组结果依次为 east 与 northeast、north 与 northeast、south 与 east。这里每条查询的入选分数都不相同。遇到并列分数时，不同算法可能返回不同的并列项。若应用需要固定顺序，应明确规定次级排序规则。

## 按行取分数，按编号取整条向量

两次取值使用同一个索引矩阵，含义却不同。从分数表取值时，每行需要自己的列号，用 `gather`。从数据库取向量时，每个编号代表一整行，先把编号展成一维，再用 `index_select`，最后还原批次轴和候选轴。

```{code-cell} ipython3
selected_scores = jt.gather(scores, 1, ids)
np.testing.assert_allclose(selected_scores.numpy(), values.numpy(), atol=1e-6)
selected_items = jt.index_select(items, 0, ids.reshape((-1,)))
selected_items = selected_items.reshape((len(requests), k, catalog.shape[1]))
assert tuple(selected_items.shape) == (3, 2, 2)
np.testing.assert_allclose(selected_items.numpy(), unit_items[want_ids], atol=1e-6)
rescored = (queries.unsqueeze(1) * selected_items).sum(dim=-1)
np.testing.assert_allclose(rescored.numpy(), values.numpy(), atol=1e-6)
print(rescored.numpy().round(3))
```

`selected_items` 的三根轴分别表示查询、候选和特征。`queries.unsqueeze(1)` 插入一个长度为 1 的候选轴，因此每条查询可以与自己的两个候选逐项相乘。最后沿特征轴求和，应该能还原前一步的分数。

## 分块检索时保留数据库编号

如果有 B 个查询、N 个条目，完整分数矩阵就有 B × N 个元素。把数据库按行分成宽度最多为 W 的块，每次只算 B × W 个分数，再将局部前 k 项与此前的候选合并。没有入选本块前 k 的条目，已经有至少 k 项不比它差，因此可以排除。

这里会用到两种索引。块内索引要加 `offset` 才是全局编号。合并时第二次 `topk` 返回的是候选表中的位置，要用它从 `candidate_ids` 里取出真正的编号。最后一块可能不足 k 项，两个地方都用 `min` 处理。

```{code-cell} ipython3
def search_in_blocks(q, database, k, width):
    if width <= 0 or not 1 <= k <= database.shape[0]:
        raise ValueError("Expected a positive block size and a valid k")
    best_values, best_ids = None, None
    for offset in range(0, database.shape[0], width):
        block = database[offset:offset + width]
        similarity = q @ block.transpose(0, 1)
        local_values, local_ids = jt.topk(similarity, min(k, block.shape[0]), dim=1)
        local_ids = local_ids + offset
        if best_values is None:
            best_values, best_ids = local_values, local_ids
        else:
            candidates = jt.concat([best_values, local_values], dim=1)
            candidate_ids = jt.concat([best_ids, local_ids], dim=1)
            best_values, positions = jt.topk(candidates, min(k, candidates.shape[1]), dim=1)
            best_ids = jt.gather(candidate_ids, 1, positions)
        best_values.sync()
        best_ids.sync()
    return best_values, best_ids

with jt.no_grad():
    for width in (1, 2, 3, 5):
        found_values, found_ids = search_in_blocks(queries, items, k, width)
        np.testing.assert_array_equal(found_ids.numpy(), want_ids)
        np.testing.assert_allclose(found_values.numpy(), values.numpy(), atol=1e-6)
print("four block sizes agree")
```

每一轮同步当前的分数和编号，避免把多轮计算都推迟到循环末尾。这是为了让每步的计算边界清晰。真实吞吐量还取决于块大小、同步次数和设备。示例保留完整分数矩阵作为对照，实际分块检索无需提前构造它。

## 检查命中率

假设每个查询有一个标注的目标编号。把真实编号变成 `(3, 1)`，与 `(3, 2)` 的检索结果比较，再沿候选轴判断是否至少命中一次。

```{code-cell} ipython3
labels = jt.array([0, 1, 2], dtype="int32")
matches = ids == labels.unsqueeze(1)
hit_rate = matches.any(dim=1).float32().mean().item()
np.testing.assert_allclose(hit_rate, 2 / 3, atol=1e-6)
print(matches.numpy(), round(hit_rate, 3))
```

第一、二条命中，第三条的目标编号 2 没有入选，命中率为 `2/3`。这个指标不区分第一名和第二名。若更关心排在最前面的结果，还应单独看第一名命中率。
