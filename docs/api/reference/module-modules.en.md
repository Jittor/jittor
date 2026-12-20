# jittor.Module.modules

`jittor.Module.modules() -> List`

<!-- implementation -->

Collect this module and its descendants. Filter by type to count distinct Dropout layers or inspect the training mode of each normalization layer.

## Parameters

No arguments.

## Return value and traversal order

Returns a Python list starting with the receiver itself. The default traversal is depth first, visiting each parent before its subtrees. A module object registered through several attributes appears only once. Calling this method on a leaf gives a list containing just that leaf.

| What to inspect | Call |
|---|---|
| Immediate children only | `model.children()` |
| All modules and their paths, including the root | [model.named_modules()](module-named-modules.en.md) |
| Parameter tensors for an optimizer | [model.parameters()](module-parameters.en.md) |

The list reflects the registered structure. Layers inside an ordinary Python list are not registered automatically. Use `jt.nn.ModuleList` or `jt.nn.Sequential` to hold a collection of layers. Traversal order can differ from forward execution order, and one layer may execute several times.

## Example

Two paths reference one scaling layer. The traversal counts it once even when computation calls it twice. A second scaling layer sits inside a child module.

```python
import jittor as jt

jt.flags.use_cuda = 0

class Scale(jt.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def execute(self, x):
        return x * self.factor

model = jt.Module()
model.first = Scale(2.)
model.again = model.first
model.block = jt.Module()
model.block.last = Scale(3.)
layers = model.modules()
assert layers[0] is model and len(layers) == 4
assert len(model.children()) == 2
assert [layer.factor for layer in layers if isinstance(layer, Scale)] == [2., 3.]
x = model.first(jt.array([1., 2.]))
out = model.block.last(model.again(x)).sync()
assert out.location() == "cpu" and out.tolist() == [12., 24.]
```
