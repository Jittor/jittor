# jittor.nn.Sequential

`class jittor.nn.Sequential(*args)`

<!-- implementation -->

Compose operations into one callable module. `nn.Sequential(a, b, c)(x)` evaluates `c(b(a(x)))` in order. For example, a two-layer perceptron can be written as `nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | module instances, callables, iterables or OrderedDict | optional | Add layers in argument order. Lists, tuples and generators expand into individual layers. A `collections.OrderedDict` preserves custom names. |

## Inputs and output

`model(x)` accepts one object, replaces it with the result of each layer in turn and returns the final result. An empty container returns the input unchanged. The layers determine all shape and type changes. For the perceptron above, `(N, 8)` becomes `(N, 16)`, then `(N, 16)`, then `(N, 2)`. To diagnose a mismatch, compare each layer's output shape with the next layer's input requirements.

If a layer returns a tuple, the next layer receives the whole tuple as one argument. For unpacking arguments, keeping intermediate features for residual addition or choosing branches based on the input, express the data flow in a custom [Module](module.en.md) using `execute`.

## Access, sharing and edits

- Use `model[0]` and `model[-1]` for positional access. Default names are `"0"`, `"1"` and so on. An `OrderedDict` also lets you retrieve layers by custom name. A plain `dict` iterates over its keys and cannot serve as a named mapping here.
- `model[:2]` creates a new container that keeps the names and shares the original layers. Replacing an entry in the slice leaves the original container intact. Changing a shared layer's weights affects both.
- `append(layer)` adds one layer and `extend(layers)` adds several. `insert(i, layer)` rebuilds all names as positional numbers, including previously custom names. This can affect saved parameter names.
- Pass instances such as `nn.ReLU()`. Ordinary functions can run in the forward pass, but parameter traversal only descends into `jt.Module` children. Use a module to hold trainable parameters explicitly if a function would otherwise capture them in a closure.

## Example

Retrieve the projection by name and slice out a network that only applies the projection. In the full network, ReLU replaces negative projection values with zero.

```python
from collections import OrderedDict
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
model = nn.Sequential(OrderedDict([
    ("project", nn.Linear(2, 1, bias=False)),
    ("activate", nn.ReLU()),
]))
prefix = model[:1]
assert prefix[0] is model["project"]
prefix[0].weight.assign(jt.array([[1., -1.]]))
x = jt.array([[1., 4.], [5., 2.]])
raw = prefix(x).sync()
y = model(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [2, 1]
assert raw.tolist() == [[-3.], [3.]]
assert y.tolist() == [[0.], [3.]]
print(raw.tolist(), y.tolist())
```

Expected output

```text
[[-3.0], [3.0]] [[0.0], [3.0]]
```

## Common errors

A direct `None` argument is skipped. A `None` inside a list or added with `append(None)` leaves a placeholder that the forward pass will try to call. Filter out missing layers before assembling the sequence.
