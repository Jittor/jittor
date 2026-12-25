# jittor.Module.named_modules

`jittor.Module.named_modules()`

<!-- implementation -->

List module paths with their corresponding objects. Use `dict(model.named_modules())` to look up a layer by path before inspecting its configuration or changing its mode.

## Parameters

No arguments.

## Return value and paths

Returns a list of `(name, module)` pairs. The first pair is `('', model)`, where the empty string denotes the receiver itself. Ordinary child paths use attribute names separated by dots. Layers added by position to `jt.nn.Sequential` typically use indices such as `'0'` and `'1'`. Calling this method on a child makes paths relative to that child.

The native implementation lists modules by path. If two attributes point to one child, both paths can appear with the same object. Use [modules](module-modules.en.md) to process each distinct object once for initialization or counting.

Module and parameter paths end at different objects. For example, `encoder.proj` identifies a layer and `encoder.proj.weight` identifies its weight, which can be inspected with [named_parameters](module-named-parameters.en.md). Use `named_children()` for the names of immediate children only.

## Example

Look up a shared layer from the root. Check that both paths reference the same object and inspect its output. Then list paths relative to a subtree.

```python
import jittor as jt

jt.flags.use_cuda = 0
model = jt.Module()
model.encoder = jt.Module()
model.encoder.act = jt.nn.ReLU()
model.shared = model.encoder.act
paths = dict(model.named_modules())
assert paths[""] is model
assert paths["encoder.act"] is paths["shared"]
assert set(dict(model.encoder.named_modules())) == {"", "act"}
assert len(paths) == 4 and len(model.modules()) == 3
out = paths["encoder.act"](jt.array([-2., 0., 3.])).sync()
assert out.location() == "cpu" and out.tolist() == [0., 0., 3.]
```
