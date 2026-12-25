# Working with Vars and operators

A Jittor tensor is a `Var`. In this tutorial you will build a matrix, add a different offset to each column, and find the maximum in each row. Along the way you will see which operations describe a computation and which ones ask for its values. You need NumPy and a working [Jittor installation](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html). All examples run on CPU with generated data.

<!-- cell:1 -->

## Choose the values and their representation

Use `jt.array` when you already have the values. Use a constructor such as `zeros`, `ones`, `randn`, `arange`, or `full` when you know how to generate them. The shape `(2, 3)` means two rows of three elements each.

<!-- cell:2 -->

Printing a whole Var displays its values, which can trigger computation. If you want to check what you constructed, its shape and dtype often answer your question without fetching the data.

<!-- cell:3 -->

With the default conversion settings, Python integers and floating-point values typically become `int32` and `float32`. Even a NumPy array with a 64-bit dtype can be narrowed on entry. When precision matters, specify `dtype="float64"` or `dtype="int64"` **at construction**. Casting an existing Var changes the type used for subsequent work. It cannot recover digits lost when the original values entered Jittor.

<!-- cell:4 -->

For a two-by-three matrix, `len(v)` is 2 and `v.numel()` is 6. Selecting a row leaves its three columns. Selecting column 1 across all rows leaves two entries. Use `tuple(v.shape)` when comparing the shape with a Python tuple.

## Ask for a result

<!-- cell:5 -->

The two timings cover different work. The first records the expression for a sum. The second asks for a NumPy result, so Python waits until that result is available. The cell prepares the large input first to keep input generation outside the timed sections. The first use of a kernel can also incur compilation time. To wait for a particular result without converting it to NumPy, call its `sync()` method. Use `jt.sync_all(True)` when you need to wait for outstanding device work at a timing boundary.

## Apply and combine operators

<!-- cell:6 -->

Elementwise addition pairs entries at corresponding positions, giving `[5, 7, 9]`. Once you have the sum, you can pass it into another operator directly.

<!-- cell:7 -->

Several operators have both a function and a method form. For example, `c.add(a)` and `jt.add(c, a)` compute the same sum. A reduction such as `c.max()` examines multiple entries and returns the largest.

<!-- cell:8 -->

The identity check shows which of these public names refer to the same low-level operator. More operations are available through the top-level `jt` namespace.

<!-- cell:9 -->

For matrix multiplication, read the shapes from left to right. Each row of the first matrix contributes a dot product with each column of the second. The two inner dimensions must agree.

<!-- cell:10 -->

## Fit shapes together

<!-- cell:11 -->

Reshaping preserves all six entries. In `reshape(-1, 2)` Jittor infers three rows. A `None` index inserts a length-one axis at its position, so `w[None]` is a row and `w[:, None]` is a column. Transposing a matrix exchanges its row and column axes.

<!-- cell:12 -->

Broadcasting compares shapes starting at the trailing axis. Matching lengths align, and a length of one can expand to match its partner. Adding a length-three vector to this matrix applies one offset per column. Multiplying by a `(2, 1)` column applies one scale per row. When a calculation unexpectedly produces a square matrix, check for a `(B, 1)` column paired with a `(B,)` vector.

## Select entries and summarize them

<!-- cell:13 -->

The slice includes positions 1 through 3. The mask tests values instead of positions and selects 3 and 4. Its output length depends on the data. To choose a replacement value at every position and retain the original layout, use the three-argument form of `jt.where`.

<!-- cell:14 -->

Read a reduction axis as the axis you travel along. Summing axis 0 adds each column down the two rows, giving `[3, 5, 7]`. Summing axis 1 gives one total per row. With `keepdims=True` those totals form a `(2, 1)` column, ready for broadcasting against the original matrix.

<!-- cell:15 -->

Native `argmax` takes a dimension and returns a pair, indices first and values second. Both row maxima lie at column index 2, but their values are 2 and 5. Unpack the pair before using the indices for indexing.

## Replace the contents of a Var

<!-- cell:16 -->

Both examples change the value visible through the existing Var. This matters for model parameters that other objects already reference. `update` is designed for recurring updates to parameters or global state. With differentiable expressions, decide which history should contribute to the next gradient before choosing an assignment operation.

**Try it.** Create a two-by-three matrix from `arange(6)`, add offsets `[10, 0, -10]`, and find the winning column in each row. Predict the indices before requesting the values. Continue with [Device placement](device_placement.en.md) to inspect tensor storage, or [Defining and training a model](example.en.md) to use these operations in a training loop.
