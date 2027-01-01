"""General tensor algebra operations exposed through :mod:`jittor.nn`."""

import numpy as np

import jittor as jt


# reference: https://github.com/pytorch/pytorch/blob/8ea5b572a63b1acc538a9fc8d3862c73739116e8/torch/functional.py#L1258
def tensordot(a, b, dims=2, out=None):
    if out is not None and not jt.flags.no_grad and (
        getattr(a, "requires_grad", False)
        or getattr(b, "requires_grad", False)
        or getattr(out, "requires_grad", False)
    ):
        raise RuntimeError(
            "tensordot(): functions with out=... arguments don't support automatic "
            "differentiation, but one of the arguments requires grad."
        )
    r"""Returns a contraction of a and b over multiple dimensions.

    :attr:`tensordot` implements a generalized matrix product.

    Args:
      a (Tensor): Left tensor to contract
      b (Tensor): Right tensor to contract
      dims (int or Tuple[List[int], List[int]] or List[List[int]] containing two lists or Tensor): number of dimensions to
         contract or explicit lists of dimensions for :attr:`a` and
         :attr:`b` respectively

    When called with a non-negative integer argument :attr:`dims` = :math:`d`, and
    the number of dimensions of :attr:`a` and :attr:`b` is :math:`m` and :math:`n`,
    respectively, :func:`tensordot` computes

    .. math::
        r_{i_0,...,i_{m-d}, i_d,...,i_n}
          = \\sum_{k_0,...,k_{d-1}} a_{i_0,...,i_{m-d},k_0,...,k_{d-1}} \\times b_{k_0,...,k_{d-1}, i_d,...,i_n}.

    When called with :attr:`dims` of the list form, the given dimensions will be contracted
    in place of the last :math:`d` of :attr:`a` and the first :math:`d` of :math:`b`. The sizes
    in these dimensions must match.

    """
    if isinstance(dims, jt.Var):
        if dims.ndim == 0:
            dims = int(dims.item())
        elif dims.ndim == 2 and int(dims.shape[0]) == 2:
            dims = [[int(v) for v in dims[0].tolist()], [int(v) for v in dims[1].tolist()]]
    if not isinstance(dims, (tuple, list, int)):
        raise RuntimeError(
            "tensordot expects dims to be int or "
            + "Tuple[List[int], List[int]] or "
            + "List[List[int]] containing two lists, but got "
            + f"dims={dims}"
        )

    dims_a, dims_b = [], []

    if isinstance(dims, (tuple, list)):
        dims_a, dims_b = dims
        if isinstance(dims_a, jt.Var):
            dims_a = [int(v) for v in dims_a.reshape((-1,)).tolist()]
        if isinstance(dims_b, jt.Var):
            dims_b = [int(v) for v in dims_b.reshape((-1,)).tolist()]

    if isinstance(dims, (int)):
        if dims < 0:
            raise RuntimeError(f"tensordot expects dims >= 0, but got dims={dims}")
        if dims > min(len(a.shape), len(b.shape)):
            raise RuntimeError(f"tensordot expects dims < ndim_a or ndim_b, but got dims={dims}")
        dims_a = list(range(len(a.shape) - dims, len(a.shape)))
        dims_b = list(range(dims))

    # reference: https://github.com/pytorch/pytorch/blob/8ea5b572a63b1acc538a9fc8d3862c73739116e8/aten/src/ATen/native/Linear.cpp#L769
    def __tensordot_native(input1: jt.Var, input2: jt.Var, dims1, dims2):
        if not isinstance(dims1, (list, tuple)):
            raise RuntimeError(
                "tensordot expects dims1 to be List[Int], but got dims={}".format(dims1)
            )
        if not isinstance(dims2, (list, tuple)):
            raise RuntimeError(
                "tensordot expects dims2 to be List[Int], but got dims={}".format(dims2)
            )
        dims1 = list(dims1)
        dims2 = list(dims2)
        if len(dims1) != len(dims2):
            raise RuntimeError("both dimension lists should have the same length")
        if input1.dtype != input2.dtype:
            raise RuntimeError("both inputs should have the same dtype")
        # The plan is plain list arithmetic over the shapes read once: this
        # runs for every contraction of a tensor network (929 per MPS sweep
        # step), and it used to build two numpy bitmaps and re-read `.shape`
        # per dimension, ~2/3 of a call that launches a single GEMM.
        shape1 = input1.shape
        shape2 = input2.shape
        ndim1, ndim2 = len(shape1), len(shape2)
        t1 = input1
        t2 = input2
        csize = 1
        for i in range(len(dims1)):
            s1 = shape1[dims1[i]]
            s2 = shape2[dims2[i]]
            if s2 == 1:  # broadcasted dimensions can be summed right away
                t1 = t1.sum(dims1[i], keepdims=True)
            elif s1 == 1:
                t2 = t2.sum(dims2[i], keepdims=True)
            else:
                if s1 != s2:
                    raise RuntimeError(
                        "contracted dimensions need to match, but first has size {}, in dim {}, and second has size {}".format(
                            s1, i, s2
                        )
                    )
                csize *= s1
        dims1 = [d + ndim1 if d < 0 else d for d in dims1]
        dims2 = [d + ndim2 if d < 0 else d for d in dims2]

        # p1, p2: input permutations; summing keeps every free dim's size
        free1 = [i for i in range(ndim1) if i not in dims1]
        free2 = [i for i in range(ndim2) if i not in dims2]
        rsizes = [shape1[i] for i in free1] + [shape2[i] for i in free2]
        size1, size2 = 1, 1  #  number of non-contracted elements
        for i in free1:
            size1 *= shape1[i]
        for i in free2:
            size2 *= shape2[i]
        p1 = free1 + dims1
        p2 = dims2 + free2

        # permute and reshape for matrix multiplication
        if p1 != list(range(ndim1)):
            t1 = t1.permute(p1)
        if p2 != list(range(ndim2)):
            t2 = t2.permute(p2)
        t1 = t1.reshape((size1, csize))
        t2 = t2.reshape((csize, size2))
        # multiply and reshape to target size
        return jt.matmul(t1, t2).reshape(rsizes)

    result = __tensordot_native(a, b, dims_a, dims_b)
    if out is not None:
        res_dtype = str(result.dtype).replace("torch.", "")
        out_dtype = str(out.dtype).replace("torch.", "")
        if out_dtype != res_dtype:
            raise RuntimeError(
                f"tensordot: Expected the output tensor to have dtype {result.dtype}, "
                f"but got an output tensor with dtype {out.dtype}"
            )
        res_dev = getattr(result, "device", None)
        out_dev = getattr(out, "device", None)
        if res_dev is not None and out_dev is not None:
            rt = getattr(res_dev, "type", None)
            ot = getattr(out_dev, "type", None)
            if rt is not None and ot is not None:
                same_dev = (str(rt) == str(ot) and (getattr(res_dev, "index", None) or 0) == (getattr(out_dev, "index", None) or 0))
            else:
                same_dev = (str(res_dev) == str(out_dev))
            if not same_dev:
                raise RuntimeError(
                    f"Expected all tensors to be on the same device, but found at least two devices, {res_dev} and {out_dev}!"
                )
        if hasattr(out, "copy_"):
            if tuple(out.shape) != tuple(result.shape):
                if hasattr(out, "resize_"):
                    out.resize_(result.shape)
                else:
                    out.assign(result)
                    return out
            out.copy_(result)
        else:
            out.assign(result)
        return out
    return result


# reference: https://github.com/pytorch/pytorch/blob/5ed3b70d09a4ab2a5be4becfda9dd0d3e3227c39/aten/src/ATen/native/LinearAlgebra.cpp#L3375
def kron(a: jt.Var, b: jt.Var):
    a_dim, b_dim = len(a.shape), len(b.shape)
    max_dim = max(a_dim, b_dim)
    pad_a, pad_b = max_dim - a_dim, max_dim - b_dim
    a_reshape, b_reshape = [], []
    result_reshape = []
    for i in range(max_dim):
        a_2i_shape = a.shape[i - pad_a] if i >= pad_a else 1
        b_2i1_shape = b.shape[i - pad_b] if i >= pad_b else 1
        a_reshape.append(a_2i_shape)
        a_reshape.append(1)
        b_reshape.append(1)
        b_reshape.append(b_2i1_shape)
        result_reshape.append(a_2i_shape * b_2i1_shape)
    a = a.reshape(a_reshape)
    b = b.reshape(b_reshape)
    return (a * b).reshape(result_reshape)


def one_hot(x: jt.Var, num_classes: int = -1) -> jt.Var:
    """Returns the one_hot encoding of inputs.

    :param x: class values of any shape
    :type x: jt.Var with bool or integer dtype

    :param num_classes: Total number of classes. If set to -1, the number of classes will be inferred as one greater than the largest class value in the input tensor.
    :type num_classes: int, optional

    :return: a Var with one more dimension with 1 values at the index
    of last dimension indicated by the input, and 0 everywhere else.
    :rtype: jt.Var

    .. note::
        if the values in x are greater than num_class or less than 0,
        the returned one_hot will be all zeros.

    Example:
        >>> jt.nn.one_hot(jt.arange(5) % 3)
            jt.Var([[1 0 0]
                [0 1 0]
                [0 0 1]
                [1 0 0]
                [0 1 0]], dtype=int32)
        >>> jt.nn.one_hot(jt.arange(5) % 3, num_classes=5)
            jt.Var([[1 0 0 0 0]
                [0 1 0 0 0]
                [0 0 1 0 0]
                [1 0 0 0 0]
                [0 1 0 0 0]], dtype=int32)
        >>> jt.nn.one_hot(jt.arange(6).reshape(3,2) % 3)
            jt.Var([[[1 0 0]
                [0 1 0]]

                [[0 0 1]
                [1 0 0]]

                [[0 1 0]
                [0 0 1]]], dtype=int32)
    """

    from jittor._core.dtypes import dtype_name

    if dtype_name(x.dtype) != "int64":
        raise RuntimeError("one_hot is only applicable to index tensor of type LongTensor.")
    assert dtype_name(x.dtype) in (
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    ), f"one_hot expects an integer or bool input, got {dtype_name(x.dtype)}"
    if isinstance(num_classes, jt.Var):
        num_classes = int(num_classes.item())
    else:
        num_classes = int(num_classes)
    if num_classes == -1 and x.numel() == 0:
        raise RuntimeError("Can not infer total number of classes from empty tensor.")
    if num_classes == 0:
        raise RuntimeError("Can not infer total number of classes from empty tensor." if x.numel() == 0 else "Class values must be smaller than num_classes.")
    if num_classes < 0 and x.numel() > 0:
        raise RuntimeError("Class values must be smaller than num_classes.")
    if num_classes == -1:
        num_classes = int(x.max().item()) + 1

    from jittor._core.var import device_scope_like

    # Comparing each class coordinate also keeps invalid labels all-zero.
    # Unlike a reindex with tensor-valued overflow conditions, this graph
    # uses range/broadcast/equality kernels available on every backend.
    # Keep coordinates int64 even for bool or narrow integer labels: casting
    # the range to the input dtype would repeat classes after overflow.
    with device_scope_like(x, prefer_reference=True):
        classes = jt.arange(num_classes, dtype="int64")
        return (x.reshape(tuple(x.shape) + (1,)) == classes).cast(x.dtype)


__all__ = ["kron", "one_hot", "tensordot"]
