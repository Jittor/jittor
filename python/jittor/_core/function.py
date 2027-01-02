"""One-call autograd contexts and their taped gradient nodes."""
from collections.abc import Sequence
from jittor_core import Var, tape_together
from .flags import flags
from .hooks import _legacy_bwd_hook_active
from .module import Module


_CONTAINER_TYPES = (tuple, list, dict)
_SCALAR_TYPES = (int, float, bool, str)


class Function(Module):
    ''' Function Module for customized backward operations

Example 1 (Function can have multiple input and multiple output, and user
can store value for backward computation)::

    import jittor as jt
    from jittor import Function

    class MyFunc(Function):
        def execute(self, x, y):
            self.x = x
            self.y = y
            return x*y, x/y

        def grad(self, grad0, grad1):
            return grad0 * self.y, grad1 * self.x
    a = jt.array(3.0)
    b = jt.array(4.0)
    func = MyFunc.apply
    c,d = func(a, b)
    da, db = jt.grad(c+d*3, [a, b])
    assert da.data == 4
    assert db.data == 9

Example 2(Function can return None for no gradiant, and gradiant
can also be None)::

    import jittor as jt
    from jittor import Function

    class MyFunc(Function):
        def execute(self, x, y):
            self.x = x
            self.y = y
            return x*y, x/y

        def grad(self, grad0, grad1):
            assert grad1 is None
            return grad0 * self.y, None
    a = jt.array(3.0)
    b = jt.array(4.0)
    func = MyFunc.apply
    c,d = func(a, b)
    d.stop_grad()
    da, db = jt.grad(c+d*3, [a, b])
    assert da.data == 4
    assert db.data == 0

    '''
    def __init__(self, *args, **kw):
        # A Function holds no submodules, parameters, or buffers (`dfs` is a
        # no-op and `__setattr__` bypasses Module classification), so skip
        # `Module.__init__`'s eager registration view creation on the zero-arg
        # hot path. Direct attribute access still lazily creates them via
        # Module's descriptors, and cooperative mixin args still forward.
        if args or kw:
            super().__init__(*args, **kw)

    def _new_call_context(self):
        """A one-shot object to run this call's ``execute``/``grad`` against.

        Everything a Function saves for its backward -- the user's
        ``self.x = x`` and the framework's own input/output masks -- used to
        live on the Function INSTANCE. Calling one instance twice therefore
        overwrote the first call's saved state, and the first call's backward
        then ran against the second call's tensors: a **wrong gradient with no
        warning**::

            f = Mul(); o1 = f(a, b); o2 = f(a, c)
            jt.grad(o1, a)      # used to give dc, not db

        ``MyFunc.apply(...)`` happened to be safe because it builds a new
        instance per call, and the examples above only show that spelling --
        but ``f = MyFunc(); f(x); f(y)`` is just as natural, and 50+ Function
        subclasses in this tree save state this way.

        The context starts as a shallow copy of the instance ``__dict__``, so
        anything ``__init__`` configured is visible to ``execute``, while
        writes made during the call land on the context and leave the shared
        instance alone. Binding ``ctx._grad`` into the tape keeps the context
        alive exactly as long as its backward might run.
        """
        ctx = object.__new__(type(self))
        d = self.__dict__
        if d:
            ctx.__dict__.update(d)
        return ctx

    @staticmethod
    def _reject_var_keywords(owner, kw):
        # Only positional arguments are taped, so a Var passed by keyword would
        # silently come back with no gradient. Say so instead.
        for k, v in kw.items():
            if isinstance(v, Var) and v.requires_grad:
                raise TypeError(
                    f"{owner}: pass differentiable Var arguments positionally, "
                    f"not as the keyword {k!r}. Keyword arguments are not taped, "
                    "so this Var would silently receive no gradient.")

    def __call__(self, *args, **kw):
        # One context per call. `self` is only a factory from here on.
        return self._new_call_context()._run_call(*args, **kw)

    _SKIP_REBIND_KEYS = frozenset((
        "input_mask", "output_mask", "_fwd_input_shapes", "_fwd_input_complex",
        "needs_input_grad", "_torch_caller_inputs", "_fwd_outputs",
        "_non_differentiable_slots", "_saved_versions", "_packed_saved_tensors",
        "_packed_res", "_taped_input_rebinds", "_materialize_grads",
        "_is_torch_autograd_function",
    ))

    def _run_call(self, *args, **kw):
        """Run one call. ``self`` here is a one-shot context, not the instance.

        Split out of ``__call__`` so that a wrapper which needs per-call
        bookkeeping of its own can build the context, write onto it, and run
        the call against that same object::

            ctx = fn._new_call_context()
            ctx.my_state = ...          # visible to execute() and to grad()
            out = ctx._run_call(*args)
            ctx.more_state = ...        # still visible to grad()

        The torch compatibility layer does exactly this (it records
        ``needs_input_grad`` and the forward input/output shapes). Writing that
        bookkeeping onto the Function INSTANCE instead does not work, and fails
        in two different directions: whatever is written before the call is
        overwritten by the next call of the same instance, and whatever is
        written after the call never reaches the backward at all, because the
        context was copied from the instance when the call started.
        """
        # Only a keyword argument can be un-taped, so the check is entered
        # only when there are keyword arguments. Every Function in a model --
        # every fused layer_norm, softmax and attention -- runs this line.
        if flags.no_grad and not kw:
            return self.execute(*args)
        return self._run_call_impl(args, kw, None)

    def _run_call_impl(self, args, kw, post_execute):
        if kw:
            self._reject_var_keywords(type(self).__name__, kw)
        if flags.no_grad:
            ori_res = self.execute(*args, **kw)
            if post_execute is not None:
                post_execute(self, ori_res)
            return ori_res
        nargs = len(args)
        _Var = Var
        if nargs == 1:
            value = args[0]
            if isinstance(value, _Var) and value.requires_grad:
                taped_inputs = [value.tape()]
                input_sources = args
                input_mask = (0,)
                value = taped_inputs[0]
            else:
                taped_inputs = []
                input_mask = (-2,) if isinstance(value, _Var) else (-1,)
            ori_res = self.execute(value, **kw) if kw else self.execute(value)
        elif nargs == 2:
            a0, a1 = args
            v0 = type(a0) is _Var or isinstance(a0, _Var)
            v1 = type(a1) is _Var or isinstance(a1, _Var)
            r0 = v0 and a0.requires_grad
            r1 = v1 and a1.requires_grad
            if r0 and r1:
                t0 = a0.tape()
                t1 = a1.tape()
                taped_inputs = [t0, t1]
                input_sources = args
                input_mask = (0, 1)
                ori_res = self.execute(t0, t1, **kw) if kw else self.execute(t0, t1)
            elif r0:
                t0 = a0.tape()
                taped_inputs = [t0]
                input_sources = (a0,)
                input_mask = (0, -2 if v1 else -1)
                ori_res = self.execute(t0, a1, **kw) if kw else self.execute(t0, a1)
            elif r1:
                t1 = a1.tape()
                taped_inputs = [t1]
                input_sources = (a1,)
                input_mask = (-2 if v0 else -1, 0)
                ori_res = self.execute(a0, t1, **kw) if kw else self.execute(a0, t1)
            else:
                taped_inputs = []
                input_mask = (-2 if v0 else -1, -2 if v1 else -1)
                ori_res = self.execute(a0, a1, **kw) if kw else self.execute(a0, a1)
        elif (nargs == 3
              and (type(args[0]) is _Var or isinstance(args[0], _Var)) and args[0].requires_grad
              and (type(args[1]) is _Var or isinstance(args[1], _Var)) and args[1].requires_grad
              and (type(args[2]) is _Var or isinstance(args[2], _Var)) and args[2].requires_grad):
            t0 = args[0].tape()
            t1 = args[1].tape()
            t2 = args[2].tape()
            taped_inputs = [t0, t1, t2]
            input_sources = args
            input_mask = (0, 1, 2)
            ori_res = self.execute(t0, t1, t2, **kw) if kw else self.execute(t0, t1, t2)
        else:
            taped_inputs = []
            input_mask = []
            call_args = args
            for value in args:
                if not isinstance(value, _Var):
                    input_mask.append(-1)
                elif not value.requires_grad:
                    input_mask.append(-2)
                else:
                    # Don't copy arguments or collect sources for an all-stopped call.
                    if not taped_inputs:
                        call_args = list(args)
                        input_sources = []
                    input_sources.append(value)
                    tape = value.tape()
                    call_args[len(input_mask)] = tape
                    input_mask.append(len(taped_inputs))
                    taped_inputs.append(tape)
            ori_res = self.execute(*call_args, **kw) if kw else self.execute(*call_args)
        if post_execute is not None:
            post_execute(self, ori_res)

        if isinstance(ori_res, Var):
            result = ori_res.tape()
            taped_outputs = [result]
            output_mask = (0,)
        elif self.__dict__.get("_is_torch_autograd_function", False):
            taped_outputs = []
            if isinstance(ori_res, tuple):
                res_list = list(ori_res)
                output_mask = []
                for i, value in enumerate(res_list):
                    if isinstance(value, Var):
                        res_list[i] = value.tape()
                        output_mask.append(len(taped_outputs))
                        taped_outputs.append(res_list[i])
                    else:
                        output_mask.append(-1)
                result = tuple(res_list)
            else:
                if isinstance(ori_res, list):
                    for i, value in enumerate(ori_res):
                        if isinstance(value, Var) and value.requires_grad:
                            dv = value.detach()
                            dv.stop_grad()
                            ori_res[i] = dv
                result = ori_res
                output_mask = (-1,)
        else:
            # Keep the ABC check off the common tuple/list path.
            taped_outputs = []
            if type(ori_res) in (tuple, list) or isinstance(ori_res, Sequence):
                result = list(ori_res)
                output_mask = []
                for i, value in enumerate(result):
                    if isinstance(value, Var):
                        result[i] = value.tape()
                        output_mask.append(len(taped_outputs))
                        taped_outputs.append(result[i])
                    else:
                        output_mask.append(-1)
            else:
                result = ori_res
                output_mask = (-1,)

        self.input_mask = input_mask
        self.output_mask = output_mask
        # Even without taped inputs this releases the output tapes from
        # their pending state and cuts off the forward's own gradient path.
        if taped_outputs:
            tape_together(taped_inputs, taped_outputs, self._grad)
            if taped_inputs:
                self._rebind_saved_inputs(taped_inputs, input_sources)
            if _legacy_bwd_hook_active.get():
                for _out_var in taped_outputs:
                    _out_var._legacy_op_inputs = args
        else:
            for ti in taped_inputs:
                ti.stop_grad()
        return result

    def _rebind_saved_inputs(self, taped_inputs, input_sources=None):
        """Point the inputs this call saved back at the caller's Vars.

        ``execute`` sees taped copies of its inputs, and ``tape_together``
        stops their gradient: that is what keeps the forward's own graph out
        of the backward, which goes through ``grad`` instead. But a saved
        input is what ``grad`` computes with, so ``grad``'s result had no
        path back to the input either, and differentiating it again -- a
        Hessian, ``jacfwd(grad(f))`` -- gave 0 with only a misleading
        "does not depend on the loss" warning. torch's saved inputs keep
        their graph.

        So each saved tape (an attribute of this call context, or an item of
        a tuple or list there, which covers ``save_for_backward``) is swapped
        onto the Var it tapes. Values are the same storage; what ``grad``
        builds from them is now differentiable, while everything ``execute``
        computed from the tapes stays as non-differentiable as before.
        ``_taped_input_rebinds`` maps the old Var ids to the new ones for
        anything that recorded them, such as a saved-tensor version check.

        Tuples, lists and dicts are searched to any depth (dict values, not
        keys), so ``self.saved = {"outer": {"x": x}}`` keeps its second
        derivative too; it used to be 0. The swap happens on the Var object
        itself, so the containers keep their structure and an input saved in
        several places stays one object.

        A tape that ``execute`` already ran -- it synced the input, or an
        output computed from it -- can no longer name its input, and such a
        saved input used to be skipped: a second derivative of 0. It is
        swapped onto ``input_sources``, the caller's Vars in tape order,
        instead, which is the same Var the tape would have named.
        """
        n_taped = len(taped_inputs)
        if n_taped == 0:
            return
        # Snapshot ids before the first swap: the saved holder may be
        # the tape itself, and other holders can still have its old id.
        if n_taped == 1:
            id0 = taped_inputs[0].id
            src0 = input_sources[0] if input_sources is not None else None
            id1 = id2 = src1 = src2 = sources = None
        elif n_taped == 2:
            id0 = taped_inputs[0].id
            id1 = taped_inputs[1].id
            if input_sources is not None:
                src0, src1 = input_sources[0], input_sources[1]
            else:
                src0 = src1 = None
            id2 = src2 = sources = None
        elif n_taped == 3:
            id0 = taped_inputs[0].id
            id1 = taped_inputs[1].id
            id2 = taped_inputs[2].id
            if input_sources is not None:
                src0, src1, src2 = input_sources[0], input_sources[1], input_sources[2]
            else:
                src0 = src1 = src2 = None
            sources = None
        else:
            id0 = id1 = id2 = src0 = src1 = src2 = None
            if input_sources is None:
                sources = {t.id: None for t in taped_inputs}
            else:
                sources = {t.id: s for t, s in zip(taped_inputs, input_sources)}

        skip = self._SKIP_REBIND_KEYS
        rebinds = None
        pending = None
        _Var = Var
        _scalars = _SCALAR_TYPES
        _containers = _CONTAINER_TYPES

        for key, value in self.__dict__.items():
            if key in skip or value is None:
                continue
            kind = type(value)
            if kind in _scalars:
                continue
            # Torch Tensor and Parameter are Var subclasses. Rebind a
            # directly saved tensor here, leaving the worklist for containers.
            if kind is _Var or isinstance(value, _Var):
                old = value.id
                if n_taped == 1:
                    if old != id0:
                        continue
                    source = src0
                elif n_taped == 2:
                    if old == id0:
                        source = src0
                    elif old == id1:
                        source = src1
                    else:
                        continue
                elif n_taped == 3:
                    if old == id0:
                        source = src0
                    elif old == id1:
                        source = src1
                    elif old == id2:
                        source = src2
                    else:
                        continue
                else:
                    if old not in sources:
                        continue
                    source = sources[old]
                if not value.is_finished:
                    value.swap(value._input(0))
                elif source is not None:
                    value.swap(source._alias())
                else:
                    continue
                if rebinds is None:
                    rebinds = {}
                rebinds[old] = value.id
            elif kind is tuple or kind is list:
                for item in value:
                    item_kind = type(item)
                    if item_kind is _Var or (item_kind not in _scalars and isinstance(item, _Var)):
                        old = item.id
                        if n_taped == 1:
                            if old != id0:
                                continue
                            source = src0
                        elif n_taped == 2:
                            if old == id0:
                                source = src0
                            elif old == id1:
                                source = src1
                            else:
                                continue
                        elif n_taped == 3:
                            if old == id0:
                                source = src0
                            elif old == id1:
                                source = src1
                            elif old == id2:
                                source = src2
                            else:
                                continue
                        else:
                            if old not in sources:
                                continue
                            source = sources[old]
                        if not item.is_finished:
                            item.swap(item._input(0))
                        elif source is not None:
                            item.swap(source._alias())
                        else:
                            continue
                        if rebinds is None:
                            rebinds = {}
                        rebinds[old] = item.id
                    elif item_kind in _containers:
                        if pending is None:
                            pending = [item]
                        else:
                            pending.append(item)
            elif kind is dict:
                if pending is None:
                    pending = [value]
                else:
                    pending.append(value)

        if pending is not None:
            seen = set()
            while pending:
                value = pending.pop()
                kind = type(value)
                if kind is tuple or kind is list or kind is dict:
                    if value and id(value) not in seen:
                        seen.add(id(value))
                        pending.extend(value.values() if kind is dict else value)
                elif kind is _Var or isinstance(value, _Var):
                    old = value.id
                    if n_taped == 1:
                        if old != id0:
                            continue
                        source = src0
                    elif n_taped == 2:
                        if old == id0:
                            source = src0
                        elif old == id1:
                            source = src1
                        else:
                            continue
                    elif n_taped == 3:
                        if old == id0:
                            source = src0
                        elif old == id1:
                            source = src1
                        elif old == id2:
                            source = src2
                        else:
                            continue
                    else:
                        if old not in sources:
                            continue
                        source = sources[old]
                    if not value.is_finished:
                        value.swap(value._input(0))
                    elif source is not None:
                        value.swap(source._alias())
                    else:
                        continue
                    if rebinds is None:
                        rebinds = {}
                    rebinds[old] = value.id

        if rebinds:
            self._taped_input_rebinds = rebinds

    def _grad(self, *args):
        omask = self.output_mask
        if omask == (0,):
            ret = self.grad(args[0])
        else:
            ret = self.grad(*(args[i] if i >= 0 else None for i in omask))
        if self.__dict__.get("_is_torch_autograd_function", False):
            if not isinstance(ret, tuple):
                ret = (ret,)
            exact_seq = True
        else:
            ret_t = type(ret)
            exact_seq = ret_t is tuple or ret_t is list
            if not exact_seq and not isinstance(ret, Sequence):
                ret = (ret,)
                exact_seq = True
        imask = self.input_mask
        if exact_seq:
            if imask == (0, 1) and len(ret) == 2:
                return [ret[0], ret[1]]
            if imask == (0,) and len(ret) == 1:
                return [ret[0]]
            if imask == (0, 1, 2) and len(ret) == 3:
                return [ret[0], ret[1], ret[2]]
        new_ret = []
        for i, r in enumerate(ret):
            j = imask[i]
            if j<0:
                # -2 in input_mask represents it is stop_grad
                assert r is None or j==-2, f"{type(self)}'s {i}-th returned grad should be None, "\
                    "because the input value is not jittor variable."
            else:
                new_ret.append(r)
        return new_ret

    def dfs(self, parents, k, callback, callback_leave=None, recurse=True):
        pass

    # A one-call context stores saved values, not Module parameters. Use
    # the native slot directly for each assignment made by execute().
    __setattr__ = object.__setattr__

    @classmethod
    def apply(cls, *args, **kw):
        # `cls()` is already a fresh one-shot instance, so bypass the extra
        # `_new_call_context()` copy that `__call__` performs for shared instances
        # when the subclass inherits `Function.__call__` and `_new_call_context`
        # unmodified (preserving overrides such as `torch.autograd.Function.__call__`).
        if (
            cls.__call__ is Function.__call__
            and cls._new_call_context is Function._new_call_context
        ):
            func = (object.__new__(cls)
                    if (type(cls) is type
                        and cls.__init__ is Function.__init__
                        and cls.__new__ is object.__new__)
                    else cls())
            return func._run_call(*args, **kw)
        return cls()(*args, **kw)


class GradHooker(Function):
    def __init__(self, hook):
        self.hook = hook

    def execute(self, *args):
        return args

    def grad(self, *grad_input):
        ret = self.hook(grad_input)
        if ret: grad_input = ret
        return grad_input
