"""One-call autograd contexts and their taped gradient nodes."""
from collections.abc import Sequence
from jittor_core import Var, tape_together
from .flags import flags
from .module import Module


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
        "input_mask", "output_mask", "_fwd_input_shapes", "needs_input_grad",
        "_torch_caller_inputs", "_fwd_outputs", "_non_differentiable_slots",
        "_saved_versions", "_taped_input_rebinds", "_materialize_grads",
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
        args = list(args)
        taped_inputs = []
        # The caller's Var behind each tape, for `_rebind_saved_inputs`.
        input_sources = []
        taped_outputs = []
        input_mask = [-1] * len(args)
        for i,v in enumerate(args):
            if isinstance(v, Var):
                if not v.requires_grad:
                    # -2 in input_mask represents it is stop_grad
                    input_mask[i] = -2
                    continue
                input_sources.append(v)
                v = v.tape()
                input_mask[i] = len(taped_inputs)
                args[i] = v
                taped_inputs.append(v)
        ori_res = self.execute(*args, **kw)
        if post_execute is not None:
            post_execute(self, ori_res)
        # `Sequence` is an ABC, so a bare isinstance against it reaches
        # `ABCMeta.__instancecheck__`. A Function returns one Var, a tuple or a
        # list; the exact types settle it without that, and anything else still
        # asks the ABC.
        res_type = type(ori_res)
        many = (res_type is tuple or res_type is list
                or (not isinstance(ori_res, Var)
                    and isinstance(ori_res, Sequence)))
        if many:
            res = list(ori_res)
        else:
            res = [ori_res]
        output_mask = [-1] * len(res)
        for i,v in enumerate(res):
            if isinstance(v, Var):
                v = v.tape()
                output_mask[i] = len(taped_outputs)
                res[i] = v
                taped_outputs.append(v)
        self.input_mask = input_mask
        self.output_mask = output_mask
        # tape output and input together so
        # backward treat them as one operator
        tape_together(taped_inputs, taped_outputs, self._grad)
        if taped_inputs:
            self._rebind_saved_inputs(taped_inputs, input_sources)
        return res if many else res[0]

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
        if input_sources is None:
            sources = None
            taped = {t.id for t in taped_inputs}
        else:
            sources = {t.id: s for t, s in zip(taped_inputs, input_sources)}
            taped = sources
        skip = self._SKIP_REBIND_KEYS
        pending = [v for k, v in self.__dict__.items()
                   if k not in skip and v is not None
                   and type(v) not in (int, float, bool, str)]
        if not pending:
            return
        rebinds = {}
        # Containers already walked, by id: a container saved twice, or one
        # that holds itself, is walked once. An explicit stack rather than a
        # recursive local function: one that calls itself refers to itself
        # through its closure, so every Function call left a reference cycle
        # for the cyclic GC.
        seen = set()
        while pending:
            value = pending.pop()
            kind = type(value)
            if kind is int or kind is float or kind is bool or kind is str or value is None:
                continue
            if kind is tuple or kind is list or kind is dict:
                if value and id(value) not in seen:
                    seen.add(id(value))
                    pending.extend(value.values() if kind is dict else value)
            elif isinstance(value, Var):
                old = value.id
                if old in taped:
                    if not value.is_finished:
                        value.swap(value._input(0))
                    elif sources is not None and old in sources:
                        value.swap(sources[old]._alias())
                    else:
                        continue
                    rebinds[old] = value.id
        if rebinds:
            self._taped_input_rebinds = rebinds

    def _grad(self, *args):
        new_args = ( (args[i] if i>=0 else None) for i in self.output_mask )
        ret = self.grad(*new_args)
        if not isinstance(ret, Sequence):
            ret = (ret,)
        new_ret = []
        for i, r in enumerate(ret):
            j = self.input_mask[i]
            if j<0:
                # -2 in input_mask represents it is stop_grad
                assert r is None or j==-2, f"{type(self)}'s {i}-th returned grad should be None, "\
                    "because the input value is not jittor variable."
            else:
                new_ret.append(r)
        return new_ret

    def dfs(self, parents, k, callback, callback_leave=None, recurse=True):
        pass

    def __setattr__(self, key, value):
        """Plain attribute assignment; a Function holds no parameters.

        ``Module.__setattr__`` classifies every non-underscore Var attribute
        into ``_parameter_names``/``_non_parameter_names`` so that
        ``parameters()`` and ``state_dict()`` can find it. Nothing ever reads
        that here: ``dfs`` above is a no-op, which is what every one of those
        views walks. Meanwhile ``self.saved = x, mean, rstd`` -- how a fused
        layer_norm, softmax or attention keeps its backward inputs -- ran the
        classification on every call, three dict lookups, two ``setdefault``s,
        a generator and two set mutations deep.
        """
        object.__setattr__(self, key, value)

    @classmethod
    def apply(cls, *args, **kw):
        # `cls()` is already a fresh one-shot instance, so bypass the extra
        # `_new_call_context()` copy that `__call__` performs for shared instances
        # when the subclass inherits `Function.__call__` and `_new_call_context`
        # unmodified (preserving overrides such as `torch.autograd.Function.__call__`).
        func = cls()
        if (
            cls.__call__ is Function.__call__
            and cls._new_call_context is Function._new_call_context
        ):
            return func._run_call(*args, **kw)
        return func(*args, **kw)


class GradHooker(Function):
    def __init__(self, hook):
        self.hook = hook

    def execute(self, *args):
        return args

    def grad(self, *grad_input):
        ret = self.hook(grad_input)
        if ret: grad_input = ret
        return grad_input
