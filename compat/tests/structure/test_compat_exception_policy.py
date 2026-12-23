"""No failure inside the compatibility layer may disappear without a trace.

``except Exception: pass`` was the layer's single most common statement: 144
handlers with a bare ``pass`` body and 276 catching ``Exception`` at large. Each
one threw away the only evidence that would later explain the symptom -- a
propagation marker that never got attached, a dtype that was never restored, an
optimizer grad map that was never rebuilt. The program continued, the numbers
changed, and nothing said why. ``Exception`` also absorbed MemoryError and
SystemExit, so a full disk read as "the optional feature is unavailable", and
absorbed NameError and AssertionError, which are this layer's own bugs.

These are rules, not an inventory: they say what a handler in
``compat`` must look like, and they fail on any new one that does
not. See ``jittor/compat/diagnostics.py`` for the policy tuple and the recorder.
"""

import ast
import unittest
from pathlib import Path


_COMPAT = Path(__file__).resolve().parents[3] / "compat"
_POLICY = "EXPECTED"


#: ``shim/resources`` is not this layer's code. Those files are *deployed*
#: into the shim's site directory and imported there as standalone third-party
#: packages (``flash_attn``, ``torchvision``), so a relative import back into
#: ``jittor.compat`` -- which is what the policy's recorder needs -- cannot
#: resolve once they have been copied. They keep plain handlers.
_NOT_OURS = ("resources", "tests")


def _sources():
    return sorted(path for path in _COMPAT.rglob("*.py")
                  if "__pycache__" not in path.parts
                  and not set(_NOT_OURS) & set(path.relative_to(_COMPAT).parts))


def _handlers():
    for path in _sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        _link_parents(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                yield path, node


def _is_broad(handler):
    node = handler.type
    if node is None:
        return True
    return isinstance(node, ast.Name) and node.id in ("Exception", "BaseException")


def _link_parents(tree):
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            # CPython shares operator/context nodes between independent parses.
            # A parent link on one of those singletons retains an unrelated
            # tree and makes later deepcopy-based checks traverse that tree too.
            if isinstance(child, (ast.operator, ast.unaryop, ast.boolop,
                                  ast.cmpop, ast.expr_context)):
                continue
            child._policy_parent = parent


def _outcomes(statements):
    """Normal control-flow exits; nested definitions do not execute their bodies."""
    outcomes = {"next"}
    for statement in statements:
        if "next" not in outcomes:
            break
        exits = {"next"}
        if isinstance(statement, ast.Raise):
            exits = {"raise"}
        elif isinstance(statement, (ast.Return, ast.Break, ast.Continue)):
            exits = {"escape"}
        elif isinstance(statement, ast.If):
            exits = _outcomes(statement.body) | _outcomes(statement.orelse)
        elif isinstance(statement, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
            # Loops may execute zero times and context managers may suppress
            # raises. A return from their bodies can still bypass a later raise.
            exits = {"next"} | _outcomes(statement.body) | _outcomes(getattr(statement, "orelse", ()))
        elif isinstance(statement, ast.Try):
            exits = _outcomes(statement.body)
            if "next" in exits:
                exits = (exits - {"next"}) | _outcomes(statement.orelse)
            if statement.handlers:
                exits.discard("raise")
                for nested in statement.handlers:
                    exits |= _outcomes(nested.body)
            final = _outcomes(statement.finalbody)
            exits = (exits if "next" in final else set()) | (final - {"next"})
        outcomes = (outcomes - {"next"}) | exits
    return outcomes


def _deferred_rethrow(handler):
    # Recognize the bounded cleanup idiom: collect the caught object, finish a
    # for-loop's independent cleanup, then immediately raise that stored error.
    if not handler.name or len(handler.body) != 1:
        return False
    statement = handler.body[0]
    call = statement.value if isinstance(statement, ast.Expr) else None
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and call.func.attr == "append" and isinstance(call.func.value, ast.Name)
            and len(call.args) == 1 and isinstance(call.args[0], ast.Name)
            and call.args[0].id == handler.name):
        return False
    name = call.func.value.id
    loop = getattr(handler, "_policy_parent", None)
    while loop is not None and not isinstance(loop, (ast.For, ast.FunctionDef, ast.AsyncFunctionDef)):
        loop = getattr(loop, "_policy_parent", None)
    if not isinstance(loop, ast.For):
        return False
    container = getattr(loop, "_policy_parent", None)
    siblings = getattr(container, "body", ())
    if loop not in siblings:
        return False
    position = siblings.index(loop)
    if position + 1 >= len(siblings):
        return False
    guard = siblings[position + 1]
    if not (isinstance(guard, ast.If) and isinstance(guard.test, ast.Name)
            and guard.test.id == name and _outcomes(guard.body) == {"raise"}):
        return False
    initializers = [node for node in siblings[:position] if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)]
    if not initializers or not isinstance(initializers[-1].value, ast.List) or initializers[-1].value.elts:
        return False
    for node in ast.walk(loop):
        if isinstance(node, ast.Return):
            return False
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del)):
            return False
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and isinstance(node.func.value, ast.Name) and node.func.value.id == name and node is not call:
            return False
    raised = [node.exc for node in ast.walk(guard) if isinstance(node, ast.Raise)]
    return bool(raised) and all(isinstance(value, ast.Subscript)
        and isinstance(value.value, ast.Name) and value.value.id == name
        and isinstance(value.slice, ast.Constant) and value.slice.value == 0 for value in raised)


def _only_reraises(handler):
    return _outcomes(handler.body) == {"raise"} or _deferred_rethrow(handler)


def _forwards_worker_failure(path, handler):
    """A process boundary transports Dataset errors for the parent to raise.

    Accept only the exact error-record protocol in the CPU worker entry point.
    Its runtime tests require the original exception type and traceback at the
    caller; arbitrary handlers or a different packet cannot use this exception.
    """
    if path != _COMPAT / 'torch' / '_dataloader_worker.py' or not handler.name:
        return False
    if not 1 <= len(handler.body) <= 2 or not isinstance(handler.body[0], ast.Expr):
        return False
    call = handler.body[0].value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == 'send_frame' and len(call.args) == 4
            and isinstance(call.args[1], ast.Constant) and call.args[1].value == 'error'):
        return False
    record = call.args[3]
    return (isinstance(record, ast.Call) and isinstance(record.func, ast.Name)
            and record.func.id == '_error_record' and len(record.args) == 2
            and isinstance(record.args[0], ast.Name) and record.args[0].id == handler.name
            and (len(handler.body) == 1 or isinstance(handler.body[1], ast.Return)))


def _forwards_future_failure(path, handler):
    """Future.then must deliver arbitrary user callback errors to its waiter."""
    if path != _COMPAT / "torch" / "_futures.py" or not handler.name:
        return False
    block = handler._policy_parent
    complete = block._policy_parent
    method = complete._policy_parent
    if not (isinstance(complete, ast.FunctionDef) and complete.name == "complete"
            and isinstance(method, ast.FunctionDef) and method.name == "then"
            and isinstance(method._policy_parent, ast.ClassDef) and method._policy_parent.name == "Future"):
        return False
    # Only the user callback may be inside the try. Transport its original
    # error to the returned future immediately, even for a pending group.
    call = ast.parse("value = callback(source)").body[0]
    if len(block.body) != 1 or ast.dump(block.body[0]) != ast.dump(call):
        return False
    expected = ast.parse(f"result._future.set_exception({handler.name})").body[0]
    returned = method.body[-1]
    return (len(handler.body) == 1 and ast.dump(handler.body[0]) == ast.dump(expected)
            and isinstance(returned, ast.Return) and isinstance(returned.value, ast.Name)
            and returned.value.id == "result")


def _records(handler):
    return any(isinstance(node, ast.Call)
               and isinstance(node.func, ast.Name)
               and node.func.id == "swallowed"
               for stmt in handler.body for node in ast.walk(stmt))


def _where(path, node):
    return "%s:%d" % (path.relative_to(_COMPAT.parent), node.lineno)


class TestCompatExceptionPolicy(unittest.TestCase):

    def test_parent_links_do_not_mutate_shared_ast_nodes(self):
        first = ast.parse("def f(x):\n return x + 1\n")
        second = ast.parse("def g(y):\n return y + 2\n")
        shared = [node for node in ast.walk(second)
                  if isinstance(node, (ast.Add, ast.Load))]
        before = [getattr(node, "_policy_parent", None) for node in shared]
        self.assertTrue(all(any(node is other for other in ast.walk(first))
                            for node in shared))
        _link_parents(first)
        for node, parent in zip(shared, before):
            self.assertIs(getattr(node, "_policy_parent", None), parent)
        function = first.body[0]
        self.assertIs(function._policy_parent, first)
        self.assertIs(function.body[0]._policy_parent, function)

    def test_rethrow_analysis_accepts_cleanup_but_rejects_swallow_paths(self):
        good = [
            "try:\n work()\nexcept Exception:\n try:\n  cleanup()\n finally:\n  raise\n",
            "try:\n work()\nexcept Exception:\n try:\n  cleanup()\n except BaseException:\n  raise\n else:\n  raise\n finally:\n  release()\n",
            "def run():\n errors=[]\n for item in items:\n  try:\n   cleanup(item)\n  except Exception as error:\n   errors.append(error)\n if errors:\n  raise errors[0]\n",
        ]
        bad = [
            "try:\n work()\nexcept Exception:\n if condition:\n  raise\n",
            "try:\n work()\nexcept Exception:\n def unused():\n  raise\n",
            "try:\n work()\nexcept Exception:\n try:\n  raise\n except Exception:\n  pass\n",
            "try:\n work()\nexcept Exception:\n return_value = None\n",
            good[2].replace(" if errors:", " errors.clear()\n if errors:"),
            good[2].replace("raise errors[0]", "return errors[0]"),
            "def run():\n try:\n  work()\n except Exception:\n  with lock:\n   return\n  raise\n",
            "def run():\n try:\n  work()\n except Exception:\n  for item in items:\n   return\n  raise\n",
        ]
        for sources, expected in ((good, True), (bad, False)):
            for source in sources:
                tree = ast.parse(source)
                _link_parents(tree)
                handler = next(node for node in ast.walk(tree) if isinstance(node, ast.ExceptHandler))
                with self.subTest(source=source):
                    self.assertEqual(_only_reraises(handler), expected)
    def test_no_handler_body_is_only_pass(self):
        offenders = [_where(path, handler) for path, handler in _handlers()
                     if len(handler.body) == 1
                     and isinstance(handler.body[0], ast.Pass)]
        self.assertEqual(
            offenders, [],
            "a handler whose whole body is `pass` leaves nothing behind; "
            "record it with jittor.compat.diagnostics.swallowed(what, exc)")

    def test_no_handler_catches_exception_at_large(self):
        offenders = [_where(path, handler) for path, handler in _handlers()
                     if _is_broad(handler) and not _only_reraises(handler)
                     and not _forwards_worker_failure(path, handler)
                     and not _forwards_future_failure(path, handler)]
        self.assertEqual(
            offenders, [],
            "name the exceptions the block can raise, or use the declared "
            "policy tuple `diagnostics.EXPECTED`; `except Exception` also "
            "absorbs MemoryError, SystemExit and this layer's own NameErrors")

    def test_only_future_then_can_forward_an_arbitrary_callback_error(self):
        owner = _COMPAT / "torch" / "_futures.py"
        source = """class Future:
    def then(self, callback):
        result = Future()
        def complete(source):
            try:
                value = callback(source)
            except Exception as error:
                result._future.set_exception(error)
            else:
                result.set_result(value)
        self.add_done_callback(complete)
        return result
"""

        def allowed(path, code):
            tree = ast.parse(code)
            _link_parents(tree)
            handler = next(n for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler))
            return _forwards_future_failure(path, handler)

        self.assertTrue(allowed(owner, source))
        self.assertFalse(allowed(owner.parent / "installers" / "distributed.py", source))
        for old, new in (
                ("def then", "def unrelated"),
                ("callback(source)", "internal_action(source)"),
                ("_future.set_exception", "set_exception"),
                ("set_exception(error)", "set_exception(ValueError())"),
                ("return result", "return self")):
            with self.subTest(change=new):
                self.assertFalse(allowed(owner, source.replace(old, new)))

    def test_worker_transport_exception_is_scoped_to_the_error_protocol(self):
        source = "try:\n work()\nexcept Exception as error:\n send_frame(channel, 'error', index, _error_record(error, worker_id))\n"
        handler = ast.parse(source).body[0].handlers[0]
        path = _COMPAT / 'torch' / '_dataloader_worker.py'
        self.assertTrue(_forwards_worker_failure(path, handler))
        self.assertFalse(_forwards_worker_failure(_COMPAT / 'torch' / 'other.py', handler))
        other = ast.parse(source.replace("'error'", "'batch'")).body[0].handlers[0]
        self.assertFalse(_forwards_worker_failure(path, other))

    def test_every_policy_handler_records_what_it_swallowed(self):
        # EXPECTED is the "this block is heterogeneous enough that a tighter
        # tuple would be a guess" case. Exactly there, the record is the only
        # thing left to debug with.
        offenders = [_where(path, handler) for path, handler in _handlers()
                     if isinstance(handler.type, ast.Name)
                     and handler.type.id == _POLICY
                     and not _records(handler)
                     and not _only_reraises(handler)]
        self.assertEqual(
            offenders, [],
            "a handler catching diagnostics.EXPECTED must call swallowed()")

    def test_the_deployed_stubs_are_excluded_for_a_stated_reason(self):
        # Not an oversight: a bulk rewrite that reached these files wrote
        # `from .....diagnostics import ...` into packages that get copied out
        # of the tree, which cannot resolve after deployment. Pin the exclusion
        # so the next sweep does not rediscover it the same way.
        stubs = _COMPAT / "shim" / "resources" / "stubs"
        self.assertTrue(stubs.is_dir())
        self.assertTrue(any(stubs.rglob("*.py")))
        self.assertNotIn(stubs / "flash_attn" / "__init__.py", _sources())
        for path in stubs.rglob("*.py"):
            with self.subTest(path=path.name):
                self.assertNotIn("diagnostics import",
                                 path.read_text(encoding="utf-8"))

    def test_modules_exec_d_standalone_import_diagnostics_absolutely(self):
        # The stubs above are excluded because they are *copied* out of the
        # tree. These two are not copied, but they are `exec`-ed outside their
        # package, which breaks a relative import just the same:
        #
        #   shim/backends/flash_attention.py -- compat/tests/torch/
        #     test_torch_compat_attention.py reloads it by path, to check its
        #     environment-epoch hook survives a re-exec;
        #   shim/deploy.py -- compat/tests/structure/test_torch_shim_deploy.py loads
        #     it through spec_from_file_location.
        #
        # Both already import the rest of jittor.compat absolutely for exactly
        # this reason, and deploy.py wraps its one relative import in a
        # try/except fallback. The bulk rewrite that introduced `swallowed()`
        # wrote `from ...diagnostics import` into flash_attention.py anyway,
        # and the failure was an ImportError before its first statement ran.
        for relative in ("shim/backends/flash_attention/__init__.py", "shim/deploy.py"):
            path = _COMPAT / relative
            with self.subTest(module=relative):
                self.assertTrue(path.is_file())
                tree = ast.parse(path.read_text(encoding="utf-8"))
                offenders = [
                    "%s:%d imports .%s relatively" % (relative, node.lineno,
                                                      node.module or "")
                    for node in tree.body                     # module level only
                    if isinstance(node, ast.ImportFrom) and node.level
                    and not (relative.endswith("flash_attention/__init__.py")
                             and node.level == 1 and node.module in {
                                 "official_codegen", "official_build", "adapter", "packed"})
                ]
                self.assertEqual(
                    offenders, [],
                    "standalone execution must not resolve external diagnostics "
                    "through an unavailable parent; spell that import "
                    "`from jittor.compat... import`, or guard it with a "
                    "try/except like deploy.py does")

    def test_the_rules_are_actually_looking_at_something(self):
        # A rule over an empty set passes for the wrong reason.
        handlers = list(_handlers())
        self.assertGreater(len(handlers), 200)
        self.assertGreater(
            sum(1 for _, handler in handlers
                if isinstance(handler.type, ast.Name) and handler.type.id == _POLICY),
            100)


class TestExpectedTupleLetsRealFailuresThrough(unittest.TestCase):
    """The value of a policy tuple is what it refuses to catch."""

    def test_it_covers_what_the_probes_provoke(self):
        from jittor.compat.diagnostics import EXPECTED

        for kind in (AttributeError, TypeError, ValueError, KeyError,
                     IndexError, RuntimeError, OSError, ImportError,
                     NotImplementedError):
            with self.subTest(exception=kind.__name__):
                self.assertTrue(issubclass(kind, EXPECTED))

    def test_it_refuses_what_must_never_be_silenced(self):
        from jittor.compat.diagnostics import EXPECTED

        for kind in (KeyboardInterrupt, SystemExit, MemoryError,
                     NameError, AssertionError, StopIteration, GeneratorExit):
            with self.subTest(exception=kind.__name__):
                self.assertFalse(
                    issubclass(kind, EXPECTED),
                    "%s must reach the caller, not be absorbed as 'unsupported'"
                    % kind.__name__)

    def test_the_one_leak_is_stated_rather_than_discovered(self):
        from jittor.compat.diagnostics import EXPECTED

        # RuntimeError has to be on the list: it is what Jittor's C++ core
        # raises. RecursionError is a subclass of it, so a stack overflow inside
        # a probe is still absorbed -- but now with a record attached, which is
        # what separates it from the old behaviour. Pinned here so a future
        # reader finds a decision, not a surprise.
        self.assertTrue(issubclass(RecursionError, RuntimeError))
        self.assertTrue(issubclass(RecursionError, EXPECTED))


if __name__ == "__main__":
    unittest.main()
