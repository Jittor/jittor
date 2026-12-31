"""Torch operator-library schema compatibility.

This module owns the stable public registration objects and native custom-op
bridge. Mutable dispatch state belongs to the active installation context.
"""

from __future__ import absolute_import

import re
from typing import Any, cast
import jittor as jt
from ..diagnostics import EXPECTED, swallowed
from ..transaction import (
    InstallTransaction, TransactionConflict, _call_locked,
    current_transaction, _MISSING,
)
from ._aten_signatures import SIGNATURES
from ._library_aten_dispatch import _AtenOpOverloadProxy, _AtenOpProxy
from ._library_dispatch import (
    _AutogradContext, _FAKE_ONLY_KEYS,
    _LibraryAutograd, _argument_residency, _call_custom_op,
    _call_with_registered_autograd, _device_type_to_dispatch_key,
    _format_recorded_schema, _integration_custom_op_overrides, _library_state,
    _normalize_and_validate_tags, _operator_name, _try_base_getattr,
    _select_impl_from_map, _validate_library_init, _validate_public_dispatch_key,
    _validate_raw_dispatch_key, _validate_schema_body,
)
from .library_metadata import (
    Tag, _OpOverloadPacketProxy, _RESERVED_NAMESPACES, _RESERVED_OPS,
    _RESERVED_OVERLOADS, _infer_schema, _install_dispatch_key_surface,
    _record_impl, _record_namespace, _record_op_schema, _record_op_slot,
    _retain_op_schema, _set_op_autograd, _set_op_fake_impl,
    _validate_fragment_entries, _validate_library_ident,
)


def _set_attr(target, key, value):
    transaction = current_transaction()
    if transaction is not None:
        transaction.mutate_attr(target, key, value)
    else:
        setattr(target, key, value)


class _RegisteredOp:
    def __init__(self, namespace, name, namespace_obj=None):
        self._namespace = namespace
        self.name = name
        # `ns.op` is the packet its overloads hang off; `ns.op.overload` is a
        # `_RegisteredOp` too, created and stored under the full name.
        self._namespace_obj = namespace_obj
        self.default = self
        self._schema = None
        self._tags = ()
        self._schema_layers = []
        self._implementations = {}
        self._impl_layers = {}
        self._fake_impl = None
        self._fake_layers = []
        self._backward = None
        self._setup_context = None
        self._autograd_layers = []
        self._overridden_by_integration = None
        self._is_custom_op = False

    @property
    def namespace(self):
        return self._namespace

    @property
    def tags(self):
        return _call_locked(InstallTransaction._lock, lambda: self._tags)

    def has_kernel_for_dispatch_key(self, k):
        key = _device_type_to_dispatch_key(str(k.name if hasattr(k, "name") else k))
        return _call_locked(InstallTransaction._lock, lambda: key in self._implementations)

    def _register_impl_locked(self, dispatch_key, function, allow_override):
        key = _device_type_to_dispatch_key(str(dispatch_key or "CompositeExplicitAutograd"))
        if key in self._implementations and not allow_override:
            raise RuntimeError(
                "operator %s::%s already has an implementation for %s"
                % (self.namespace, self.name, key)
            )
        _record_impl(self, key, function)

    def register_impl(self, dispatch_key, function, allow_override=False):
        _call_locked(InstallTransaction._lock, self._register_impl_locked, dispatch_key, function, allow_override)

    def _select_impl_optional_locked(self, args, kwargs):
        if not self._implementations:
            return None
        return _select_impl_from_map(self._implementations, _argument_residency(args, kwargs))

    def _select_impl_locked(self, args, kwargs):
        impls = self._implementations
        if not impls:
            raise NotImplementedError(
                "operator %s::%s has no Jittor implementation"
                % (self.namespace, self.name))
        selected = self._select_impl_optional_locked(args, kwargs)
        if selected is not None:
            return selected
        residency = _argument_residency(args, kwargs)
        registered = sorted(k or "<default>" for k in impls)
        if all(k in _FAKE_ONLY_KEYS for k in impls):
            raise NotImplementedError(
                "operator %s::%s only has %s kernel(s) registered. Those "
                "produce correctly-shaped tensors with meaningless contents; "
                "running one for a real %s tensor would silently return fake "
                "numbers. Register a %s (or CompositeExplicitAutograd) kernel."
                % (self.namespace, self.name, ", ".join(registered),
                   residency, residency.upper()))
        raise NotImplementedError(
            "operator %s::%s has no kernel for %s tensors; registered keys are "
            "%s" % (self.namespace, self.name, residency, ", ".join(registered)))

    def select_impl(self, args=(), kwargs=None):
        """Pick the kernel torch's dispatcher would pick for these arguments."""
        return _call_locked(InstallTransaction._lock, self._select_impl_locked, args, kwargs)

    def _snapshot_call_locked(self, args, kwargs):
        return (self._select_impl_locked(args, kwargs), self._backward,
                self._setup_context, self._schema, self._is_custom_op)

    def __call__(self, *args, **kwargs):
        function, backward, setup_context, schema, is_custom = _call_locked(
            InstallTransaction._lock, self._snapshot_call_locked, args, kwargs
        )
        if backward is None:
            return _call_custom_op(self, function, args, kwargs) if is_custom else function(*args, **kwargs)
        return _call_with_registered_autograd(
            self, function, args, kwargs,
            backward=backward, setup_context=setup_context, schema=schema,
        )

    def __getattr__(self, name):
        # `torch.ops.ns.op.overload`: the overload is registered as its own
        # operator under the full name, so resolve it through the namespace.
        namespace = object.__getattribute__(self, "_namespace_obj")
        ns_name = object.__getattribute__(self, "_namespace")
        base = object.__getattribute__(self, "name")
        if namespace is not None:
            full = "%s.%s" % (base, name)
            found = _call_locked(
                InstallTransaction._lock,
                lambda: object.__getattribute__(namespace, "_ops").get(full),
            )
            if found is not None:
                return found
            if name == "default" and "." not in base:
                return self
            if ns_name == "aten" and "." not in base and not (name.startswith("__") and name.endswith("__")):
                proxy = _call_locked(InstallTransaction._lock, namespace._get_aten_proxy_locked, base)
                return getattr(proxy, name)
        raise AttributeError("torch.ops.%s.%s has no overload '%s'" % (ns_name, base, name))

    def overloads(self):
        names = ["default"]
        namespace = self._namespace_obj
        if namespace is not None:
            prefix = self.name + "."
            reg = _call_locked(InstallTransaction._lock, lambda: sorted(
                k[len(prefix):] for k in object.__getattribute__(namespace, "_ops") if k.startswith(prefix)))
            names.extend(item for item in reg if item not in names)
        return names

    def _overloadpacket_locked(self, ns, full, base):
        if object.__getattribute__(self, "_namespace") == "aten":
            return ns._get_aten_proxy_locked(base)
        ops = object.__getattribute__(ns, "_ops")
        if base in ops:
            return ops[base]
        if base != full:
            return ns._get_packet_locked(base)
        return self

    @property
    def overloadpacket(self):
        ns = object.__getattribute__(self, "_namespace_obj")
        full = object.__getattribute__(self, "name")
        base = full.split(".", 1)[0]
        if ns is None:
            return self
        return _call_locked(
            InstallTransaction._lock, self._overloadpacket_locked, ns, full, base
        )

    def __repr__(self):
        return "%s.%s" % (self.namespace, self.name)


class _OpNamespace:
    def __init__(self, namespace, namespaces_dict=None):
        object.__setattr__(self, "_namespace", namespace)
        object.__setattr__(self, "_namespaces_dict", namespaces_dict)
        object.__setattr__(self, "_ops", {})
        object.__setattr__(self, "_aten_proxies", {})
        object.__setattr__(self, "_packets", {})
        object.__setattr__(self, "_tx_created", False)

    def _get_or_create_locked(self, name):
        ops = object.__getattribute__(self, "_ops")
        if name not in ops:
            _record_op_slot(ops, name, _RegisteredOp(
                object.__getattribute__(self, "_namespace"), name, self))
        return ops[name]

    def get_or_create(self, name):
        return _call_locked(InstallTransaction._lock, self._get_or_create_locked, name)

    def _get_aten_proxy_locked(self, name):
        proxies = object.__getattribute__(self, "_aten_proxies")
        proxy = proxies.get(name)
        if proxy is None:
            proxy = _AtenOpProxy(name, None, self, InstallTransaction._lock)
            proxies[name] = proxy
        return proxy

    def _get_packet_locked(self, name):
        packets = object.__getattribute__(self, "_packets")
        packet = packets.get(name)
        if packet is None:
            packet = _OpOverloadPacketProxy(
                object.__getattribute__(self, "_namespace"), name, self,
                InstallTransaction._lock,
            )
            packets[name] = packet
        return packet

    def __dir__(self):
        names = set(super().__dir__())
        if self._namespace == "aten":
            def collect():
                names.update(SIGNATURES.keys() & self._aten_proxies.keys())
                names.update(key.partition(".")[0] for key in self._ops)
            _call_locked(InstallTransaction._lock, collect)
        return sorted(names)

    def _getattr_locked(self, name):
        ops = object.__getattribute__(self, "_ops")
        if object.__getattribute__(self, "_namespace") == "aten":
            # Retain lazy empty packets for unknown probes, but a Python
            # frontend helper is never an ATen operator by virtue of its name.
            if (name not in SIGNATURES and name in vars(_library_state()["torch_module"])
                    and name not in ops and not any(k.startswith(name + ".") for k in ops)):
                return _MISSING
            return self._get_aten_proxy_locked(name)
        if name in ops:
            return ops[name]
        prefix = name + "."
        if any(key.startswith(prefix) for key in ops):
            return self._get_packet_locked(name)
        return _MISSING

    def __getattr__(self, name):
        found = _call_locked(InstallTransaction._lock, self._getattr_locked, name)
        if found is not _MISSING:
            return found
        raise AttributeError(
            "'_OpNamespace' '%s' object has no attribute '%s'"
            % (object.__getattribute__(self, "_namespace"), name)
        )


class _OpsDispatcher:
    def __init__(self, base):
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_namespaces", {})
        object.__setattr__(self, "_pending_ops", {})

    def _get_or_create_pending_locked(self, namespace, name):
        pending = object.__getattribute__(self, "_pending_ops")
        slot = (namespace, name)
        op = pending.get(slot)
        if op is None:
            op = _RegisteredOp(namespace, name, None)
            tx = current_transaction()
            if tx is not None:
                tx.record(pending, slot, _MISSING, op,
                          undo=lambda: pending.pop(slot, None) if not op._implementations else None)
            pending[slot] = op
        return op

    def _get_or_create_locked(self, namespace, name):
        namespaces = object.__getattribute__(self, "_namespaces")
        if namespace not in namespaces:
            _record_namespace(namespaces, namespace, _OpNamespace(namespace, namespaces))
        return namespaces[namespace]._get_or_create_locked(name)

    def get_or_create(self, namespace, name):
        return _call_locked(InstallTransaction._lock, self._get_or_create_locked, namespace, name)

    def load_library(self, path, *args, **kwargs):
        """Report a missing compiled extension the way torch does: ImportError."""
        base = object.__getattribute__(self, "_base")
        if base is not None:
            loader = getattr(base, "load_library", None)
            if loader is not None:
                return loader(path, *args, **kwargs)
        raise ImportError("torch.ops.load_library(%r): jittor-compat has no libtorch C++ extension ABI, "
                          "so a compiled PyTorch extension cannot be loaded." % (path,))

    def _getattr_locked(self, name):
        namespaces = object.__getattribute__(self, "_namespaces")
        if name in namespaces:
            return namespaces[name]
        base = object.__getattribute__(self, "_base")
        if base is not None:
            found, value = _try_base_getattr(base, name)
            if found:
                return value
        if name not in namespaces:
            _record_namespace(namespaces, name, _OpNamespace(name, namespaces))
        return namespaces[name]

    def __getattr__(self, name):
        return _call_locked(InstallTransaction._lock, self._getattr_locked, name)


class Library:
    _transactional_registry = True

    def __init__(self, namespace, kind, dispatch_key=""):
        self._dispatcher = _library_state()["dispatcher"]
        self.ns = str(namespace)
        self.kind, self.dispatch_key = _validate_library_init(kind, dispatch_key)

    @property
    def is_transactional(self):
        """Whether registrations through this Library participate in InstallTransaction."""
        return bool(self._transactional_registry)

    def _op(self, op_name):
        return self._dispatcher.get_or_create(self.ns, _operator_name(op_name))

    def _define_locked(self, schema, tags):
        op = self._op(schema)
        _record_op_schema(op, _format_recorded_schema("%s::%s" % (self.ns, schema)), tuple(tags))
        pending = object.__getattribute__(self._dispatcher, "_pending_ops")
        staged = pending.pop((self.ns, op.name), None)
        if staged is not None:
            tx = current_transaction()
            if tx is not None:
                tx.record(pending, (self.ns, op.name), staged, _MISSING,
                          undo=lambda: pending.__setitem__((self.ns, op.name), staged))
            for p_key, p_fn in list(staged._implementations.items()):
                if p_key not in op._implementations:
                    _record_impl(op, p_key, p_fn)
        return op.name

    def define(self, schema, alias_analysis="", *, tags=()):
        tags_tuple = _normalize_and_validate_tags(tags)
        _validate_schema_body(schema, require_name=True)
        return _call_locked(InstallTransaction._lock, self._define_locked, schema, tags_tuple)

    def _impl_locked(self, op_name, fn, key, allow_override):
        clean_name = _operator_name(op_name)
        ops = _namespace_ops(self.ns)
        target_op = (self._dispatcher._get_or_create_locked(self.ns, clean_name)
                     if (self.ns == "aten" or (ops is not None and clean_name in ops))
                     else self._dispatcher._get_or_create_pending_locked(self.ns, clean_name))
        target_op._register_impl_locked(key, fn, allow_override)

    def impl(self, op_name, fn, dispatch_key="", *, with_keyset=False, allow_override=False):
        if not callable(fn):
            raise TypeError("Library.impl expects a callable implementation")
        raw_key = dispatch_key if dispatch_key != "" else self.dispatch_key
        key = _validate_raw_dispatch_key(raw_key)
        _call_locked(InstallTransaction._lock, self._impl_locked, op_name, fn, key, allow_override)
        return None

    def _register_fake_locked(self, op_name, fn, allow_override):
        clean_name = _operator_name(op_name)
        ops = _namespace_ops(self.ns)
        if self.ns != "aten" and (ops is None or clean_name not in ops):
            raise RuntimeError("operator %s::%s does not exist" % (self.ns, clean_name))
        op = self._dispatcher._get_or_create_locked(self.ns, clean_name)
        if op._fake_impl is not None and not allow_override:
            raise RuntimeError("operator %s::%s already has a fake implementation" % (self.ns, op.name))
        _set_op_fake_impl(op, fn)

    def _register_fake(self, op_name, fn, _stacklevel=1, *, allow_override=False):
        _call_locked(
            InstallTransaction._lock, self._register_fake_locked, op_name, fn, allow_override
        )
        return None


def _namespace_ops(namespace):
    ns_obj = object.__getattribute__(_library_state()["dispatcher"], "_namespaces").get(namespace)
    return None if ns_obj is None else object.__getattribute__(ns_obj, "_ops")


def has_registered_op(namespace, name=None):
    """Return True if an operator is explicitly registered without lazily creating namespaces."""
    if name is None:
        if not isinstance(namespace, str):
            raise TypeError("operator name must be a string")
        if namespace.count("::") != 1:
            raise ValueError("operator name must have the form namespace::name")
        ns_part, op_part = namespace.split("::", 1)
    else:
        ns_part, op_part = namespace, name
    ns_name = _validate_library_ident(ns_part, "namespace", reserved=_RESERVED_NAMESPACES)
    op_name = _validate_library_ident(
        op_part, "operator name", allow_overload=True,
        reserved=_RESERVED_OPS, reserved_overloads=_RESERVED_OVERLOADS,
    )
    return _call_locked(
        InstallTransaction._lock,
        lambda: (lambda ops: ops is not None and op_name in ops)(_namespace_ops(ns_name)),
    )


def registered_ops(namespace):
    """Return a sorted tuple of operator names explicitly registered in ``namespace``."""
    _validate_library_ident(namespace, "namespace", reserved=_RESERVED_NAMESPACES)
    return _call_locked(
        InstallTransaction._lock,
        lambda: (lambda ops: () if ops is None else tuple(sorted(ops)))(_namespace_ops(namespace)),
    )


def _apply_fragment_locked(namespace, validated, ops, dispatch_key, parent, child):
    adopted_len = adopted_slots = None
    try:
        norm_dk = _device_type_to_dispatch_key(str(dispatch_key or "CompositeExplicitAutograd"))
        fragment = Library(namespace, "FRAGMENT")
        for name, schema_norm, implementation in validated:
            existing = ops.get(name) if ops is not None else None
            if existing is None or existing._schema is None:
                fragment.define(schema_norm)
            else:
                _retain_op_schema(existing)
            fragment.impl(name, implementation, dispatch_key=norm_dk)
        if parent is not None:
            adopted_slots = child._covered_slots - parent._covered_slots
            adopted_len = len(parent._entries)
            parent.adopt(child)
        child.commit()
    except BaseException:
        if adopted_len is not None and len(parent._entries) > adopted_len:
            child._entries.extend(parent._entries[adopted_len:])
            del parent._entries[adopted_len:]
            parent._covered_slots.difference_update(adopted_slots)
        if child.state == "open":
            child.rollback()
        raise


def register_fragment(namespace, operators, *, allow_existing=False, dispatch_key="",
                      conflict_message=None):
    """Atomically register ``(name, schema, impl)`` entries into a transactional FRAGMENT."""
    validated = _validate_fragment_entries(
        namespace, operators, allow_existing, dispatch_key, conflict_message)
    if not validated:
        return ()
    norm_key = _device_type_to_dispatch_key(str(dispatch_key or "CompositeExplicitAutograd"))
    with InstallTransaction._lock:
        ops = _namespace_ops(namespace)
        if ops is not None:
            for name, schema_norm, _ in validated:
                existing = ops.get(name)
                if existing is None:
                    continue
                if not allow_existing:
                    raise TransactionConflict(
                        conflict_message if conflict_message is not None
                        else "operator %s::%s is already registered" % (namespace, name))
                expected_schema = "%s::%s" % (namespace, schema_norm)
                if existing._schema is not None and existing._schema != expected_schema:
                    raise RuntimeError(
                        "operator %s::%s schema %r does not match existing schema %r"
                        % (namespace, name, expected_schema, existing._schema))
                if norm_key in existing._implementations:
                    raise RuntimeError(
                        "operator %s::%s already has an implementation for %s"
                        % (namespace, name, norm_key))
        parent = current_transaction()
        child = InstallTransaction("torch.library.register_fragment")
        with child.active():
            try:
                _apply_fragment_locked(namespace, validated, ops, dispatch_key, parent, child)
            except BaseException:
                if child.state == "open":
                    child.rollback()
                raise
    return tuple(name for name, _, _ in validated)


def _define_qualname_locked(target, name, schema, tags):
    ops = _namespace_ops(target.ns)
    existing_op = None if ops is None else ops.get(_operator_name(name))
    existing = None if existing_op is None else existing_op._schema
    if existing is not None:
        raise RuntimeError(f"operator {target.ns}::{name} already has a schema "
                           f"(already defined as {existing})")
    target._define_locked(name + schema, tags)


def define(qualname, schema, *, lib=None, tags=()):
    """Register a named operator schema with the active dispatcher."""
    if not isinstance(qualname, str) or qualname.count("::") != 1:
        raise ValueError("operator name must have the form namespace::name")
    namespace, name = qualname.split("::")
    if not namespace or not name or not isinstance(schema, str):
        raise ValueError("expected a qualified operator name and a nameless schema")
    tags_tuple = _normalize_and_validate_tags(tags)
    _validate_schema_body(schema, require_name=False)
    target = lib if lib is not None else Library(namespace, "FRAGMENT")
    _call_locked(InstallTransaction._lock, _define_qualname_locked, target, name, schema, tags_tuple)


def custom_op(name, fn=None, /, *, mutates_args, device_types=None, schema=None, tags=None):
    """Generic torch.library.custom_op registration API."""
    if not isinstance(name, str) or name.count("::") != 1:
        raise ValueError("operator name must have the form namespace::name")
    namespace, op_name = name.split("::", 1)
    if not namespace or not op_name:
        raise ValueError("operator name must have the form namespace::name")
    tags_tuple = (Tag.pt2_compliant_tag,) if tags is None else _normalize_and_validate_tags(tags)
    if device_types is None:
        reg_keys = ("CompositeExplicitAutograd",)
    else:
        dts = (device_types,) if isinstance(device_types, str) else tuple(device_types)
        reg_keys = tuple(_validate_public_dispatch_key(dt) for dt in dts)

    def decorator(implementation):
        torch_mod = _library_state()["torch_module"]
        if schema is None:
            nameless = _infer_schema(implementation, mutates_args, None, torch_mod)
        else:
            _validate_schema_body(schema, require_name=False)
            nameless = schema.strip()
        override = _integration_custom_op_overrides().get(name)
        op = _library_state()["dispatcher"].get_or_create(namespace, op_name)
        _call_locked(InstallTransaction._lock, _record_op_schema, op,
                     _format_recorded_schema(f"{namespace}::{op_name}{nameless}"), tags_tuple)
        _set_attr(op, "_is_custom_op", True)
        if override is not None:
            _set_attr(op, "_overridden_by_integration", name)
        for rk in reg_keys:
            op.register_impl(rk, override or implementation, allow_override=True)
        return _CustomOpDef(implementation, namespace, op_name, op)

    return decorator(fn) if fn is not None else decorator


class _CustomOpDef:
    """The object `torch.library.custom_op` returns from torch 2.6 on."""

    def __init__(self, implementation, namespace=None, name=None, operator=None):
        object.__setattr__(self, "_operator", operator)
        object.__setattr__(self, "_implementation", implementation)
        object.__setattr__(self, "_namespace", namespace)
        object.__setattr__(self, "_name", name)

    def __call__(self, *args, **kwargs):
        op = object.__getattribute__(self, "_operator")
        if op is not None:
            # Route direct calls through the registered operator so device
            # kernels, integration overrides, and autograd behave identically
            # to calling via torch.ops.
            return op(*args, **kwargs)
        return object.__getattribute__(self, "_implementation")(*args, **kwargs)

    def __getattr__(self, attribute):
        return getattr(object.__getattribute__(self, "_implementation"), attribute)

    def _qualname(self):
        namespace = object.__getattribute__(self, "_namespace")
        name = object.__getattribute__(self, "_name")
        return "%s::%s" % (namespace, name) if namespace and name else None

    def register_fake(self, fn):
        qualname = self._qualname()
        if qualname is not None:
            register_fake(qualname, fn)
        return fn

    def register_kernel(self, device_types, fn=None):
        qualname = self._qualname()
        if qualname is None:
            return fn if fn is not None else (lambda function: function)
        return register_kernel(qualname, device_types, fn)

    def register_autograd(self, fn, *, setup_context=None):
        qualname = self._qualname()
        if qualname is not None:
            register_autograd(qualname, fn, setup_context=setup_context)
        return fn


def _resolve_op_qualname(op):
    if isinstance(op, _RegisteredOp):
        return f"{op.namespace}::{op.name}"
    if isinstance(op, _AtenOpOverloadProxy):
        name = object.__getattribute__(op, "_name")
        ov = object.__getattribute__(op, "_overload")
        return f"aten::{name}" if ov == "default" else f"aten::{name}.{ov}"
    if isinstance(op, _AtenOpProxy):
        return f"aten::{object.__getattribute__(op, '_name')}"
    if isinstance(op, _OpOverloadPacketProxy):
        return f"{object.__getattribute__(op, '_namespace')}::{object.__getattribute__(op, 'name')}"
    if isinstance(op, _CustomOpDef):
        return op._qualname()
    return None


def register_fake(op, func=None, *, lib=None, **kwargs):
    def decorator(function):
        if isinstance(op, _RegisteredOp):
            _call_locked(
                InstallTransaction._lock, _set_op_fake_impl, op, function
            )
        else:
            qualname = op if isinstance(op, str) else _resolve_op_qualname(op)
            if isinstance(qualname, str) and "::" in qualname:
                namespace, name = qualname.split("::", 1)
                target = lib or Library(namespace, "FRAGMENT")
                target._register_fake(name, function, **kwargs)
        return function

    return decorator(func) if func is not None else decorator


def _impl_entry(qualname, dispatch_types, func=None, *, lib=None,
                allow_override=False, eager_return_fn=False):
    if not isinstance(qualname, str):
        target_lib, qualname, dispatch_types, func = qualname, dispatch_types, func, None
        lib = target_lib
    raw_keys = (dispatch_types,) if isinstance(dispatch_types, str) else tuple(dispatch_types)
    keys = tuple(_validate_public_dispatch_key(k) for k in raw_keys)

    def decorator(function):
        if "::" in qualname:
            namespace, name = qualname.split("::", 1)
            target = lib or Library(namespace, "FRAGMENT")
        elif lib is not None:
            target = lib
            name = qualname
        else:
            raise ValueError("operator name must have the form namespace::name")
        for key in keys:
            target.impl(name, function, dispatch_key=key, allow_override=allow_override)
        return function

    if func is not None:
        decorator(func)
        return func if eager_return_fn else None
    return decorator


def impl(qualname, dispatch_types, func=None, *, lib=None):
    return _impl_entry(qualname, dispatch_types, func, lib=lib)


def _register_autograd_locked(op, backward, setup_context):
    if isinstance(op, _RegisteredOp):
        target = op
    else:
        qualname = op if isinstance(op, str) else _resolve_op_qualname(op)
        if isinstance(qualname, str) and "::" in qualname:
            namespace, name = qualname.split("::", 1)
            clean_name = _operator_name(name)
            ops = _namespace_ops(namespace)
            if namespace != "aten" and (ops is None or clean_name not in ops):
                raise AttributeError(
                    "'_OpNamespace' '%s' object has no attribute '%s'" % (namespace, clean_name)
                )
            target = _library_state()["dispatcher"]._get_or_create_locked(namespace, clean_name)
        else:
            raise TypeError("register_autograd expects an operator or namespace::name")
    _set_op_autograd(target, backward, setup_context)


def register_autograd(op, backward, *, setup_context=None, lib=None):
    if not callable(backward):
        raise TypeError("register_autograd expects a callable backward")
    _call_locked(
        InstallTransaction._lock, _register_autograd_locked, op, backward, setup_context
    )
    return None

class HigherOrderOperator:
    """Metadata-only higher-order operator placeholder."""


def _annotation_identity(function):
    return function

def register_torch_dispatch(*args, **kwargs):
    return _annotation_identity

def register_vmap(*args, **kwargs):
    return _annotation_identity

def get_ctx():
    return None


_OPCHECK_EFFECT = (
    "return None from every operator-correctness check, so a user's "
    "custom-op test suite passes unconditionally whatever the operator does")
_OPCHECK_HINT = "Test the operator directly against a reference implementation."


def opcheck(*args, **kwargs):
    from ..stub_policy import unimplemented
    return unimplemented("torch.library.opcheck", _OPCHECK_EFFECT, _OPCHECK_HINT)


setattr(cast(Any, opcheck), "_jittor_unimplemented", "torch.library.opcheck")


def infer_schema(prototype_function, *, mutates_args, op_name=None):
    return _infer_schema(prototype_function, mutates_args, op_name,
                         _library_state()["torch_module"])


def register_kernel(op, device_types, func=None, *, lib=None):
    qualname = _resolve_op_qualname(op)
    if qualname is not None:
        op = qualname
    dispatch_types = "CompositeExplicitAutograd" if device_types is None else device_types
    return _impl_entry(op, dispatch_types, func, lib=lib, allow_override=True, eager_return_fn=True)


def wrap_triton(tensor):
    """torch.library.wrap_triton returns its argument in eager execution."""
    return tensor


def install_torch_library(torch_module, modules):
    """Publish stable API objects and the installation-owned dispatcher."""
    from ..functional_collectives import install_dispatcher as install_collective_dispatcher
    from .context import get_install_context
    from .fidelity import Fidelity, register_api_bindings
    from ..stub_policy import record_unimplemented
    ctx = get_install_context(torch_module)
    record_unimplemented("torch.library.opcheck", _OPCHECK_EFFECT, _OPCHECK_HINT)
    state = ctx.state.get("library_api")
    if state is None:
        dispatcher = getattr(torch_module, "ops", None)
        if not isinstance(dispatcher, _OpsDispatcher):
            dispatcher = _OpsDispatcher(dispatcher)
        state = {"dispatcher": dispatcher, "torch_module": torch_module}
        ctx.state["library_api"] = state
    library_module = ctx.registry.ensure("torch.library")
    for name in ("Library", "Tag", "define", "custom_op", "infer_schema", "register_fake",
                 "register_kernel", "impl", "register_autograd",
                 "register_torch_dispatch", "register_vmap", "opcheck", "get_ctx",
                 "wrap_triton", "has_registered_op", "registered_ops", "register_fragment"):
        setattr(library_module, name, globals()[name])
    ops_module = ctx.registry.ensure("torch._ops")
    ops_module.OpOverload = _RegisteredOp
    ops_module.OpOverloadPacket = _RegisteredOp
    ops_module.HigherOrderOperator = HigherOrderOperator
    ops_module.__all__ = ["OpOverload", "OpOverloadPacket", "HigherOrderOperator"]
    modules["torch.library"] = library_module
    modules["torch._ops"] = ops_module
    torch_module.library = library_module
    torch_module._ops = ops_module
    torch_module.ops = state["dispatcher"]
    install_collective_dispatcher(state["dispatcher"])
    torch_module.Tag = Tag
    torch_c = modules.get("torch._C")
    if torch_c is None:
        torch_c = ctx.registry.ensure("torch._C")
        torch_module._C = torch_c
    torch_c.Tag = Tag
    _install_dispatch_key_surface(torch_c)
    # torch._custom_ops: torchvision's meta registrations call `get_ctx()` from
    # this module. The names map to the library API above.
    custom_ops_module = ctx.registry.ensure("torch._custom_ops")
    for _name in ("get_ctx", "infer_schema", "custom_op", "register_fake", "impl"):
        setattr(custom_ops_module, _name, globals()[_name])
    torch_module._custom_ops = custom_ops_module
    modules["torch._custom_ops"] = custom_ops_module
    register_api_bindings(library_module, "torch.library",
                          ("Library", "Tag", "define", "custom_op", "infer_schema", "register_fake",
                           "register_kernel", "impl", "register_autograd",
                           "has_registered_op", "registered_ops", "register_fragment"),
                          Fidelity.APPROXIMATE,
                          "Context-owned dispatcher uses actual tensor CPU/CUDA/NPU backend and "
                          "native Function/Var gradient graph; fake kernels are metadata only. "
                          "Schema inference supports the documented Python annotation subset.")
    register_api_bindings(library_module, "torch.library",
                          ("register_torch_dispatch", "register_vmap", "opcheck", "get_ctx"),
                          Fidelity.UNIMPLEMENTED,
                          "Dispatch/vmap annotations do not install transforms; no fake context. "
                          "opcheck is unsupported under the configured stub policy.")
    register_api_bindings(ops_module, "torch._ops", ("OpOverload", "OpOverloadPacket"),
                          Fidelity.APPROXIMATE, "One default overload backed by the native execution graph.")
    register_api_bindings(ops_module, "torch._ops", ("HigherOrderOperator",),
                          Fidelity.UNIMPLEMENTED, "Metadata placeholder; no higher-order dispatch.")
    return library_module


def make_infer_schema(torch_module):
    """Legacy factory spelling; return the one active schema implementation."""
    from .context import get_install_context
    get_install_context(torch_module)
    return infer_schema


__all__ = ["Tag", "Library", "custom_op", "infer_schema", "register_fake",
           "register_kernel", "impl", "register_autograd", "register_torch_dispatch",
           "register_vmap", "opcheck", "get_ctx", "has_registered_op", "registered_ops",
           "register_fragment", "install_torch_library", "make_infer_schema"]
