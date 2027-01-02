"""Namespace and dispatcher containers for torch.library."""

from __future__ import absolute_import

from ..transaction import (
    InstallTransaction, _MISSING, _call_locked, current_transaction,
)
from ._aten_signatures import SIGNATURES
from ._library_aten_dispatch import _AtenOpProxy
from ._library_dispatch import _library_state, _try_base_getattr
from .library_metadata import (
    _OpOverloadPacketProxy, _record_namespace, _record_op_slot,
)


class _OpNamespace:
    def __init__(self, namespace, namespaces_dict=None, op_cls=None):
        object.__setattr__(self, "_namespace", namespace)
        object.__setattr__(self, "_namespaces_dict", namespaces_dict)
        object.__setattr__(self, "_op_cls", op_cls)
        object.__setattr__(self, "_ops", {})
        object.__setattr__(self, "_aten_proxies", {})
        object.__setattr__(self, "_packets", {})
        object.__setattr__(self, "_tx_created", False)

    def _get_or_create_locked(self, name):
        ops = object.__getattribute__(self, "_ops")
        if name not in ops:
            op_cls = object.__getattribute__(self, "_op_cls")
            _record_op_slot(ops, name, op_cls(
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
    def __init__(self, base, op_cls=None):
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_op_cls", op_cls)
        object.__setattr__(self, "_namespaces", {})
        object.__setattr__(self, "_pending_ops", {})

    def _get_or_create_pending_locked(self, namespace, name):
        pending = object.__getattribute__(self, "_pending_ops")
        slot = (namespace, name)
        op = pending.get(slot)
        if op is None:
            op_cls = object.__getattribute__(self, "_op_cls")
            op = op_cls(namespace, name, None)
            tx = current_transaction()
            if tx is not None:
                tx.record(pending, slot, _MISSING, op,
                          undo=lambda: pending.pop(slot, None) if not op._implementations else None)
            pending[slot] = op
        return op

    def _get_or_create_locked(self, namespace, name):
        namespaces = object.__getattribute__(self, "_namespaces")
        if namespace not in namespaces:
            op_cls = object.__getattribute__(self, "_op_cls")
            _record_namespace(namespaces, namespace, _OpNamespace(namespace, namespaces, op_cls=op_cls))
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
            op_cls = object.__getattribute__(self, "_op_cls")
            _record_namespace(namespaces, name, _OpNamespace(name, namespaces, op_cls=op_cls))
        return namespaces[name]

    def __getattr__(self, name):
        return _call_locked(InstallTransaction._lock, self._getattr_locked, name)
