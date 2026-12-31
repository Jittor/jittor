"""FSDP2 policy, state-dict, and sharding configuration types."""

import enum
from dataclasses import dataclass, field


# torch's FSDP public enums carry integer values (1, 2, ...). Accelerate and
# other callers convert plugin arguments with ``ShardingStrategy(int(v))`` and
# ``BackwardPrefetch(int(v))``, and compare the members by identity, so the
# values must be the integer member numbers. IntEnum keeps those conversions
# working and additionally allows ``int(member)``.
#
# The ``_missing_`` hooks retain the lowercase strings this shim published
# before the values were corrected, so state-dict snapshots pickled with the
# old enum (see the legacy-pickle contract in the FSDP2 structure tests)
# keep loading.
class StateDictType(enum.IntEnum):
    FULL_STATE_DICT = 1
    LOCAL_STATE_DICT = 2
    SHARDED_STATE_DICT = 3

    @classmethod
    def _missing_(cls, value):
        legacy = {
            "full": cls.FULL_STATE_DICT,
            "local": cls.LOCAL_STATE_DICT,
            "sharded": cls.SHARDED_STATE_DICT,
        }
        return legacy.get(value.lower()) if isinstance(value, str) else None


class ShardingStrategy(enum.IntEnum):
    FULL_SHARD = 1
    SHARD_GRAD_OP = 2
    NO_SHARD = 3
    HYBRID_SHARD = 4
    _HYBRID_SHARD_ZERO2 = 5

    @classmethod
    def _missing_(cls, value):
        legacy = {
            "full_shard": cls.FULL_SHARD,
            "shard_grad_op": cls.SHARD_GRAD_OP,
            "no_shard": cls.NO_SHARD,
            "hybrid_shard": cls.HYBRID_SHARD,
            "hybrid_shard_zero2": cls._HYBRID_SHARD_ZERO2,
        }
        return legacy.get(value.lower()) if isinstance(value, str) else None


class BackwardPrefetch(enum.IntEnum):
    BACKWARD_PRE = 1
    BACKWARD_POST = 2

    @classmethod
    def _missing_(cls, value):
        legacy = {"backward_pre": cls.BACKWARD_PRE, "backward_post": cls.BACKWARD_POST}
        return legacy.get(value.lower()) if isinstance(value, str) else None


class CPUOffload:
    def __init__(self, offload_params=False):
        self.offload_params = bool(offload_params)


class _Config:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class StateDictConfig(_Config):
    def __init__(self, offload_to_cpu=False):
        super().__init__(offload_to_cpu=bool(offload_to_cpu))


class OptimStateDictConfig(_Config):
    def __init__(self, offload_to_cpu=True):
        super().__init__(offload_to_cpu=bool(offload_to_cpu))


class FullStateDictConfig(StateDictConfig):
    def __init__(self, offload_to_cpu=False, rank0_only=False):
        super().__init__(offload_to_cpu=bool(offload_to_cpu))
        self.rank0_only = bool(rank0_only)


class LocalStateDictConfig(StateDictConfig):
    def __init__(self, offload_to_cpu=False):
        super().__init__(offload_to_cpu=bool(offload_to_cpu))


class ShardedStateDictConfig(LocalStateDictConfig):
    def __init__(self, offload_to_cpu=False, _use_dtensor=False):
        super().__init__(offload_to_cpu=offload_to_cpu)
        self._use_dtensor = bool(_use_dtensor)


class FullOptimStateDictConfig(OptimStateDictConfig):
    def __init__(self, offload_to_cpu=True, rank0_only=False):
        super().__init__(offload_to_cpu=bool(offload_to_cpu))
        self.rank0_only = bool(rank0_only)


class LocalOptimStateDictConfig(OptimStateDictConfig):
    def __init__(self, offload_to_cpu=False):
        super().__init__(offload_to_cpu=bool(offload_to_cpu))


class ShardedOptimStateDictConfig(LocalOptimStateDictConfig):
    def __init__(self, offload_to_cpu=True, _use_dtensor=False):
        super().__init__(offload_to_cpu=offload_to_cpu)
        self._use_dtensor = bool(_use_dtensor)


@dataclass
class StateDictSettings:
    state_dict_type: StateDictType
    state_dict_config: StateDictConfig
    optim_state_dict_config: OptimStateDictConfig


class OptimStateKeyType(enum.Enum):
    PARAM_NAME = "param_name"
    PARAM_ID = "param_id"


class FlatParameter:
    def __new__(cls, data=None, requires_grad=True, *args, **kwargs):
        if data is not None:
            from ..torch.nested import _torch_make_parameter
            return _torch_make_parameter(data, requires_grad=requires_grad)
        return object.__new__(cls)

    def __init__(self, data=None, requires_grad=True, *args, **kwargs):
        self.data = data
        self.requires_grad = requires_grad


@dataclass(frozen=True)
class MixedPrecisionPolicy:
    param_dtype: object = None
    reduce_dtype: object = None
    output_dtype: object = None
    cast_forward_inputs: bool = True


def _ignored_modules():
    # The frontend publishes its BatchNorm class after importing this module.
    import jittor as jt
    from ..torch.tensor_state import compatibility_owner

    return (compatibility_owner(jt).nn.BatchNorm,)


@dataclass
class MixedPrecision:
    param_dtype: object = None
    reduce_dtype: object = None
    buffer_dtype: object = None
    keep_low_precision_grads: bool = False
    cast_forward_inputs: bool = False
    cast_root_forward_inputs: bool = True
    _module_classes_to_ignore: tuple = field(default_factory=_ignored_modules)


@dataclass
class OffloadPolicy:
    pass


@dataclass
class CPUOffloadPolicy(OffloadPolicy):
    pin_memory: bool = True


class NoOffloadPolicy(OffloadPolicy):
    pass


class DataParallelMeshDims:
    def __init__(self, shard=None, replicate=None):
        self.shard = shard
        self.replicate = replicate
        self.shard_names = tuple(() if shard is None else
                                 (shard if isinstance(shard, (tuple, list)) else (shard,)))
        self.replicate_names = tuple(() if replicate is None else
                                     (replicate if isinstance(replicate, (tuple, list))
                                      else (replicate,)))


class UnshardHandle:
    def __init__(self, module=None):
        self.module = module

    def wait(self):
        return None


_EXPORTS = (
    "StateDictType",
    "ShardingStrategy",
    "BackwardPrefetch",
    "CPUOffload",
    "_Config",
    "StateDictConfig",
    "OptimStateDictConfig",
    "FullStateDictConfig",
    "LocalStateDictConfig",
    "ShardedStateDictConfig",
    "FullOptimStateDictConfig",
    "LocalOptimStateDictConfig",
    "ShardedOptimStateDictConfig",
    "StateDictSettings",
    "OptimStateKeyType",
    "FlatParameter",
    "MixedPrecisionPolicy",
    "MixedPrecision",
    "OffloadPolicy",
    "CPUOffloadPolicy",
    "NoOffloadPolicy",
    "DataParallelMeshDims",
    "UnshardHandle",
)
