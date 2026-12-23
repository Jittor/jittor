"""Inspectable frontend settings for consumers of torch._inductor.config.

These options hold configuration only. Jittor does not run Inductor.
"""
from types import SimpleNamespace as _SimpleNamespace

custom_should_partition_ops = []
max_autotune_gemm_search_space = "DEFAULT"
_config = {}
triton = _SimpleNamespace(cudagraphs=False)
