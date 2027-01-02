# 开发与维护

[返回目录](../index.md) · [English](index.en.md)

本节面向修改框架、扩展设备支持或编写文档的贡献者。如果你在训练模型，请先查[使用指南](../guides/index.md)。遇到程序报错请从[调试](../guides/debugging.md)开始。

## 第一次贡献

- [怎样贡献代码和文档](contributing.md)
- [整体架构与运行原理](architecture-overview.md)
- [仓库布局](repository-layout.md)
- [源码架构与模块边界](source-architecture.md)
- [测试体系](testing/test-system.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

contributing
architecture-overview
repository-layout
source-architecture
testing/test-system
```
-->

## 实现算子和设备后端

如果不需要修改框架源码，只是编写用户侧自定义算子，先看[自定义算子开发指南](../notes/runtime/custom-operators.md)。

- [构建和运行时变量参考](runtime/environment-reference.md)
- [原生运行时、状态与提交](runtime/native-runtime.md)
- [原生存储布局契约](runtime/storage-layout.md)
- [算子注册、分派与后端回退](runtime/operator-dispatch.md)
- [JIT 算子源码契约](runtime/jit-operator-source.md)
- [后端构建与运行时资源](backends/backend-build.md)
- [ACL 后端契约](backends/acl-backend-contracts.md)
- [静态图回放与训练步捕获](runtime/static-graph-replay.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

runtime/environment-reference
runtime/native-runtime
runtime/storage-layout
runtime/operator-dispatch
runtime/jit-operator-source
backends/backend-build
backends/acl-backend-contracts
runtime/static-graph-replay
```
-->

## 维护 Torch 兼容层

- [Torch 兼容的分层架构：一套计算图，多个前端](compatibility/torch-architecture.md)
- [Torch 前端的归属与 dtype 边界](compatibility/frontend-boundaries.md)
- [PyTorch 调用如何快速下沉为 IR：关键技术点](compatibility/torch-lowering.md)
- [Torch 安装事务](compatibility/install-transactions.md)
- [Torch 兼容原则](compatibility/principles.md)
- [怎样说明第三方库的支持范围](testing/downstream-scorecards.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

compatibility/torch-architecture
compatibility/frontend-boundaries
compatibility/torch-lowering
compatibility/install-transactions
compatibility/principles
testing/downstream-scorecards
```
-->

## 设计测试和定位错误

- [数值、梯度与覆盖证据](testing/test-evidence.md)
- [测试隔离、跳过与完成判据](testing/test-isolation.md)
- [JIT 缓存与测试耗时诊断](testing/jit-cache.md)
- [错误分级](runtime/error-categories.md)
- [异步错误诊断契约](runtime/async-error-diagnostics.md)
- [NPU 缺陷与性能记录模板](testing/npu-validation-templates.md)
- [排查编译卡住或异常退出](known-issues/parallel-compiler-segfault.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

testing/test-evidence
testing/test-isolation
testing/jit-cache
runtime/error-categories
runtime/async-error-diagnostics
testing/npu-validation-templates
known-issues/parallel-compiler-segfault
```
-->
