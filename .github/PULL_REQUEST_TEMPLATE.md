## 修改摘要 / Summary

目标分支 / Base branch `Jittor/jittor:master` · [贡献指南](https://github.com/Jittor/jittor/blob/master/CONTRIBUTING.md) · [Contributing](https://github.com/Jittor/jittor/blob/master/CONTRIBUTING.en.md)

<!-- 说明问题、预期行为、实现范围和兼容性影响。如有破坏性变更，请给出迁移步骤。
Describe the problem, expected behavior, scope, and compatibility impact. Include migration steps for breaking changes. -->

关联问题 / Related issues <!-- 如适用 / If applicable, e.g. Fixes #123 -->

## 修改范围 / Scope

- [ ] 核心引擎 / Core engine
- [ ] 后端 / Backends (CUDA, ACL, ROCm, CPU, Corex)
- [ ] PyTorch 兼容层 / `jittor-compat`
- [ ] 双语文档 / Bilingual documentation
- [ ] 测试与工具 / Tests and tooling

## 验证结果 / Test results

<!-- 填写实际运行的命令、环境、设备和结果。说明跳过、失败或待验证的项目及原因。
List commands, environment, devices, and results. Explain any skips, failures, or pending checks. -->

## 提交前检查 / Pre-submission checks

- [ ] 修改后运行核心测试或定向回归测试 / Ran `python tools/run_test_suite.py --tier core` or focused regression tests
- [ ] 提 PR 前运行冒烟测试 / Ran `python tools/run_test_suite.py --tier smoke` before opening the PR
- [ ] `bash tools/check_repo_layout.sh`
- [ ] `python tools/build/generate_manifest.py --check`
- [ ] `JITTOR_TORCH_SHIM=1 PYTHONPATH=python python -m pytest -q tests/structure python/jittor/compat/tests/structure`

### 按改动范围勾选 / Check where applicable

- [ ] 公共行为变更已补定向回归测试 / Added regression tests for public behavior changes
- [ ] 已在 CPU 和受影响的加速设备上实际执行目标计算，确认无 CPU 回退 / Ran the affected operations on CPU and relevant accelerators and verified no CPU fallback
- [ ] 文档或链接已通过 `python tools/docs/check_links.py`，中英文页面已同步并纳入目录 / Checked links and updated both `X.md` and `X.en.md` with matching `toctree` entries
- [ ] 修改的 C++ 编译单元在 CUDA 和 CPU-only 配置下均无新增告警 / Verified no new warnings in changed C++ units in both CUDA and CPU-only builds
