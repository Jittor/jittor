# 怎样贡献代码和文档

[返回目录](index.md) · [English](contributing.en.md)

开始前阅读[贡献指南](https://github.com/Jittor/jittor/blob/master/CONTRIBUTING.md)和[行为准则](https://github.com/Jittor/jittor/blob/master/CODE_OF_CONDUCT.md)。遇到行为问题，先准备一个只依赖必要软件包的小例子，说明输入、预期、实际结果和运行环境。

## 修改源码

1. 按[架构图](architecture-overview.md)找到负责这项行为的模块。确定是通用计算问题还是前端接口差异。
2. 为原来的失败情况添加回归测试，再改实现。核对结果、类型、梯度和设备。
3. 按[测试体系](testing/test-system.md)选择范围。提交变更时附上测试结果和未覆盖的平台。

## 修改文档

中文页与同目录下的 `.en.md` 英文页配对。导航使用同语言相对链接，新页面也要加入对应语言的隐藏目录。先写用户要完成的任务，再给出可独立运行的代码和判断结果的方法。

API 说明维护在 `docs/api/descriptions.tsv`。同义名称可以共用一行。若返回值不同，请写全限定名，例如 `torch.argmax`。`apilist` 通过已安装的包查找签名，`autopublicmodule` 还保留 `inventory.json` 中的稳定链接。新增入口应在两种前端的独立环境中核对。

下面的检查从仓库根目录运行。完整构建使用贡献指南中的 docs 环境，安装核心和兼容层后构建两种语言。检查侧栏、搜索、翻译链接和函数锚点。

```bash
python tools/docs/check_links.py
python tools/docs/check_governance.py
```

## 增加教程或 API 详情页

把可执行单元放在 `examples/notebooks/<主题>.md`。在对应的 `.en.md` 里单独用一行 `<!-- cell:1 -->` 引用第一个代码单元，依次引用全部单元，包括选做部分。课程之间使用同语言的相对链接。在 `docs/tutorials` 添加两种语言的入口页、在目录里登记，并更新示例目录。Sphinx 构建网页和下载文件。每课在空白内核中从头运行，设备和联网步骤分别验证。

详细参考页放在 `docs/api/reference` 下。一级标题写完整限定名，依次给出签名、单独一行 `<!-- implementation -->` 标记和按签名排列的参数表。模块页正文和目录都要能找到它。构建会核对参数表并链接到已安装版本对应的实现、绑定或类型声明。类型声明只能帮助理解调用方式，不代表算子实现。

## 验证 CUDA 版下载文件

默认下载版可以在 CPU 上离线运行。仅带 `cuda` 和 `skip-execution` 两个标签的单元还会进入 CUDA 版。该版本会运行基础步骤和这些 GPU 练习，联网与交互扩展仍作为阅读单元。设备练习应断言结果和实际存储位置。下载 Notebook 后，在新内核中从头执行。

在装有 NVIDIA 驱动、CUDA 工具链及项目依赖的机器上，用 `tools/docs/check_build.py` 检查本次生成的 HTML 时增加 `--run-cuda`。检查器会对照原始代码单元核验两个语言版本，然后将每课同一份 CUDA 脚本放在独立的临时目录和进程中运行一次。无法编译或缺少设备时应报告失败。修改教程时还要在纯 CPU 环境复验离线版本。
