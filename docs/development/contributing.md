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
