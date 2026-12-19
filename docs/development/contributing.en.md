# Contributing code and documentation

[Contents](index.en.md) · [中文](contributing.md)

Start with the [contribution guide](https://github.com/Jittor/jittor/blob/master/CONTRIBUTING.md) and [code of conduct](https://github.com/Jittor/jittor/blob/master/CODE_OF_CONDUCT.md). For a behavior change, provide a small reproducer with inputs, expected and actual results and the environment.

## Changing code

1. Use the [architecture diagram](architecture-overview.en.md) to find the implementation. Distinguish shared computation from frontend differences.
2. Add a regression for the failing case before fixing it. Check values, dtype, gradients and placement.
3. Choose a [test scope](testing/test-system.en.md) and report results and untested platforms in the pull request.

## Changing docs

Pair each Chinese page with an adjacent `.en.md` translation. Keep relative links and hidden navigation in the same language. Describe the task, give a self-contained example and explain how to check the result.

Maintain API descriptions in `docs/api/descriptions.tsv`. Aliases can share a row. Use qualified names such as `torch.argmax` when return values differ. `apilist` inspects installed signatures. `autopublicmodule` also preserves stable links from `inventory.json`. Check both frontends in separate processes.

Run the following checks at the repository root. For full builds use the docs environment in the contribution guide, with both packages installed. Check navigation, search, translations and API anchors.

```bash
python tools/docs/check_links.py
python tools/docs/check_governance.py
```
