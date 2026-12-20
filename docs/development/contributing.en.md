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

## Publishing a tutorial or an API reference

Keep executable cells in `examples/notebooks/<topic>.md`. Refer to them in `<topic>.en.md` with a separate `<!-- cell:1 -->` line for each cell in order, including optional ones. Use a relative Markdown link to another lesson in the same language. Register both page entries in `docs/tutorials` and their index, plus the course in the examples README. Sphinx generates both language pages and downloads. Run each lesson from a clean kernel. Check optional device and network steps separately.

For a detailed reference add both languages under `docs/api/reference`. Start with the fully qualified name as the H1, include a signature and a standalone `<!-- implementation -->` marker, then a Parameters table in signature order. Link it from the owning module and its toctree. Builds compare the table with the installed package and locate the implementation, binding or type declaration. A reference to a declaration alone does not identify a kernel.

## Check the published CUDA examples

The default tutorial downloads run offline on CPU. For cells marked only `cuda` and `skip-execution`, the site also creates a CUDA edition. This edition runs the common setup and those GPU cells, leaving network and interactive extensions as reading cells. Make the accelerator step check its result and actual placement. Use a clean kernel to run the notebook from the beginning.

On a machine with NVIDIA drivers, the CUDA toolkit and the installed packages, add `--run-cuda` to `tools/docs/check_build.py` when checking your own HTML build. The checker compares both language editions with the original code cells, then executes one copy of each verified CUDA script in a separate process and temporary directory. Failure to compile or missing hardware should fail the run. For documentation changes, also check the offline version on a CPU-only installation.
