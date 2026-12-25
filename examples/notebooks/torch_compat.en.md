# Train a model with the PyTorch API on Jittor

If you already have a training loop written with `torch.nn` and `torch.optim`, you can run it through Jittor's Torch frontend. Here you'll train a network to recover a straight line from synthetic data. Along the way you'll check the shapes of its predictions and inspect a gradient before and after clearing it.

The first four cells run on CPU in a fresh Python process with Jittor and its matching Torch compatibility package installed. They need no training files or model downloads. The final three cells are optional and have additional requirements. [Installation guide](https://cg.cs.tsinghua.edu.cn/jittor/assets/docs/latest/getting-started/installation.en.html)

## Choose the frontend before importing the model

Call `activate()` before importing `torch` or any package that imports it. Python modules can keep references to the objects they imported. If a notebook has already loaded upstream PyTorch, restart its kernel and start here.

<!-- cell:1 -->

The cell selects CPU execution and prints two versions. By default, `torch.__version__` identifies the Jittor release. The compatibility frontend exposes its target PyTorch API version as `torch.__torch_version__`. A version comparison in an existing script may need the latter.

For an application that imports Torch before your code gains control, deploy the Torch import entry points in its dedicated environment with `jittor-torch-shim`. Check the deployment with `jittor-torch-shim --check`, then start the application in a fresh process. The notebook uses explicit activation so you can see exactly where the frontend is selected.

## Follow one batch through the network

Read the shape `(4, 3)` as four samples with three features each. A linear layer acts on the last dimension. Predict the shapes printed by the two models before you run the cell.

<!-- cell:2 -->

The first model maps three features to two, producing `(4, 2)`. The second maps through eight hidden features to one output, producing `(4, 1)`. Keeping the batch dimension makes it possible to compare one prediction per sample against a target column.

<!-- cell:3 -->

Here a new model receives eight scalar inputs. Squaring its outputs and taking their mean gives one scalar from which `backward()` can compute gradients. Inspecting the first layer's weight confirms a gradient reached it. After `zero_grad()`, the check accepts either an absent gradient or a tensor of zeros. This cell inspects gradients without applying an optimizer update.

## Fit a line

Each batch contains 32 pairs satisfying `y = 3x + 2`. The model receives only the inputs. Mean squared error measures the discrepancy between the predictions and the target column. Each iteration clears previous gradients, computes the loss, differentiates it, and calls `step()` to update the weights. Keep this sequence when using the Torch frontend.

<!-- cell:4 -->

The assertion compares the first and last batch losses. A decrease shows the network made progress on this task. To inspect what it learned, evaluate it at inputs 0, 0.5, and 1 under `torch.no_grad()` and compare the predictions with 2, 3.5, and 5. Use a tensor of shape `(3, 1)` to supply three single-feature samples.

## Optional CUDA examples

The next cell moves the model and both input and target to CUDA. Run it only in an environment configured for real CUDA execution with bfloat16 support. The CPU setup above explicitly selects CPU, so configure the CUDA run before constructing the model. Autocast chooses the arithmetic precision for eligible operations. Compute the loss in FP32, then call backward and step outside autocast. BF16 usually needs no gradient scaling. The reported scalar is the loss for this one synthetic batch.

<!-- cell:5 -->

Use the same inputs for inference after the update. Evaluation mode and gradient recording are separate controls. Check the shape and device of the result before copying the first three predictions to the CPU.

<!-- cell:6 -->

The last example repeats one inference step on a CUDA batch of shape `(32, 256)`. A function wrapped with `torch.compile(..., mode="reduce-overhead")` can capture a repeated step when the shapes and execution path are stable. Inspect the runner's statistics after synchronization to see what happened in your run. Calling `invalidate()` discards the captured state.

<!-- cell:7 -->

## Move on to an existing script

Start with a small batch and inspect the first layer, prediction, loss, and gradient as you did here. Keep model classes and tensor creation within the same frontend. If you need to move weights between a native model and its Torch-style counterpart, check the parameter names and values after loading. [Migrate a PyTorch training script](torch_compat_migration.en.md)
