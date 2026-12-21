# Run a Torch-based library on Jittor

When a library defines a class that inherits from `torch.nn.Module`, Python resolves that base class as soon as it executes the definition. By choosing the Torch frontend before the library loads, you can run familiar Python model code on Jittor. Here you'll try this on a small library whose model, loss function, and optimizer all refer to Torch. You'll inspect the parameters it creates and check that a training step updates them.

## Prepare the offline experiment

The six cells use CPU, NumPy, Jittor, and its matching Torch compatibility package. All inputs and library source are generated locally. Install the matching [compatibility package](../../docs/compatibility/torch-shim.en.md) and start with a fresh kernel. Activate the frontend before importing any library that uses Torch.

<!-- cell:1 -->

The string below plays the role of source shipped by a package. Defining a string does not execute its imports. Read the three entry points before continuing. `TinyNet` maps four input features to two class logits. `make_optimizer` constructs SGD from the model's parameters. `train_step` computes cross-entropy and applies one optimizer update.

<!-- cell:2 -->

## Check which frontend the library receives

Check Jittor’s version and the target API version exposed as `torch.__torch_version__`. File paths alone cannot tell you which runtime performed a computation.

<!-- cell:3 -->

Activate before executing the library source. Repeating activation in a process already using the Jittor frontend reuses its installation. If activation reports a preloaded Torch module graph, restart the kernel in the dedicated environment. Previously imported packages can retain references to upstream Torch.

<!-- cell:4 -->

Executing the source in a fresh module namespace simulates importing a package. Look at `lib.torch`, which is the object the library actually bound. Inspecting the fully qualified type of its linear weight shows which parameter class the model constructed. The frontend has a separate Torch type hierarchy, so interpret the native `isinstance` diagnostic alongside that class name.

<!-- cell:5 -->

## Verify an update

Each of the 32 input rows has four features and one integer label, either 0 or 1. The two logits per row supply the scores for those classes. Save a **copy** of the weights before training so the snapshot cannot change when the optimizer updates the model.

<!-- cell:6 -->

The largest absolute weight difference measures the update over 60 steps. Because the labels are random, classification accuracy on new samples would tell you little here. The weight comparison answers the question this experiment poses: did gradients from the library's loss reach parameters that its optimizer could update?

## Optional experiments with external packages

The offline example ends above. For a real package, identify the smallest operation you want to run and consult the project's listed upstream and framework versions in `compatibility.json`, along with the device-specific results in its support pages. Install the matching dependencies in the Jittor environment. Keep upstream PyTorch in a separate environment for reference runs. Some downstream repositories publish a package with registration hooks, while others document how to run the upstream package directly. [JittorEcosystem repositories](https://github.com/JittorEcosystem)

- **Transformers.** Start with a small configuration and check one forward pass. For generation, load both the tokenizer and model for the same checkpoint, transfer the encoded inputs to the model's device, and compare the next token with a reference. Pretrained examples require the model and tokenizer files to be cached or downloadable. [Transformers integration](https://github.com/JittorEcosystem/jittor-transformers)
- **Diffusers.** Construct a small denoiser with matching block types and channel counts. Fix a noisy image and timestep and compare a single prediction before attempting a scheduler loop. Loading a checkpoint introduces a second dependency on the serialization and weight-loading path.
- **PEFT and ms-swift.** Test an adapter on a tiny model first. Check which parameters require gradients, then compare the updated adapter weights after one training step. Consult the package's version constraints when combining libraries. [LoRA from scratch](lora.en.md)
- **MMCV and MMEngine.** A Python model built from supported Torch operations can use the frontend. A binary extension linked against libtorch also depends on PyTorch's compiled interface. It requires a compatible Jittor implementation or bridge.
- **Inference engines.** A runtime such as vLLM manages its own kernels, memory, and scheduling. Use the integration's supported deployment path and test the device and decoding mode you intend to serve. [vLLM integration](https://github.com/JittorEcosystem/jittor-vllm)

## Compare a real model with upstream PyTorch

Choose one configuration, dtype, and device. In two separate processes, load identical weights and the same input arrays. Turn off dropout for a forward comparison. Check output shapes, values, and the maximum absolute error. For a training comparison, use the same scalar loss and compare each parameter gradient and any expected input gradients before comparing an optimizer step. Matching forward outputs can still hide a disconnected gradient.

If only one model fails, reduce it to its first differing layer. If several libraries fail on the same public operation, try that operation directly through the frontend. When the failing call is a library-private helper, include the library version and adapter in your reproduction. For a first exercise, apply this procedure to `TinyNet`: share one weight matrix, bias, input batch, and label vector between environments and compare its two logits per sample before running SGD.
