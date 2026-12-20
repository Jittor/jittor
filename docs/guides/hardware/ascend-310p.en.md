# Inference on Ascend 310P

[Contents](../index.en.md) · [中文](ascend-310p.md)

Partial support. Follow the [ACL setup](ascend-910b.en.md) for drivers and CANN and install the operator package for 310P. Prefer FP16 weights and inputs for inference. Replace BF16 settings from training systems.

| Symptom | Action |
| --- | --- |
| Model uses BF16 | The matrix unit lacks BF16. Convert to FP16 on load and check for overflow. |
| FP32 matmul or convolution fails | If reduced internal precision is acceptable, enable `jt.flags.acl_allow_hf32`. Compare with an FP32 reference, especially for positional encoding and long sequences. |
| Operator missing | Check the chip, operator package, shape and dtype. Retry with a supported combination. |

For generation, check the first output on fixed inputs before increasing sequence length and cache size. Disable gradients and measure peak memory. The model file size alone excludes working buffers.
