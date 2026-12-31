from ._attributes import attribute_program, code_program
import jittor as jt


def _upsample_cmd(name, inputs, output_dtype, output_shape, attr_code, cuda_grad_src=None):
    from ._code import acl_code

    return acl_code(
        name,
        inputs,
        output_shapes=[output_shape],
        output_dtypes=[output_dtype],
        attr_code=attr_code,
        cuda_grad_src=cuda_grad_src or [],
    )[0]


class UpsampleNearest2dACL:
    def __call__(self, input, output_size):
        if input.ndim != 4:
            raise ValueError("nearest 2-D upsample expects a 4-D input")
        output_size = tuple(int(size) for size in output_size)
        if len(output_size) != 2 or any(size <= 0 for size in output_size):
            raise ValueError("output_size must contain two positive dimensions")

        self.input_shape = tuple(int(size) for size in input.shape)
        self.output_size = output_size
        output_shape = self.input_shape[:2] + output_size
        attr_code = self._attr_code()
        return _upsample_cmd(
            "UpsampleNearest2d",
            [input],
            input.dtype,
            output_shape,
            attr_code,
            cuda_grad_src=[
                code_program(
                    [
                        "\n// aclop\nUpsampleNearest2dBackwardOpRunner op;\nop.add(dout, true);\nop.add(out0, false);\n",
                        self._attr_code("UpsampleNearest2dBackward"),
                        "\nop.run();\n",
                    ]
                )
            ],
        )

    def _attr_code(self, name="UpsampleNearest2d"):
        return attribute_program(
            name,
            {
                "outputSize": list(self.output_size),
                "inputSize": list(self.input_shape),
            },
        )



_UPSAMPLE_BILINEAR_PROGRAMS = {}
_UPSAMPLE_BILINEAR_PROGRAM_LIMIT = 256


def _upsample_bilinear_program(input_shape, output_size, align_corners, no_grad):
    key = (input_shape, output_size, bool(align_corners), bool(no_grad))
    prog = _UPSAMPLE_BILINEAR_PROGRAMS.get(key)
    if prog is None:
        from ._code import acl_program

        if len(_UPSAMPLE_BILINEAR_PROGRAMS) >= _UPSAMPLE_BILINEAR_PROGRAM_LIMIT:
            _UPSAMPLE_BILINEAR_PROGRAMS.clear()
        attrs = {
            "outputSize": list(output_size),
            "inputSize": list(input_shape),
            "alignCorners": bool(align_corners),
        }
        grad_src = []
        if not no_grad:
            bwd_attr = attribute_program("UpsampleBilinear2dBackward", attrs)
            grad_src = [
                code_program(
                    [
                        "\n// aclop\nUpsampleBilinear2dBackwardOpRunner op;\nop.add(dout, true);\nop.add(out0, false);\n",
                        bwd_attr,
                        "\nop.run();\n",
                    ]
                )
            ]
        attr_code = attribute_program("UpsampleBilinear2d", attrs)
        prog = acl_program(
            "UpsampleBilinear2d",
            1,
            1,
            attr_code=attr_code,
            cuda_grad_src=grad_src,
        )
        _UPSAMPLE_BILINEAR_PROGRAMS[key] = prog
    return prog


class UpsampleBilinear2dACL:
    """Size-based bilinear resize with either corner alignment and native backward."""

    def __call__(self, input, output_size, align_corners=False):
        if input.ndim != 4:
            raise ValueError("bilinear 2-D upsample expects a 4-D input")
        no_grad = bool(getattr(jt.flags, "no_grad", 0))
        if not no_grad and str(input.dtype).replace("torch.", "") == "bfloat16":
            return self(input.cast("float32"), output_size, align_corners).cast("bfloat16")
        output_size = tuple(int(size) for size in output_size)
        if len(output_size) != 2 or any(size <= 0 for size in output_size):
            raise ValueError("output_size must contain two positive dimensions")
        from ._code import acl_emit

        in_shape = tuple(int(s) for s in input.shape)
        prog = _upsample_bilinear_program(in_shape, output_size, align_corners, no_grad)
        return acl_emit(prog, [input], [input.dtype], [in_shape[:2] + output_size])[0]


class UpsampleBicubic2dACL(UpsampleNearest2dACL):
    """Half-pixel bicubic resize for the explicitly admitted inference subset."""

    def __call__(self, input, output_size):
        if not getattr(jt.flags, "no_grad", 0):
            raise RuntimeError("ACL bicubic resize currently requires no_grad")
        if input.ndim != 4:
            raise ValueError("bicubic 2-D upsample expects a 4-D input")
        output_size = tuple(int(size) for size in output_size)
        if len(output_size) != 2 or any(size <= 0 for size in output_size):
            raise ValueError("output_size must contain two positive dimensions")
        self.input_shape = tuple(int(size) for size in input.shape)
        self.output_size = output_size
        return _upsample_cmd(
            "UpsampleBicubic2d", [input], input.dtype,
            self.input_shape[:2] + output_size,
            self._attr_code("UpsampleBicubic2d"),
        )
