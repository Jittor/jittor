"""Bilingual function notes and reproducible examples for the NN reference.

Each example is shared only by the explicitly listed call sites. The builder
checks the argument list against the installed interface, and the integration
test executes every rendered spelling in its own frontend.
"""

NATIVE = ("jittor.nn", "jittor.nn.functional")
TORCH = ("torch.nn.functional",)
BOTH = NATIVE + TORCH
EXAMPLES = {}

FEATURES = ("浮点张量，逐个处理每个元素，输入可以有任意形状。",
            "Floating tensor of any shape. Each element is processed independently.")
SAME = ("返回与输入形状相同的张量。", "Returns a tensor with the input shape.")
NO_WRITE = ("兼容参数。当前实现不保证原地写入，请接收返回值。",
            "Compatibility option. An in-place update is not guaranteed. Use the return value.")
WRITE = ("设为 True 时原地更新输入。需要保留输入或反向传播要读取旧值时使用 False。",
         "True updates the input in place. Leave it False if you need the original values for backward or reuse.")
LOW = ("输出下限，不应大于 max_val。", "Lower bound, no greater than max_val.")
HIGH = ("输出上限，不应小于 min_val。", "Upper bound, no smaller than min_val.")


def _add(name, explanation, inputs, expected, parameters, *, options=None, modules=BOTH, result=SAME):
    options = options or {}
    if not set(inputs).isdisjoint(options) or not (inputs.keys() | options.keys()) <= parameters.keys():
        raise ValueError("Check argument names for " + name)
    for module in modules:
        qualified = module + "." + name
        if qualified in EXAMPLES:
            raise ValueError("Duplicate example for " + qualified)
        if module in TORCH:
            lines = ["from jittor.compat.shim import activate", "activate()", "import torch",
                     "import torch.nn.functional as F", ""]
            tensor = 'torch.tensor({}, dtype=torch.float32, device="cpu")'
        else:
            lines = ["import jittor as jt", "import {} as F".format(module), "", "jt.flags.use_cuda = 0"]
            tensor = 'jt.array({}, dtype="float32")'
        for arg, values in inputs.items():
            lines.append("{} = {}".format(arg, tensor.format(values)))
        args = list(inputs) + ["{}={!r}".format(arg, val) for arg, val in options.items()]
        lines += ["result = F.{}({})".format(name, ", ".join(args)), "print(result.tolist())"]
        EXAMPLES[qualified] = dict(parameters=parameters, explanation=explanation,
                                   result=result, code="\n".join(lines), expected=expected)


# Piecewise activations. Examples include both sides of each boundary.
_add("relu", ("保留正数，负数和零输出 0。负半轴上的输入梯度为零。",
              "Keep positive values and map the rest to zero. Negative inputs receive zero gradient."),
     {"x": [-2, 0, 3]}, [0, 0, 3], {"x": FEATURES, "inplace": NO_WRITE})

_add("relu6", ("把输入限制在 [0, 6]。与 ReLU 相比，较大的正值也会被截断。",
               "Clamp values to [0, 6]. This also caps large positive activations."),
     {"x": [-1, 0, 4, 6, 9]}, [0, 0, 4, 6, 6], {"x": FEATURES})

_add("leaky_relu", ("正半轴保持不变。负半轴乘以指定斜率，让负输入也能收到梯度。",
                    "Keep positive values and scale negative ones so a gradient can pass on the negative side."),
     {"x": [-4, 0, 2]}, [-1, 0, 2],
     {"x": FEATURES,
      "scale": ("负半轴的斜率。通常选取较小的正数。", "Slope for negative values, usually a small positive number."),
      "inplace": NO_WRITE,
      "negative_slope": ("仅限关键字。给定时优先于 scale。", "Keyword only. When supplied, overrides scale.")},
     options={"negative_slope": 0.25})

_add("prelu", ("与固定负斜率的激活函数相比，weight 可以参与训练。下面两列分别使用 0.25 和 0.5。",
               "The negative slope can be trained. The two columns below use slopes 0.25 and 0.5."),
     {"x": [[-4, -4], [3, 1]], "weight": [0.25, 0.5]}, [[-1, -2], [3, 1]],
     {"x": ("常用形状为 (N, C, …)，第 1 轴是通道。", "Typically (N, C, …), with channels on axis one."),
      "weight": ("浮点张量。一个值供所有通道共享，或用长度为 C 的向量逐通道设置。",
                 "A floating tensor with one shared value or a vector of length C for separate slopes.")})

_add("elu", ("正数不变。负值按 alpha × (exp(x) − 1) 变换，远离零时趋近 −alpha。",
             "Positive values pass through. Negative values follow alpha × (exp(x) − 1), approaching −alpha."),
     {"x": [-1, 0, 1]}, [-1.264241118, 0, 1],
     {"x": FEATURES, "alpha": ("负半轴的缩放系数。", "Scale on the negative side.")},
     options={"alpha": 2.0})

_add("celu", ("负半轴按 alpha × (exp(input / alpha) − 1) 计算，在原点与正半轴平滑连接。",
              "The negative branch uses alpha × (exp(input / alpha) − 1) and joins the positive branch smoothly at zero."),
     {"input": [-2, 0, 1]}, [-1.264241118, 0, 1],
     {"input": FEATURES, "alpha": ("控制弯曲程度，通常为正数，不能为零。",
                                    "Controls curvature. Typically positive, never zero."),
      "inplace": WRITE}, options={"alpha": 2.0}, modules=TORCH)

_add("selu", ("使用固定缩放系数的 ELU。正输入也会乘以约 1.0507。",
              "A scaled ELU with fixed constants. Positive inputs are also scaled by about 1.0507."),
     {"input": [-1, 0, 1]}, [-1.1113307388, 0, 1.0507009874],
     {"input": FEATURES, "inplace": WRITE}, modules=TORCH)

_add("threshold", ("严格大于阈值时保留原值。等于阈值时也会替换。",
                   "Keep only values strictly above the threshold. Equality triggers replacement too."),
     {"input": [-2, 0, 1]}, [-1, -1, 1],
     {"input": FEATURES, "threshold": ("比较阈值。", "Cutoff for comparison."),
      "value": ("小于或等于阈值时写入的数值。", "Replacement for values at or below the cutoff."),
      "inplace": WRITE}, options={"threshold": 0.0, "value": -1.0}, modules=TORCH)

for _modules, _params, _input in (
        (NATIVE, {"x": FEATURES, "min_val": LOW, "max_val": HIGH}, "x"),
        (TORCH, {"input": FEATURES, "min_val": LOW, "max_val": HIGH, "inplace": WRITE}, "input")):
    _add("hardtanh", ("在上下限之间保持输入值，超出时取离它最近的边界。区间之外的梯度为零。",
                      "Keep values between the bounds and clip the rest. Gradients vanish outside the interval."),
         {_input: [-3, -1, 0, 1, 3]}, [-2, -1, 0, 1, 2], _params,
         options={"min_val": -2.0, "max_val": 2.0}, modules=_modules)

_add("hardsigmoid", ("将 x / 6 + 0.5 限制在 [0, 1]，因此 −3 和 3 分别对应 0 和 1。",
                     "Clip x / 6 + 0.5 to [0, 1]. The endpoints −3 and 3 map to zero and one."),
     {"x": [-4, -3, 0, 3, 4]}, [0, 0, 0.5, 1, 1], {"x": FEATURES})

_add("hardswish", ("计算 x × hardsigmoid(x)。绝对值小于 3 时，输出是 x 的二次函数。",
                   "Compute x × hardsigmoid(x). Between −3 and 3 the output is quadratic in x."),
     {"x": [-4, -1, 0, 1, 4]}, [0, -0.333333333, 0, 0.666666667, 4], {"x": FEATURES})

# Smooth activations.
_add("sigmoid", ("计算 1 / (1 + exp(−x))。适合多个标签分别判断，输出不要求总和为 1。",
                 "Compute 1 / (1 + exp(−x)). Use for independent labels. The outputs need not sum to one."),
     {"x": [-2, 0, 2]}, [0.119202922, 0.5, 0.880797078], {"x": FEATURES})

for _name, _input, _modules in (("log_sigmoid", "x", BOTH), ("logsigmoid", "input", TORCH)):
    _add(_name, ("计算 sigmoid 的自然对数。直接计算对数形式可避免先把很小的概率舍入为零。",
                 "Compute the natural log of the sigmoid directly to avoid rounding a tiny probability to zero first."),
         {_input: [-100, 0, 2]}, [-100, -0.693147181, -0.126928011], {_input: FEATURES}, modules=_modules)

_add("silu", ("计算 x × sigmoid(x)。负数会衰减，较大的正数接近原值。",
              "Compute x × sigmoid(x). Negative values are attenuated and large positive values pass almost unchanged."),
     {"x": [-2, 0, 2]}, [-0.238405844, 0, 1.761594156], {"x": FEATURES, "inplace": NO_WRITE})

_add("gelu", ("默认计算 x × Φ(x)，Φ 是标准正态分布的累积分布函数。加载预训练权重时沿用训练时的近似方式。",
              "The default computes x × Φ(x) using the standard normal CDF. Match the approximation used for pretrained weights."),
     {"x": [-1, 0, 1]}, [-0.158655254, 0, 0.841344746],
     {"x": FEATURES, "approximate": ("'none' 使用正态分布公式，'tanh' 使用双曲正切近似。",
                                     "'none' uses the normal CDF and 'tanh' uses a hyperbolic tangent approximation.")})

_add("mish", ("计算 x × tanh(softplus(x))。输出可为负，正值较大时接近输入。",
              "Compute x × tanh(softplus(x)). Outputs can be negative and approach the input for large positive values."),
     {"x": [-1, 0, 1]}, [-0.303401461, 0, 0.865098388], {"x": FEATURES, "inplace": NO_WRITE})

_add("softplus", ("计算 log(1 + exp(beta × x)) / beta。可用于给需要正值的参数作平滑变换。",
                  "Compute log(1 + exp(beta × x)) / beta, a smooth transformation for positive parameters."),
     {"x": [-1, 0, 2]}, [0.063464006, 0.346573590, 2.0],
     {"x": FEATURES,
      "beta": ("正的斜率系数。越大越接近 ReLU。", "Positive slope factor. Higher values approach ReLU."),
      "threshold": ("beta × x 超过此值时直接返回 x，以免指数溢出。",
                    "Above this cutoff for beta × x, return x directly to avoid exponential overflow.")},
     options={"beta": 2.0, "threshold": 3.0})

_add("softsign", ("计算 x / (1 + |x|)。输出平滑地趋近于 −1 和 1。",
                  "Compute x / (1 + |x|). The result approaches −1 and 1 smoothly."),
     {"x": [-3, 0, 3]}, [-0.75, 0, 0.75], {"x": FEATURES})

_add("tanh", ("双曲正切将实数映射到 −1 与 1 之间。输入绝对值很大时，梯度接近零。",
              "The hyperbolic tangent maps real values between −1 and 1. Large magnitudes give small gradients."),
     {"input": [-1, 0, 1]}, [-0.761594156, 0, 0.761594156], {"input": FEATURES}, modules=TORCH)

# Axes and normalization.
SCORES = ("未归一化的浮点分数，通常为 (N, C) 或 (N, T, C)。",
          "Unnormalized floating scores, often shaped (N, C) or (N, T, C).")
AXIS = ("沿该轴分组计算。类别在最后一维时显式指定 dim=-1。",
        "Axis along which to group scores. Pass dim=-1 when classes come last.")
AUTO_AXIS = ("沿该轴分组。默认对 0、1、3 维输入选轴 0，其余选轴 1。建议显式指定类别轴。",
             "Group along this axis. The default selects axis zero for ranks 0, 1 and 3, otherwise one. Specify the class axis explicitly.")
STACK = ("兼容参数，不改变数值结果。", "Compatibility argument with no effect on the numerical result.")
DTYPE = ("先把输入转为此类型再计算。省略时沿用输入类型。",
         "Cast before computing. Omit to keep the input dtype.")
LOG = ("True 时返回自然对数概率。", "True returns natural log probabilities.")
_DATA = [[0, 0], [0, 1]]
for _name, _note, _expected, _native_args, _axis in (
        ("softmax", ("对每组分数取指数再除以组内总和。每一行是一个独立的概率分布。",
                     "Exponentiate and divide by the sum along the chosen axis. Each row below is a separate distribution."),
         [[0.5, 0.5], [0.268941421, 0.731058579]], {"x": SCORES, "dim": AUTO_AXIS, "log": LOG}, AXIS),
        ("log_softmax", ("直接计算对数概率，避免先把较小的概率舍入到零再取对数。可作为负对数似然损失的输入。",
                         "Compute log probabilities directly to avoid rounding small probabilities to zero first. Use with negative log likelihood."),
         [[-0.69314718, -0.69314718], [-1.31326169, -0.31326169]], {"x": SCORES, "dim": AUTO_AXIS}, AUTO_AXIS)):
    _add(_name, _note, {"x": _DATA}, _expected, _native_args, options={"dim": -1}, modules=NATIVE)
    _add(_name, _note, {"input": _DATA}, _expected,
         {"input": SCORES, "dim": _axis, "_stacklevel": STACK, "dtype": DTYPE},
         options={"dim": -1}, modules=TORCH)

_add("softmin", ("等价于对负分数取 softmax。常用于将距离转换为权重，距离越小权重越大。",
                 "Softmax of the negated scores. For distances, a smaller value gets a larger weight."),
     {"input": _DATA}, [[0.5, 0.5], [0.731058579, 0.268941421]],
     {"input": SCORES, "dim": AXIS, "_stacklevel": STACK,
      "dtype": ("当前版本未应用此参数。请先把输入转成需要的浮点类型。",
                "This version ignores dtype. Convert the input to the intended floating dtype first.")},
     options={"dim": -1}, modules=TORCH)

_add("normalize", ("每个向量除以它的 p 范数与 eps 中的较大值。默认按欧氏长度归一化。",
                   "Divide each vector by the larger of its p-norm and eps. The default uses Euclidean length."),
     {"input": [[3, 4], [0, 0]]}, [[0.6, 0.8], [0, 0]],
     {"input": ("包含向量的浮点张量。", "Floating tensor of vectors."),
      "p": ("范数的阶。1 表示绝对值之和，2 表示欧氏长度。",
            "Norm order. One gives the absolute sum and two gives Euclidean length."),
      "dim": ("构成每个向量的轴。对二维输入，dim=1 逐行处理。",
              "Vector axis. For a matrix, dim=1 normalizes each row."),
      "eps": ("分母下限，需在计算精度下保持正值。", "Lower bound on the divisor. Choose a positive representable value.")},
     options={"dim": 1})

_add("cosine_similarity", ("比较方向。非零向量同向时为 1，正交时为 0，反向时为 −1。",
                           "Compare directions. Nonzero vectors pointing in the same, perpendicular and opposite directions give 1, 0 and −1."),
     {"x1": [[1, 0], [0, 1], [1, 2]], "x2": [[2, 0], [2, 0], [-1, -2]]}, [1, 0, -1],
     {"x1": ("第一组浮点向量。", "First set of floating vectors."),
      "x2": ("第二组浮点向量，形状须能与 x1 广播。",
             "Second set of vectors with a shape broadcastable with x1."),
      "dim": ("沿该轴计算内积和长度。", "Axis for the dot product and vector lengths."),
      "eps": ("每个向量长度的下限，用于避免零除。", "Floor for each vector length to avoid division by zero.")},
     options={"dim": 1},
     result=("输出形状为广播后的形状去掉 dim 轴。", "The result has the broadcast shape with the specified axis removed."))

_add("glu", ("沿指定轴平分为 a 和 b，返回 a × sigmoid(b)。示例的两个门值均为 0.5。",
             "Split into two equal parts a and b and return a × sigmoid(b). Both gates below are 0.5."),
     {"input": [[4, -2, 0, 0]]}, [[2, -1]],
     {"input": ("浮点张量，至少一维。", "Floating tensor with at least one axis."),
      "dim": ("拆分轴，长度必须为偶数。负数从末轴开始计数。", "Split axis of even length. Negative indices count from the end.")},
     result=("拆分轴长度减半，其余轴不变。", "The split axis is halved. Other sizes stay the same."))

_LINEAR = ("对每个输入向量计算 input × weightᵀ + bias。权重和偏置由调用方传入。",
           "Compute input × weightᵀ + bias for each input vector using caller-supplied parameters.")
for _modules, _arg in ((NATIVE, "x"), (TORCH, "input")):
    _add("linear", _LINEAR,
         {_arg: [[2, 3], [-1, 4]], "weight": [[2, -1], [0, 1]], "bias": [1, -1]},
         [[2, 2], [-5, 3]],
         {_arg: ("末轴长度为输入特征数 I，前面可有多个批次轴。",
                 "The last axis has I input features. Any leading axes are batch axes."),
          "weight": ("形状 (O, I)，每一行定义一个输出特征。", "Shape (O, I), one row per output feature."),
          "bias": ("形状 (O,) 的可选偏置，省略时不做平移。", "Optional bias of shape (O,). Omit to skip the offset.")},
         modules=_modules, result=("返回形状 (..., O) 的张量，保留输入的所有前导轴。",
                                  "Returns a tensor of shape (..., O), preserving all leading axes."))

_add("flatten", ("按逻辑元素顺序把一段相邻的轴合成一维。保留批次轴时指定 start_dim=1。",
                 "Combine adjacent axes in logical element order. Use start_dim=1 to keep the batch axis."),
     {"input": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]}, [[1, 2, 3, 4], [5, 6, 7, 8]],
     {"input": ("要展平的张量。", "Tensor to flatten."),
      "start_dim": ("第一个合并的轴，包含该轴。", "First axis to merge, inclusive."),
      "end_dim": ("最后一个合并的轴，包含该轴。−1 表示末轴。", "Last axis to merge, inclusive. −1 means the final axis.")},
     options={"start_dim": 1},
     result=("合并轴的长度等于各轴长度之积。其他轴不变。", "The merged size is the product of the selected sizes. Other axes are unchanged."))

_PROBABILITY = ("丢弃概率，范围 [0, 1]。训练时 p=1 输出全零。",
                "Drop probability in [0, 1]. At p=1, training returns all zeros.")
_DROPOUT = ("训练时随机置零，p < 1 时保留值除以 1 − p。验证时显式指定 training=False。",
            "Randomly zero elements during training and divide survivors by 1 − p for p < 1. Pass training=False for evaluation.")
_add("dropout", _DROPOUT, {"x": [[1, 2]]}, [[1, 2]],
     {"x": FEATURES, "p": _PROBABILITY,
      "is_train": ("原生接口默认 False，即不丢弃。", "Native default is False, disabling dropout."),
      "training": ("显式提供时覆盖 is_train。", "Overrides is_train when supplied.")},
     options={"p": 0.5, "training": False}, modules=NATIVE)
_add("dropout", _DROPOUT, {"input": [[1, 2]]}, [[1, 2]],
     {"input": FEATURES, "p": _PROBABILITY,
      "training": ("默认 True。在 forward 里可传入 self.training。",
                   "Defaults to True. In forward, pass self.training to follow the module mode."),
      "inplace": WRITE}, options={"p": 0.5, "training": False}, modules=TORCH)

# Regression losses. Show individual contributions before reduction.
_PREDICTIONS = ("模型的浮点预测值。", "Floating-point predictions.")
_TARGETS = ("目标值。与预测保持相同形状，避免意外广播。",
            "Target values. Match the prediction shape to avoid unintended broadcasting.")
_REDUCTION = ("'none' 保留每个位置的损失，'sum' 求和，'mean' 对所有元素求平均。",
              "'none' keeps all terms, 'sum' adds them, and 'mean' averages over all elements.")
_TERMS = ("不归约时形状与同形输入一致。求和或平均返回单值张量。",
          "For matching inputs, unreduced terms retain the input shape. Sum and mean return a single value.")
for _name, _note, _expected in (
        ("l1_loss", ("取误差的绝对值，大误差的惩罚随距离线性增长。",
                     "Take absolute errors. The penalty grows linearly with distance."), [0.5, 3.0]),
        ("mse_loss", ("取误差的平方，大误差对平均损失影响更大。",
                      "Square each error. Large errors have more influence on the mean."), [0.25, 9.0])):
    _add(_name, _note, {"output": [1.5, 7], "target": [1, 4]}, _expected,
         {"output": _PREDICTIONS, "target": _TARGETS, "reduction": _REDUCTION},
         options={"reduction": "none"}, result=_TERMS)
_add("huber_loss", ("设绝对误差为 d。d 小于 delta 时损失为 d² / 2，否则为 delta × (d − delta / 2)。",
                    "For absolute error d below delta, the loss is d² / 2. Otherwise it is delta × (d − delta / 2)."),
     {"input": [1.5, 7], "target": [1, 4]}, [0.125, 4.0],
     {"input": _PREDICTIONS, "target": _TARGETS, "reduction": _REDUCTION,
      "delta": ("切换到线性惩罚的阈值，必须为正。", "Positive threshold for switching to the linear penalty.")},
     options={"delta": 2.0, "reduction": "none"}, result=_TERMS)
