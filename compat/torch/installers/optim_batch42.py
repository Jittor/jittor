"""Torch optimizer and scheduler compatibility fixes for issue batch 42."""

import math
from numbers import Real

import jittor as jt

from ..optimizer_api import _torch_post_step, _update_preserve_dtype
from ..context import get_install_context


def _check_nonnegative(name, value, message):
    if value < 0:
        raise ValueError(message.format(value))


def _validate_sgd(lr, momentum, weight_decay):
    _check_nonnegative("lr", lr, "Invalid learning rate: {}")
    _check_nonnegative("momentum", momentum, "Invalid momentum value: {}")
    _check_nonnegative("weight_decay", weight_decay, "Invalid weight_decay value: {}")


def _validate_adam(lr, betas, eps, weight_decay):
    _check_nonnegative("lr", lr, "Invalid learning rate: {}")
    _check_nonnegative("weight_decay", weight_decay, "Invalid weight_decay value: {}")
    for index, beta in enumerate(betas):
        if beta < 0 or beta >= 1:
            raise ValueError("Invalid beta parameter at index %d: %s" % (index, beta))
    if eps < 0:
        raise ValueError("Invalid epsilon value: %s" % eps)


def install_optimizer_validation(optim):
    """Add PyTorch's fail-fast hyperparameter checks to existing frontends."""
    if getattr(optim, "_batch42_validation_installed", False):
        return
    for name in ("SGD",):
        cls = getattr(optim, name, None)
        if cls is None:
            continue
        original = cls.__init__
        def sgd_init(self, params, lr=1e-3, momentum=0, dampening=0,
                     weight_decay=0, nesterov=False, *args, _original=original, **kwargs):
            _validate_sgd(lr, momentum, weight_decay)
            return _original(self, params, lr, momentum, dampening, weight_decay,
                             nesterov, *args, **kwargs)
        sgd_init.__module__ = original.__module__
        cls.__init__ = sgd_init
    for name in ("Adam", "AdamW"):
        cls = getattr(optim, name, None)
        if cls is None:
            continue
        original = cls.__init__
        def adam_init(self, params, lr=1e-3, *args, _original=original, _name=name, **kwargs):
            positional = ("betas", "eps", "weight_decay", "amsgrad")
            values = dict(kwargs)
            for key, value in zip(positional, args):
                values.setdefault(key, value)
            betas = values.get("betas", (0.9, 0.999))
            eps = values.get("eps", 1e-8)
            weight_decay = values.get("weight_decay", 0.01 if _name == "AdamW" else 0)
            _validate_adam(lr, betas, eps, weight_decay)
            return _original(self, params, lr, *args, **kwargs)
        adam_init.__module__ = original.__module__
        cls.__init__ = adam_init
    optim._batch42_validation_installed = True


def _params_and_grads(group):
    params = group.get("params", ())
    grads = group.get("grads")
    if grads is None:
        grads = [getattr(p, "_torch_grad", None) for p in params]
    return params, grads


def _state_buffer(param):
    return jt.zeros_like(param).stop_grad()


def _make_class(name, base, updater, state_init, defaults_builder):
    class Algorithm(base):
        def __init__(self, params, **kwargs):
            defaults = defaults_builder(kwargs)
            base.__init__(self, params, defaults.get("lr"))
            self._batch42_defaults = dict(defaults)
            self._batch42_state = {}
            self._batch42_steps = {}
            for group in self.param_groups:
                for key, value in defaults.items(): group.setdefault(key, value)
                for param in group["params"]:
                    state = state_init(param)
                    if name == "Adafactor" and param.ndim > 1:
                        state = (jt.zeros(param.shape[:-1] + (1,)).stop_grad(),
                                 jt.zeros(param.shape[:-2] + (1, param.shape[-1])).stop_grad(), None)
                    self._batch42_state[id(param)] = state
                    self._batch42_steps[id(param)] = 0

        def add_param_group(self, group):
            base.add_param_group(self, group)
            group = self.param_groups[-1]
            for key, value in self._batch42_defaults.items():
                group.setdefault(key, value)
            for param in group["params"]:
                self._batch42_state[id(param)] = state_init(param); self._batch42_steps[id(param)] = 0

        def state_dict(self):
            return _batch42_state_dict(self, self._batch42_names)

        def load_state_dict(self, state_dict):
            _batch42_load_state_dict(self, state_dict, self._batch42_names)

        def step(self, closure=None):
            loss = closure() if closure is not None else None
            self.pre_step(None)
            for group in self.param_groups:
                params, grads = _params_and_grads(group)
                for index, (param, grad) in enumerate(zip(params, grads)):
                    if grad is None or not getattr(param, "requires_grad", True):
                        continue
                    state = self._batch42_state[id(param)]
                    step = self._batch42_steps[id(param)] + 1; self._batch42_steps[id(param)] = step
                    updater(param, grad, state, group, step)
            _torch_post_step()
            return loss

    Algorithm.__name__ = name
    Algorithm.__module__ = "torch.optim"
    Algorithm._batch42_algorithm_name = name
    Algorithm._batch42_names = {
        "Adadelta": ("square_avg", "acc_delta"), "Adamax": ("exp_avg", "exp_inf"),
        "ASGD": ("ax", "mu", "eta"), "NAdam": ("exp_avg", "exp_avg_sq", "mu_product"),
        "RAdam": ("exp_avg", "exp_avg_sq"), "SparseAdam": ("exp_avg", "exp_avg_sq"),
        "Adafactor": ("row_var", "col_var", "variance"),
    }.get(name, ())
    return Algorithm


def _batch42_state_dict(self, names):
    groups = []; ids = {}; next_id = 0
    for group in self.param_groups:
        out = {k: v for k, v in group.items() if not k.startswith("_batch42") and k not in ("grads", "param_steps")}
        params = []
        for p in group["params"]: ids[id(p)] = next_id; params.append(next_id); next_id += 1
        out["params"] = params; groups.append(out)
    state = {}; algorithm = getattr(self, "_batch42_algorithm_name", "")
    for group in self.param_groups:
        for p in group["params"]:
            values = self._batch42_state[id(p)]; entry = {}
            step = self._batch42_steps[id(p)]
            if algorithm == "SparseAdam": entry["step"] = step
            else: entry["step"] = jt.array(float(step), dtype="float32").stop_grad()
            if algorithm == "Adafactor":
                if len(values) == 1: entry["variance"] = values[0]
                else: entry["row_var"], entry["col_var"] = values[:2]
            else:
                for key, value in zip(names, values):
                    if key in ("mu", "eta", "mu_product"):
                        value = jt.array(float(value[0] if isinstance(value, list) else value), dtype="float32").stop_grad()
                    if value is not None: entry[key] = value
            state[ids[id(p)]] = entry
    return {"state": state, "param_groups": groups}

def _batch42_load_state_dict(self, saved, names):
    algorithm = getattr(self, "_batch42_algorithm_name", "")
    for group, saved_group in zip(self.param_groups, saved["param_groups"]):
        for key, value in saved_group.items():
            if key != "params": group[key] = value
        for p, pid in zip(group["params"], saved_group["params"]):
            entry = saved["state"].get(pid, {})
            step = entry.get("step", 0); self._batch42_steps[id(p)] = int(float(step.item())) if hasattr(step, "item") else int(step)
            if algorithm == "Adafactor":
                if "variance" in entry: values = (entry["variance"],)
                else: values = (entry.get("row_var"), entry.get("col_var"), None)
            else:
                values = []
                for key in names:
                    value = entry.get(key)
                    if key in ("mu", "eta", "mu_product") and value is not None:
                        value = [float(value.item()) if hasattr(value, "item") else float(value)]
                    values.append(value)
                values = tuple(values)
            self._batch42_state[id(p)] = values


def _adadelta_update(p, g, st, group, step):
    rho = group.get("rho", 0.9); eps = group.get("eps", 1e-6)
    if group.get("weight_decay", 0): g = g + p * group["weight_decay"]
    square, acc = st
    square_new = rho * square + (1 - rho) * g * g
    delta = jt.sqrt(acc + eps) / jt.sqrt(square_new + eps) * g
    acc_new = rho * acc + (1 - rho) * delta * delta
    _update_preserve_dtype(square, square_new); _update_preserve_dtype(acc, acc_new)
    _update_preserve_dtype(p, p - group["lr"] * delta)


def _adamax_update(p, g, st, group, step):
    b1, b2 = group.get("betas", (0.9, 0.999)); eps = group.get("eps", 1e-8)
    if group.get("weight_decay", 0): g = g + p * group["weight_decay"]
    m, u = st
    m_new = b1 * m + (1 - b1) * g
    u_new = jt.maximum(b2 * u, g.abs() + eps)
    _update_preserve_dtype(m, m_new); _update_preserve_dtype(u, u_new)
    lr = group["lr"] / (1 - b1 ** step)
    _update_preserve_dtype(p, p - lr * m / u)


def _asgd_update(p, g, st, group, step):
    lambd = group.get("lambd", 1e-4); alpha = group.get("alpha", 0.75); t0 = group.get("t0", 1e6)
    if group.get("maximize", False): g = -g
    if group.get("weight_decay", 0): g = g + p * group["weight_decay"]
    ax, mu_state, eta_state = st
    eta = group["lr"] / (1 + lambd * group["lr"] * step) ** alpha
    mu = 1.0 / max(1.0, step - t0)
    p_new = p * (1 - lambd * eta) - eta * g
    ax_new = p_new if mu == 1.0 else ax + mu * (p_new - ax)
    _update_preserve_dtype(p, p_new); _update_preserve_dtype(ax, ax_new)
    mu_state[0] = mu; eta_state[0] = eta


def _nadam_update(p, g, st, group, step):
    b1, b2 = group.get("betas", (0.9, 0.999)); eps = group.get("eps", 1e-8)
    decay = group.get("weight_decay", 0)
    if decay: g = g + p * decay
    m, v, product = st
    mu = b1 * (1 - 0.5 * 0.96 ** (step * group.get("momentum_decay", 4e-3)))
    mu_next = b1 * (1 - 0.5 * 0.96 ** ((step + 1) * group.get("momentum_decay", 4e-3)))
    product[0] *= mu
    _update_preserve_dtype(m, b1 * m + (1 - b1) * g)
    _update_preserve_dtype(v, b2 * v + (1 - b2) * g * g)
    product_next = product[0] * mu_next
    denom = jt.sqrt(v / (1 - b2 ** step)) + eps
    value = p - group["lr"] * (mu_next * m / (1 - product_next) + (1 - mu) * g / (1 - product[0])) / denom
    _update_preserve_dtype(p, value)


def _radam_update(p, g, st, group, step):
    b1, b2 = group.get("betas", (0.9, 0.999)); eps = group.get("eps", 1e-8)
    if group.get("weight_decay", 0): g = g + p * group["weight_decay"]
    m, v = st
    _update_preserve_dtype(m, b1 * m + (1 - b1) * g)
    _update_preserve_dtype(v, b2 * v + (1 - b2) * g * g)
    rho_inf = 2 / (1 - b2) - 1
    rho = rho_inf - 2 * step * b2 ** step / (1 - b2 ** step)
    if rho > 5:
        rect = math.sqrt((rho - 4) * (rho - 2) * rho_inf / ((rho_inf - 4) * (rho_inf - 2) * rho))
        value = p - group["lr"] * rect * m / (1 - b1 ** step) / (jt.sqrt(v) + eps)
    else:
        value = p - group["lr"] * m / (1 - b1 ** step)
    _update_preserve_dtype(p, value)


def _sparse_adam_update(p, g, st, group, step):
    # SparseAdam masks moment and parameter writes to materialized gradient entries.
    if getattr(g, "is_sparse", False) and hasattr(g, "to_dense"):
        g = g.to_dense()
    if group.get("maximize", False): g = -g
    b1, b2 = group.get("betas", (0.9, 0.999)); eps = group.get("eps", 1e-8)
    m, v = st
    mask = (g != 0)
    m_new = b1 * m + (1 - b1) * g
    v_new = b2 * v + (1 - b2) * g * g
    _update_preserve_dtype(m, jt.where(mask, m_new, m))
    _update_preserve_dtype(v, jt.where(mask, v_new, v))
    denom = jt.sqrt(v) / math.sqrt(1 - b2 ** step) + eps
    update = (m / (1 - b1 ** step)) / denom
    _update_preserve_dtype(p, jt.where(mask, p - group["lr"] * update, p))


def _adafactor_update(p, g, st, group, step):
    eps = group.get("eps", (None, 1e-3)); eps1 = eps[0]; eps1 = 0.0 if eps1 is None else eps1
    eps2 = eps[1]; beta2 = 1 - step ** group.get("beta2_decay", -0.8)
    d = group.get("d", 1.0); decay = group.get("weight_decay", 0.0)
    if group.get("maximize", False): g = -g
    if p.ndim > 1:
        row, col, variance = st
        row_new = beta2 * row + (1 - beta2) * (g * g).mean(dim=-1, keepdims=True)
        col_new = beta2 * col + (1 - beta2) * (g * g).mean(dim=-2, keepdims=True)
        _update_preserve_dtype(row, row_new); _update_preserve_dtype(col, col_new)
        normalizer = row.mean(dim=-2, keepdims=True)
        variance_value = row * col / jt.maximum(normalizer, eps1)
    else:
        variance = st[0]
        variance_value = beta2 * variance + (1 - beta2) * g * g
        _update_preserve_dtype(variance, variance_value)
    rms = float((p * p).mean() ** 0.5)
    lr = group.get("lr")
    rho = min(lr, 1.0 / math.sqrt(step)) if lr is not None else 1.0 / math.sqrt(step)
    alpha = max(eps2, rms) * rho
    update = g / (jt.sqrt(variance_value) + eps1)
    update_rms = float((update * update).mean() ** 0.5)
    if update_rms > d: update = update * (d / update_rms)
    if decay: _update_preserve_dtype(p, p * (1 - lr * decay))
    _update_preserve_dtype(p, p - alpha * update)


def _install_missing_optimizers(optim, base):
    defaults = {
        "Adadelta": {"lr": 1.0, "rho": 0.9, "eps": 1e-6, "weight_decay": 0},
        "Adamax": {"lr": 2e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0},
        "ASGD": {"lr": 1e-2, "lambd": 1e-4, "alpha": 0.75, "t0": 1e6, "weight_decay": 0},
        "NAdam": {"lr": 2e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0, "momentum_decay": 4e-3},
        "RAdam": {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0},
        "SparseAdam": {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8},
        "Adafactor": {"lr": None, "beta2_decay": -0.8, "eps": (1e-30, 1e-3), "weight_decay": 0},
    }
    specs = {
        "Adadelta": (_adadelta_update, lambda p: (_state_buffer(p), _state_buffer(p))),
        "Adamax": (_adamax_update, lambda p: (_state_buffer(p), _state_buffer(p))),
        "ASGD": (_asgd_update, lambda p: (_state_buffer(p), [1.0], [0.0])),
        "NAdam": (_nadam_update, lambda p: (_state_buffer(p), _state_buffer(p), [1.0])),
        "RAdam": (_radam_update, lambda p: (_state_buffer(p), _state_buffer(p))),
        "SparseAdam": (_sparse_adam_update, lambda p: (_state_buffer(p), _state_buffer(p))),
        "Adafactor": (_adafactor_update, lambda p: ((_state_buffer(p), _state_buffer(p), None) if p.ndim > 1 else (_state_buffer(p),))),
    }
    for name, values in defaults.items():
        current = getattr(optim, name, None)
        if current is not None and not getattr(current, "_torch_unsupported_name", None):
            continue
        updater, state_init = specs[name]
        def build(kwargs, values=values):
            result = dict(values); result.update(kwargs); return result
        setattr(optim, name, _make_class(name, base, updater, state_init, build))


def _install_lbfgs(optim, base):
    cls = getattr(optim, "LBFGS", None)
    if cls is None:
        return
    if getattr(cls, "_batch42_lbfgs", False):
        return
    original_init = cls.__init__
    def init(self, params, lr=1.0, max_iter=20, max_eval=None, tolerance_grad=1e-7,
             tolerance_change=1e-9, history_size=100, line_search_fn=None):
        original_init(self, params, lr)
        self.max_iter = max_iter; self.max_eval = max_eval or max_iter * 5
        self.tolerance_grad = tolerance_grad; self.tolerance_change = tolerance_change
        self.history_size = history_size; self.line_search_fn = line_search_fn
    def state_dict(self):
        internal = dict(getattr(self, "_batch42_lbfgs_state", {})); state = {}
        g = get_install_context(jt).target_namespace
        tensor = lambda value: g.tensor(value, dtype=g.float32)
        for key, value in internal.items():
            if key == "al" and self.line_search_fn == "strong_wolfe":
                continue
            out_key = {"h_diag": "H_diag", "prev_grad": "prev_flat_grad"}.get(key, key)
            if key in ("d", "prev_grad") and value is not None: value = tensor(value)
            elif key in ("old_dirs", "old_stps"): value = [tensor(v) for v in value]
            elif key == "ro": value = [tensor(v) for v in value]
            elif key == "h_diag": value = tensor(value)
            state[out_key] = value
        return {"state": {0: state}, "param_groups": [{"params": [0], "lr": self.lr,
                "max_iter": self.max_iter, "max_eval": self.max_eval,
                "tolerance_grad": self.tolerance_grad, "tolerance_change": self.tolerance_change,
                "history_size": self.history_size, "line_search_fn": self.line_search_fn}]}

    def load_state_dict(self, state_dict):
        self._batch42_lbfgs_state = dict(state_dict.get("state", {}).get(0, {})); state = self._batch42_lbfgs_state
        if "H_diag" in state: state["h_diag"] = state.pop("H_diag")
        if "prev_flat_grad" in state: state["prev_grad"] = state.pop("prev_flat_grad")
        for key in ("d", "prev_grad"):
            if hasattr(state.get(key), "tolist"): state[key] = state[key].tolist()
        for key in ("old_dirs", "old_stps", "ro"):
            state[key] = [v.tolist() if hasattr(v, "tolist") else v for v in state.get(key, [])]
        if hasattr(state.get("h_diag"), "item"): state["h_diag"] = state["h_diag"].item()
        group = state_dict.get("param_groups", [{}])[0]
        for key in ("lr", "max_iter", "max_eval", "tolerance_grad", "tolerance_change", "history_size", "line_search_fn"):
            if key in group: setattr(self, key, group[key])

    def step(self, closure):
        if closure is None: raise RuntimeError("LBFGS requires a closure")
        params = [p for pg in self.param_groups for p in pg["params"]]
        state = getattr(self, "_batch42_lbfgs_state", None)
        if state is None:
            state = {"n_iter": 0, "old_dirs": [], "old_stps": [], "ro": [], "h_diag": 1.0,
                     "prev_grad": None, "prev_loss": None, "d": None, "t": None, "func_evals": 0, "al": [None] * self.history_size}
            self._batch42_lbfgs_state = state
        def flat_grad(): return [float(v) for p in params for v in getattr(p, "_torch_grad", p.grad).reshape((-1,)).numpy()]
        def set_values(values):
            offset = 0
            with jt.no_grad():
                for p in params:
                    n = int(p.numel()); p.update(jt.array(values[offset:offset+n]).reshape(p.shape)); offset += n
        def values(): return [float(v) for p in params for v in p.detach().reshape((-1,)).numpy()]
        def _cubic_interp(x1, f1, g1, x2, f2, g2, bounds=None):
            if bounds is not None:
                xmin_b, xmax_b = bounds
            else:
                xmin_b, xmax_b = (x1, x2) if x1 <= x2 else (x2, x1)
            if x1 == x2:
                return xmin_b
            d1 = g1 + g2 - 3.0 * (f1 - f2) / (x1 - x2)
            d2_sq = d1 * d1 - g1 * g2
            if d2_sq >= 0.0:
                d2 = math.sqrt(d2_sq)
                if x1 <= x2:
                    min_pos = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2.0 * d2)) if (g2 - g1 + 2.0 * d2) != 0.0 else 0.5 * (x1 + x2)
                else:
                    min_pos = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2.0 * d2)) if (g1 - g2 + 2.0 * d2) != 0.0 else 0.5 * (x1 + x2)
                return min(max(min_pos, xmin_b), xmax_b)
            return 0.5 * (xmin_b + xmax_b)

        def _strong_wolfe(x0, t_init, d_vec, f0, g0, gtd0, eval_budget, c1=1e-4, c2=0.9, max_ls=25):
            d_norm = max((abs(v) for v in d_vec), default=0.0)
            ls_evals = 0
            def eval_at(step_t):
                nonlocal ls_evals
                if ls_evals >= eval_budget:
                    return None
                set_values([a + step_t * b for a, b in zip(x0, d_vec)])
                with jt.enable_grad():
                    f_val = float(closure())
                ls_evals += 1
                g_val = flat_grad()
                return f_val, g_val, sum(a * b for a, b in zip(g_val, d_vec))
            t = t_init
            res = eval_at(t)
            if res is None:
                return f0, list(g0), 0.0, ls_evals
            f_new, g_new, gtd_new = res
            t_prev, f_prev, g_prev, gtd_prev = 0.0, f0, list(g0), gtd0
            done = False
            bracket, bracket_f, bracket_g, bracket_gtd = None, None, None, None
            ls_iter = 0
            while ls_iter < max_ls:
                if f_new > (f0 + c1 * t * gtd0) or (ls_iter > 0 and f_new >= f_prev):
                    bracket = [t_prev, t]; bracket_f = [f_prev, f_new]
                    bracket_g = [g_prev, g_new]; bracket_gtd = [gtd_prev, gtd_new]
                    break
                if abs(gtd_new) <= -c2 * gtd0:
                    done = True
                    break
                if gtd_new >= 0.0:
                    bracket = [t_prev, t]; bracket_f = [f_prev, f_new]
                    bracket_g = [g_prev, g_new]; bracket_gtd = [gtd_prev, gtd_new]
                    break
                if ls_evals >= eval_budget:
                    break
                min_step = t + 0.01 * (t - t_prev)
                max_step = t * 10.0
                tmp = t
                t = _cubic_interp(t_prev, f_prev, gtd_prev, t, f_new, gtd_new, bounds=(min_step, max_step))
                t_prev, f_prev, g_prev, gtd_prev = tmp, f_new, g_new, gtd_new
                res = eval_at(t)
                if res is None:
                    t = t_prev
                    break
                f_new, g_new, gtd_new = res
                ls_iter += 1
            if bracket is None and not done:
                bracket = [0.0, t]; bracket_f = [f0, f_new]
                bracket_g = [list(g0), g_new]; bracket_gtd = [gtd0, gtd_new]
            insuf_progress = False
            low_pos, high_pos = (0, 1) if (bracket is not None and bracket_f[0] <= bracket_f[1]) else (1, 0)
            while not done and ls_iter < max_ls and ls_evals < eval_budget:
                if abs(bracket[1] - bracket[0]) * d_norm < self.tolerance_change:
                    break
                t = _cubic_interp(bracket[0], bracket_f[0], bracket_gtd[0],
                                  bracket[1], bracket_f[1], bracket_gtd[1])
                eps_b = 0.1 * (max(bracket) - min(bracket))
                if min(max(bracket) - t, t - min(bracket)) < eps_b:
                    if insuf_progress or t >= max(bracket) or t <= min(bracket):
                        t = max(bracket) - eps_b if abs(t - max(bracket)) < abs(t - min(bracket)) else min(bracket) + eps_b
                        insuf_progress = False
                    else:
                        insuf_progress = True
                else:
                    insuf_progress = False
                res = eval_at(t)
                if res is None:
                    break
                f_new, g_new, gtd_new = res
                ls_iter += 1
                if f_new > (f0 + c1 * t * gtd0) or f_new >= bracket_f[low_pos]:
                    bracket[high_pos] = t; bracket_f[high_pos] = f_new
                    bracket_g[high_pos] = g_new; bracket_gtd[high_pos] = gtd_new
                    low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)
                else:
                    if abs(gtd_new) <= -c2 * gtd0:
                        done = True
                    elif gtd_new * (bracket[high_pos] - bracket[low_pos]) >= 0.0:
                        bracket[high_pos] = bracket[low_pos]; bracket_f[high_pos] = bracket_f[low_pos]
                        bracket_g[high_pos] = bracket_g[low_pos]; bracket_gtd[high_pos] = bracket_gtd[low_pos]
                    bracket[low_pos] = t; bracket_f[low_pos] = f_new
                    bracket_g[low_pos] = g_new; bracket_gtd[low_pos] = gtd_new
            if not done and bracket is not None:
                t = bracket[low_pos]; f_new = bracket_f[low_pos]; g_new = bracket_g[low_pos]
            set_values([a + t * b for a, b in zip(x0, d_vec)])
            return f_new, g_new, t, ls_evals

        with jt.enable_grad():
            orig_loss = closure()
        loss = float(orig_loss); current_evals = 1; state["func_evals"] += 1; grad = flat_grad()
        if not grad or max(abs(v) for v in grad) <= self.tolerance_grad: return orig_loss
        for local_iter in range(self.max_iter):
            if current_evals >= self.max_eval:
                break
            state["n_iter"] += 1
            if state["n_iter"] == 1:
                direction = [-v for v in grad]; state["old_dirs"] = []; state["old_stps"] = []; state["ro"] = []; state["h_diag"] = 1.0
            else:
                y = [a-b for a,b in zip(grad, state["prev_grad"])]
                s_vec = [a*state["t"] for a in state["d"]]
                ys = sum(a*b for a,b in zip(y,s_vec))
                if ys > 1e-10:
                    if len(state["old_dirs"]) == self.history_size:
                        state["old_dirs"].pop(0); state["old_stps"].pop(0); state["ro"].pop(0)
                    state["old_dirs"].append(y); state["old_stps"].append(s_vec); state["ro"].append(1.0/ys)
                    state["h_diag"] = ys / max(1e-20, sum(v*v for v in y))
                q = [-v for v in grad]; alphas=[]
                for old_y, old_s, old_ro in zip(reversed(state["old_dirs"]),reversed(state["old_stps"]),reversed(state["ro"])):
                    alpha=old_ro*sum(a*b for a,b in zip(old_s,q)); alphas.append(alpha); q=[a-alpha*b for a,b in zip(q,old_y)]
                direction=[state["h_diag"]*v for v in q]
                for old_y, old_s, old_ro, alpha in zip(state["old_dirs"],state["old_stps"],state["ro"],reversed(alphas)):
                    beta=old_ro*sum(a*b for a,b in zip(old_y,direction)); direction=[a+a0*(alpha-beta) for a,a0 in zip(direction,old_s)]
            t = (min(1.0, 1.0/max(1.0,sum(abs(v) for v in grad)))*self.lr
                 if state["n_iter"] == 1 else self.lr)
            old_grad=list(grad); old_loss=loss; old_x=values(); directional=sum(a*b for a,b in zip(grad,direction))
            if self.line_search_fn == "strong_wolfe":
                if directional >= 0.0:
                    break
                budget = self.max_eval - current_evals
                loss, grad, t, ls_evals = _strong_wolfe(old_x, t, direction, old_loss, old_grad, directional, budget)
                current_evals += ls_evals
                state["func_evals"] += ls_evals
            else:
                trial=[a+t*b for a,b in zip(old_x,direction)]; set_values(trial)
                with jt.enable_grad():
                    loss_obj=closure()
                loss=float(loss_obj); current_evals += 1; state["func_evals"] += 1
                grad=flat_grad()
            state["prev_grad"]=old_grad; state["prev_loss"]=old_loss; state["d"]=direction; state["t"]=t
            if max(abs(v) for v in grad) <= self.tolerance_grad or abs(loss-old_loss) <= self.tolerance_change or current_evals >= self.max_eval: break
        return orig_loss
    init.__module__ = original_init.__module__
    step.__module__ = original_init.__module__
    cls.__init__ = init; cls.step = step; cls.state_dict = state_dict; cls.load_state_dict = load_state_dict; cls._batch42_lbfgs = True


def _amsgrad_step(self, old_step, decoupled, closure=None):
    loss = None
    if closure is not None:
        with __import__("jittor").enable_grad(): loss = closure()
    self.pre_step(None)
    from ..optimizer_api import _torch_param_steps
    for group in self.param_groups:
        amsgrad = bool(group.get("amsgrad"))
        params = group["params"]; grads = group.get("grads") or [getattr(p, "_torch_grad", None) for p in params]
        values = group["values"]; moments = group["m"]
        maxima = group.setdefault("_batch42_max_exp_avg_sq", [_state_buffer(p) for p in params]) if amsgrad else None
        steps = _torch_param_steps(group); b1, b2 = group.get("betas", self.betas)
        for i, (p, g) in enumerate(zip(params, grads)):
            if g is None: continue
            step = int(steps[i]) + 1; steps[i] = step
            grad = -g if group.get("maximize") else g
            if decoupled:
                if group.get("weight_decay", 0): _update_preserve_dtype(p, p * (1 - group["lr"] * group["weight_decay"]))
            elif group.get("weight_decay", 0): grad = grad + p * group["weight_decay"]
            m, v = moments[i], values[i]
            _update_preserve_dtype(m, b1 * m + (1 - b1) * grad)
            _update_preserve_dtype(v, b2 * v + (1 - b2) * grad * grad)
            if amsgrad:
                _update_preserve_dtype(maxima[i], jt.maximum(maxima[i], v))
                variance = maxima[i]
            else:
                variance = v
            denom = jt.sqrt(variance) / math.sqrt(1 - b2 ** step) + group.get("eps", self.eps)
            _update_preserve_dtype(p, p - group["lr"] * m / (1 - b1 ** step) / denom)
    _torch_post_step()
    return loss


def _install_adam_modes(optim):
    for name in ("Adam", "AdamW"):
        cls = getattr(optim, name, None)
        if cls is None or getattr(cls, "_batch42_modes", False): continue
        old_step = cls.step; old_init = cls.__init__; decoupled = name == "AdamW"
        def init(self, *args, _old_init=old_init, **kwargs):
            _old_init(self, *args, **kwargs)
            for group in self.param_groups:
                if group.get("amsgrad"):
                    group.setdefault("_batch42_max_exp_avg_sq", [_state_buffer(p) for p in group["params"]])
        def step(self, *args, _old=old_step, _decoupled=decoupled, **kwargs):
            if not any(group.get("amsgrad") for group in self.param_groups):
                return _old(self, *args, **kwargs)
            closure = kwargs.pop("closure", None)
            if closure is None and args and callable(args[0]): closure = args[0]
            return _amsgrad_step(self, _old, _decoupled, closure)
        init.__module__ = old_init.__module__; step.__module__ = old_step.__module__
        cls.__init__ = init; cls.step = step; cls._batch42_modes = True


def install_optimizer_batch42(optim, base):
    install_optimizer_validation(optim)
    _install_missing_optimizers(optim, base)
    _install_lbfgs(optim, base)
    _install_adam_modes(optim)


def install_scheduler_batch42(ns):
    """Patch scheduler constructors and call signatures to match torch 2.11."""
    if getattr(ns, "_batch42_scheduler_installed", False):
        return
    constant = ns.ConstantLR
    old_constant = constant.__init__
    def constant_init(self, optimizer, factor=0.3333333333333333, total_iters=5,
                      last_epoch=-1, verbose=False):
        if factor < 0 or factor > 1:
            raise ValueError("Constant multiplicative factor expected to be between 0 and 1.")
        return old_constant(self, optimizer, factor, total_iters, last_epoch, verbose)
    constant.__init__ = constant_init

    linear = ns.LinearLR
    old_linear = linear.__init__
    def linear_init(self, optimizer, start_factor=1.0 / 3, end_factor=1.0,
                    total_iters=5, last_epoch=-1, verbose=False):
        if start_factor <= 0 or start_factor > 1:
            raise ValueError("Starting multiplicative factor expected to be greater than 0 and less or equal to 1.")
        if end_factor < 0 or end_factor > 1:
            raise ValueError("Ending multiplicative factor expected to be between 0 and 1.")
        return old_linear(self, optimizer, start_factor, end_factor, total_iters, last_epoch, verbose)
    linear.__init__ = linear_init

    onecycle = ns.OneCycleLR
    old_onecycle = onecycle.__init__
    def onecycle_init(self, optimizer, max_lr, total_steps=None, epochs=None,
                      steps_per_epoch=None, pct_start=0.3, anneal_strategy="cos",
                      cycle_momentum=True, base_momentum=0.85, max_momentum=0.95,
                      div_factor=25.0, final_div_factor=1e4, three_phase=False,
                      last_epoch=-1, verbose=False):
        if pct_start < 0 or pct_start > 1:
            raise ValueError("Expected float between 0 and 1 pct_start, but got %s" % pct_start)
        if total_steps is not None:
            if type(total_steps) is not int or total_steps <= 0:
                raise ValueError("Expected positive integer total_steps, but got %s" % total_steps)
        else:
            if type(epochs) is not int or epochs <= 0:
                raise ValueError("Expected positive integer epochs, but got %s" % epochs)
            if type(steps_per_epoch) is not int or steps_per_epoch <= 0:
                raise ValueError("Expected positive integer steps_per_epoch, but got %s" % steps_per_epoch)
        return old_onecycle(self, optimizer, max_lr, total_steps, epochs, steps_per_epoch,
                            pct_start, anneal_strategy, cycle_momentum, base_momentum,
                            max_momentum, div_factor, final_div_factor, three_phase,
                            last_epoch, verbose)
    onecycle.__init__ = onecycle_init

    sequential = ns.SequentialLR
    old_sequential = sequential.__init__
    def sequential_init(self, optimizer, schedulers, milestones, last_epoch=-1, verbose=False):
        if not schedulers:
            raise ValueError("SequentialLR expects at least one scheduler, but got no scheduler.")
        if len(schedulers) != len(milestones) + 1:
            raise ValueError("Sequential Schedulers expects number of schedulers provided to be one more than the number of milestone points.")
        return old_sequential(self, optimizer, schedulers, milestones, last_epoch, verbose)
    sequential.__init__ = sequential_init

    chained = ns.ChainedScheduler
    old_chained = chained.__init__
    def chained_init(self, schedulers, optimizer=None):
        if not schedulers:
            raise ValueError("ChainedScheduler expects at least one scheduler to be chained, but got no scheduler.")
        return old_chained(self, schedulers, optimizer)
    chained.__init__ = chained_init

    plateau = ns.ReduceLROnPlateau
    old_plateau_init = plateau.__init__
    def plateau_init(self, optimizer, mode="min", factor=0.1, patience=10, threshold=1e-4,
                     threshold_mode="rel", cooldown=0, min_lr=0.0, eps=1e-8, **kwargs):
        if factor >= 1.0: raise ValueError("Factor should be < 1.0.")
        if mode not in ("min", "max"): raise ValueError("mode %s is unknown!" % mode)
        if threshold_mode not in ("rel", "abs"): raise ValueError("threshold mode %s is unknown!" % threshold_mode)
        return old_plateau_init(self, optimizer, mode, factor, patience, threshold, threshold_mode, cooldown, min_lr, eps, **kwargs)
    plateau.__init__ = plateau_init
    old_step = plateau.step
    def plateau_step(self, metrics, epoch=None):
        value = float(metrics)
        return old_step(self, value, epoch)
    plateau.step = plateau_step
    ns._batch42_scheduler_installed = True
