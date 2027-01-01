"""Shared parameter layout, recurrence scheduling, and cuDNN RNN dispatch."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from abc import abstractmethod
import math

import jittor as jt
from jittor._runtime.dispatch import register_kernel, select_kernel
from jittor._runtime.backend_libraries import get_library, get_library_ops


class _CudnnEvalBoundary(jt.Function):
    """Reject traversal into recurrence while allowing gradients at its outputs."""

    def execute(self, value):
        return value

    def grad(self, grad_output):
        raise RuntimeError("cudnn RNN backward can only be called in training mode")


class RNNBase(jt.Module):
    def __init__(self, mode: str, input_size: int, hidden_size: int,
            num_layers: int = 1, bias: bool = True, batch_first: bool = False,
            dropout: float = 0, bidirectional: bool = False,
            proj_size: int = 0, nonlinearity: str = None,
            device=None, dtype=None) -> None:
        super().__init__()

        self.mode = mode
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bias = bias
        self.batch_first = batch_first
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.proj_size = proj_size

        if mode == 'LSTM':
            gate_size = 4 * hidden_size
        elif mode == 'GRU':
            gate_size = 3 * hidden_size
        elif mode == 'RNN':
            self.nonlinearity = nonlinearity or 'tanh'
            self.mode = 'RNN_' + self.nonlinearity.upper()
            gate_size = hidden_size
        else:
            raise ValueError("Unrecognized RNN mode: " + mode)

        num_directions = 1 + bidirectional
        k = math.sqrt(1 / hidden_size)
        init_dtype = _jittor_dtype_name(dtype) if dtype is not None else 'float32'

        self._flat_weights_names = []
        recurrent_size = proj_size or hidden_size
        for layer in range(num_layers):
            layer_input = input_size if layer == 0 else num_directions * recurrent_size
            shapes = {
                'weight_ih': (gate_size, layer_input),
                'weight_hh': (gate_size, recurrent_size),
            }
            if bias:
                shapes['bias_ih'] = shapes['bias_hh'] = (gate_size,)
            if proj_size:
                shapes['weight_hr'] = (proj_size, hidden_size)
            for direction in ('', '_reverse') if bidirectional else ('',):
                for prefix, shape in shapes.items():
                    name = f'{prefix}_l{layer}{direction}'
                    setattr(self, name, jt.nn.init.uniform(shape, init_dtype, -k, k))
                    self._flat_weights_names.append(name)

    @property
    def _flat_weights(self):
        # Resolve after parameter replacement, dtype conversion or checkpoint load.
        return [getattr(self, name) for name in self._flat_weights_names]

    def flatten_parameters(self):
        """Compact parameter layout for cuDNN; Jittor packs weights on demand."""
        return None

    def _cudnn_flatten_weights(self, cudnn_mode):
        def copy_gates(param, offsets):
            nonlocal ft_weight
            gate_size = param.numel() // num_gates
            first = 0
            for end in range(1, num_gates + 1):
                offset = offsets[first]
                length = (end - first) * gate_size
                if end < num_gates and offsets[end] == offset + length:
                    continue
                piece = param
                if first != 0 or end != num_gates:
                    piece = param[first * self.hidden_size:end * self.hidden_size]
                ft_weight = jt.setitem(ft_weight, slice(offset, offset + length), piece.flatten())
                first = end

        def copy_parameters(suffix, offset):
            stride = 2 if self.bias else 1
            end = offset + num_gates * stride
            offsets = self._cudnn_weight_offset
            copy_gates(getattr(self, 'weight' + suffix), offsets[offset:end:stride])
            if self.bias:
                copy_gates(getattr(self, 'bias' + suffix), offsets[offset + 1:end:stride])
            return end

        library = get_library("cudnn")
        if library is None:
            raise RuntimeError("Not Cudnn found")
        # Offsets are element indices in the parameters' dtype, not bytes or
        # indices into an unconditional float32 buffer.
        dtype = _jittor_dtype_name(self.weight_ih_l0.dtype)
        precision = jt.core.float32_precision_state()[1]
        if (getattr(self, '_cudnn_weight_dtype', None) != dtype or
                getattr(self, '_cudnn_weight_precision', None) != precision):
            offset_array = library.cudnn_rnn_weight_offset(
                cudnn_mode,
                self.input_size,
                self.hidden_size,
                self.num_layers,
                self.proj_size,
                self.bias,
                self.bidirectional,
                dtype
            )
            self._cudnn_weight_size = offset_array[0]
            self._cudnn_weight_offset = offset_array[1:]
            self._cudnn_weight_dtype = dtype
            self._cudnn_weight_precision = precision

        num_gates = {"tanh": 1, "relu": 1, "lstm": 4, "gru": 3}[cudnn_mode]
        ft_weight = jt.zeros(self._cudnn_weight_size, dtype=dtype)
        # Functional writes retain the parameter-copy graph under both
        # autograd policies, without mutating a fresh trainable leaf.
        # Adjacent gates of a parameter can be copied together. Padded or
        # interleaved layouts still use their individual cuDNN offsets.
        offset = 0
        for layer in range(self.num_layers):
            for direction in ('', '_reverse') if self.bidirectional else ('',):
                offset = copy_parameters(f'_ih_l{layer}{direction}', offset)
                offset = copy_parameters(f'_hh_l{layer}{direction}', offset)
        return ft_weight

    @abstractmethod
    def call_rnn_cell(self, input, hidden, suffix):
        pass

    def call_rnn_sequence(self, input, hidden, suffix):
        if 'reverse' in suffix:
            input = input[::-1]

        output = []
        for s in range(input.shape[0]):
            out, hidden = self.call_rnn_cell(input[s], hidden, suffix)
            output.append(out)

        if 'reverse' in suffix:
            output = output[::-1]
        output = jt.stack(output, dim=0)

        return output, hidden

    def _execute_cudnn_rnn(self, input, hx):
        cudnn_mode = self.mode.split('_')[-1].lower()
        ft_weight = self._cudnn_flatten_weights(cudnn_mode)

        if self.mode == 'LSTM':
            ret = get_library_ops("cudnn").cudnn_rnn(input, hx[0], hx[1], ft_weight,
                cudnn_mode, self.input_size, self.hidden_size, self.num_layers, 0,
                self.dropout, self.bias, self.bidirectional, self.is_training()
            )
            return ret[0], (ret[1], ret[2])
        else:
            ret = get_library_ops("cudnn").cudnn_rnn(input, hx, ft_weight,
                cudnn_mode, self.input_size, self.hidden_size, self.num_layers, 0,
                self.dropout, self.bias, self.bidirectional, self.is_training()
            )
            return ret[0], ret[1]

    @staticmethod
    def _slice_hidden(hidden, start, end):
        if isinstance(hidden, (tuple, list)):
            return tuple(h[start:end] for h in hidden)
        return hidden[start:end]

    @staticmethod
    def _concat_hidden(chunks):
        if isinstance(chunks[0], (tuple, list)):
            return tuple(jt.concat(part, dim=0) for part in zip(*chunks))
        return jt.concat(chunks, dim=0)

    @staticmethod
    def _reorder_batch_hidden(hx, indices):
        from jittor._core.var import device_scope_like

        ref = hx[0] if isinstance(hx, tuple) else hx
        with device_scope_like(ref, prefer_reference=True):
            if isinstance(indices, jt.Var):
                index = indices
                if index.device != ref.device:
                    index = index.to(ref.device)
                if _jittor_dtype_name(index.dtype) not in ("int32", "int64"):
                    index = index.int64()
            else:
                index = jt.array(list(indices), dtype="int64")

            if isinstance(hx, tuple):
                return tuple(jt.index_select(h, 1, index) for h in hx)
            return jt.index_select(hx, 1, index)

    def _call_packed_sequence(self, data, batch_sizes, hidden, suffix, *, defer_h=False):
        reverse = 'reverse' in suffix
        offsets = []
        off = 0
        for bs in batch_sizes:
            offsets.append((off, off + bs))
            off += bs

        if not offsets:
            out_dim = self.proj_size if (self.mode == 'LSTM' and self.proj_size > 0) else self.hidden_size
            return jt.zeros((0, out_dim), dtype=data.dtype), hidden

        max_batch = batch_sizes[0]
        if not reverse:
            cur_h = hidden
            prev_bs = max_batch
            finished = []
            out_pieces = []
            for start, end in offsets:
                bs = end - start
                if bs < prev_bs:
                    finished.append(self._slice_hidden(cur_h[1] if defer_h else cur_h, bs, prev_bs))
                    cur_h = self._slice_hidden(cur_h, 0, bs)
                out_t, cur_h = self.call_rnn_cell(data[start:end], cur_h, suffix)
                out_pieces.append(out_t)
                prev_bs = bs
            finished.append(cur_h[1] if defer_h else cur_h)
            finished.reverse()
            final_h = self._concat_hidden(finished)
            if defer_h:
                # Only c needs a separate concatenation. The caller gathers h
                # from the last layer's packed output after joining directions.
                final_h = (None, final_h)
            return jt.concat(out_pieces, dim=0), final_h

        out_pieces = [None] * len(offsets)
        last_bs = batch_sizes[-1]
        cur_h = self._slice_hidden(hidden, 0, last_bs)
        prev_bs = last_bs
        for step in range(len(offsets) - 1, -1, -1):
            start, end = offsets[step]
            bs = end - start
            if bs > prev_bs:
                cur_h = self._concat_hidden([cur_h, self._slice_hidden(hidden, prev_bs, bs)])
            out_t, cur_h = self.call_rnn_cell(data[start:end], cur_h, suffix)
            out_pieces[step] = out_t
            prev_bs = bs
        return jt.concat(out_pieces, dim=0), cur_h

    def _guard_cuda_eval_outputs(self, output, hidden):
        # Packed sequences and projections use the cell loop even on cuDNN
        # systems. Keep the same backward contract as the fused CUDA path.
        if (self.is_training() or jt.flags.no_grad or not str(output.device).startswith("cuda")
                or get_library("cudnn") is None):
            return output, hidden

        def guard(value):
            return _CudnnEvalBoundary.apply(value) if value.requires_grad else value

        states = tuple(map(guard, hidden)) if isinstance(hidden, tuple) else guard(hidden)
        return guard(output), states

    def _execute_packed(self, packed, hx=None):
        from jittor._core.var import device_scope_like

        data = packed.data
        raw_bs = packed.batch_sizes
        batch_sizes = [
            int(v)
            for v in (raw_bs.numpy().tolist() if isinstance(raw_bs, jt.Var) else list(raw_bs))
        ]
        max_batch = batch_sizes[0] if batch_sizes else 0
        num_directions = 2 if self.bidirectional else 1

        if hx is None:
            with device_scope_like(data, prefer_reference=True):
                if self.mode != 'LSTM':
                    hx = jt.zeros(
                        (num_directions * self.num_layers, max_batch, self.hidden_size),
                        dtype=data.dtype,
                    )
                else:
                    h_size = self.proj_size if self.proj_size > 0 else self.hidden_size
                    hx = (
                        jt.zeros((num_directions * self.num_layers, max_batch, h_size), dtype=data.dtype),
                        jt.zeros((num_directions * self.num_layers, max_batch, self.hidden_size), dtype=data.dtype),
                    )
        elif packed.sorted_indices is not None:
            hx = self._reorder_batch_hidden(hx, packed.sorted_indices)

        gather_last = (self.mode == 'LSTM' and packed.unsorted_indices is not None
                       and max_batch > 0 and str(data.device).startswith("cuda"))
        hidden_n = []
        layer_data = data
        for l in range(self.num_layers):
            if isinstance(hx, tuple):
                hidden = tuple(h[l * num_directions] for h in hx)
            else:
                hidden = hx[l * num_directions]

            output, _hidden = self._call_packed_sequence(
                layer_data, batch_sizes, hidden, f'l{l}', defer_h=gather_last and l == self.num_layers - 1,
            )
            hidden_n.append(_hidden)

            if self.bidirectional:
                if isinstance(hx, tuple):
                    hidden = tuple(h[l * num_directions + 1] for h in hx)
                else:
                    hidden = hx[l * num_directions + 1]
                output_b, _hidden = self._call_packed_sequence(layer_data, batch_sizes, hidden, f'l{l}_reverse')
                output = jt.concat([output, output_b], dim=-1)
                hidden_n.append(_hidden)

            if self.dropout > 0 and l < self.num_layers - 1:
                layer_data = jt.nn.dropout(output, p=self.dropout, is_train=self.is_training())
            else:
                layer_data = output

        if gather_last:
            # Reuse the output instead of retaining per-step hidden slices
            # alongside both permutations. In reverse time, newly active rows
            # are exactly the sequences ending at this step.
            import numpy as np
            rows = np.arange(max_batch, dtype=np.int64)
            offset = sum(batch_sizes)
            previous = 0
            for size in reversed(batch_sizes):
                offset -= size
                rows[previous:size] += offset
                previous = size
            forward = layer_data[:, :self.proj_size or self.hidden_size] if self.bidirectional else layer_data
            with device_scope_like(forward, prefer_reference=True):
                last_h = jt.index_select(forward, 0, jt.array(rows, dtype="int64"))
            hidden_n[-num_directions] = (last_h, hidden_n[-num_directions][1])

        if gather_last and len(hidden_n) == 1:
            # Unsorting already copies the states, so a singleton layer only
            # needs a view to restore the layer dimension.
            hidden_n = tuple(h.unsqueeze(0) for h in hidden_n[0])
        elif isinstance(hx, tuple):
            hidden_n = tuple(jt.stack(hn, dim=0) for hn in zip(*hidden_n))
        else:
            hidden_n = jt.stack(hidden_n, dim=0)

        if packed.unsorted_indices is not None:
            hidden_n = self._reorder_batch_hidden(hidden_n, packed.unsorted_indices)

        # The output and last_h are siblings. Give the public output its own
        # autograd node so its hooks only see gradients from output consumers.
        if gather_last and layer_data.requires_grad:
            layer_data = layer_data.view(*layer_data.shape)
        layer_data, hidden_n = self._guard_cuda_eval_outputs(layer_data, hidden_n)
        packed_out = type(packed)(
            layer_data,
            packed.batch_sizes,
            packed.sorted_indices,
            packed.unsorted_indices,
        )
        return packed_out, hidden_n

    def execute(self, input, hx=None):
        if not isinstance(input, jt.Var) and hasattr(input, "data") and hasattr(input, "batch_sizes"):
            return self._execute_packed(input, hx)

        is_batched = input.ndim == 3
        if input.ndim == 2:
            # PyTorch accepts unbatched 2D inputs (L, H_in) and ignores batch_first.
            input = input.unsqueeze(1)
            if hx is not None:
                if isinstance(hx, tuple):
                    hx = tuple(h.unsqueeze(1) if h.ndim == 2 else h for h in hx)
                elif hx.ndim == 2:
                    hx = hx.unsqueeze(1)
        elif not is_batched:
            raise jt.JittorShapeError(
                f"Expected 2D or 3D input to {self.mode}, got {input.ndim}D input of shape {list(input.shape)}"
            )

        if is_batched and self.batch_first:
            input = input.permute(1, 0, 2)

        num_directions = 2 if self.bidirectional else 1

        if hx is None:
            from jittor._core.var import device_scope_like
            with device_scope_like(input, prefer_reference=True):
                if self.mode != 'LSTM':
                    hx = jt.zeros((num_directions * self.num_layers, input.shape[1], self.hidden_size), dtype=input.dtype)
                else:
                    h_size = self.proj_size if self.proj_size > 0 else self.hidden_size
                    hx = (jt.zeros((num_directions * self.num_layers, input.shape[1], h_size), dtype=input.dtype),
                          jt.zeros((num_directions * self.num_layers, input.shape[1], self.hidden_size), dtype=input.dtype))

        parameters = tuple(self.parameters())
        kernel = select_kernel("rnn", input, hx, self, parameters)
        if kernel is not None:
            output, hidden_n = kernel(input, hx, self, parameters)
            if is_batched and self.batch_first:
                output = output.permute(1, 0, 2)
            elif not is_batched:
                output = output.squeeze(1)
                if isinstance(hidden_n, tuple):
                    hidden_n = tuple(h.squeeze(1) for h in hidden_n)
                else:
                    hidden_n = hidden_n.squeeze(1)
            return output, hidden_n
        else:
            hidden_n = []

            for l in range(self.num_layers):
                output = []

                if isinstance(hx, tuple):
                    hidden = [h[l * num_directions] for h in hx]
                else:
                    hidden = hx[l * num_directions]

                output, _hidden = self.call_rnn_sequence(input, hidden, f'l{l}')
                hidden_n.append(_hidden)

                if self.bidirectional:
                    if isinstance(hx, tuple):
                        hidden = [h[l * num_directions + 1] for h in hx]
                    else:
                        hidden = hx[l * num_directions + 1]

                    output_b, _hidden = self.call_rnn_sequence(input, hidden, f'l{l}_reverse')
                    output = jt.concat([output, output_b], dim=-1)
                    hidden_n.append(_hidden)

                if self.dropout > 0 and l < self.num_layers - 1:
                    input = jt.nn.dropout(output, p=self.dropout, is_train=self.is_training())
                else:
                    input = output

            if isinstance(hx, tuple):
                hidden_n = tuple(jt.stack(hn, dim=0) for hn in zip(*hidden_n))
            else:
                hidden_n = jt.stack(hidden_n, dim=0)

            if is_batched and self.batch_first:
                output = output.permute(1, 0, 2)
            elif not is_batched:
                output = output.squeeze(1)
                if isinstance(hidden_n, tuple):
                    hidden_n = tuple(h.squeeze(1) for h in hidden_n)
                else:
                    hidden_n = hidden_n.squeeze(1)
            if self.proj_size:
                output, hidden_n = self._guard_cuda_eval_outputs(output, hidden_n)
            return output, hidden_n


def _supports_cudnn_rnn(input, hx, model, parameters):
    return model.proj_size == 0 and get_library("cudnn") is not None


def _cudnn_rnn(input, hx, model, parameters):
    return model._execute_cudnn_rnn(input, hx)


register_kernel("rnn", "cuda", _cudnn_rnn, supports=_supports_cudnn_rnn)
