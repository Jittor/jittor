"""Learning-rate schedulers bundled with the optimizer facade."""

import copy
from types import FunctionType

from .base import Optimizer

class LRScheduler:
    def __init__(self,optimizer, last_epoch=-1):
        if not isinstance(optimizer, Optimizer):
            raise TypeError("LRScheduler requires an Optimizer")
        self.optimizer = optimizer

        if last_epoch==-1:
            for gp in optimizer.param_groups:
                gp.setdefault('initial_lr',gp.get('lr',optimizer.lr))
        else:
            for gp in optimizer.param_groups:
                if 'initial_lr' not in gp:
                    raise KeyError("parameter group is missing initial_lr")

        self.base_lrs = list(map(lambda group: group['initial_lr'], optimizer.param_groups))
        self.last_epoch = last_epoch
        self.optimizer._step_count = 0
        self._step_count = 0
        self.step()

    def get_lr(self):
        raise NotImplementedError

    def get_last_lr(self):
        last = getattr(self, "_last_lr", None)
        if last is None:
            return [group.get("lr", self.optimizer.lr) for group in self.optimizer.param_groups]
        return list(last)

    def state_dict(self):
        return {
            key: copy.deepcopy(value)
            for key, value in self.__dict__.items()
            if key != "optimizer"
        }

    def load_state_dict(self, state_dict):
        if not isinstance(state_dict, dict):
            raise TypeError("scheduler state_dict must be a dictionary")
        self.__dict__.update(
            {
                key: copy.deepcopy(value)
                for key, value in state_dict.items()
                if key != "optimizer"
            }
        )
        if "_last_lr" not in state_dict or self._last_lr is None:
            self._last_lr = [
                group.get("lr", self.optimizer.lr)
                for group in self.optimizer.param_groups
            ]

    def step(self,epoch=None):
        self._step_count += 1

        if epoch is None:
            self.last_epoch += 1
            values = self.get_lr()
        else:
            self.last_epoch = epoch
            values = self.get_lr()

        for i, data in enumerate(zip(self.optimizer.param_groups, values)):
            param_group, lr = data
            param_group['lr'] = lr

        self._last_lr = [group['lr'] for group in self.optimizer.param_groups]


class LambdaLR(LRScheduler):

    def __init__(self, optimizer, lr_lambda, last_epoch=-1):
        if not isinstance(lr_lambda, list) and not isinstance(lr_lambda, tuple):
            self.lr_lambdas = [lr_lambda] * len(optimizer.param_groups)
        else:
            if len(lr_lambda) != len(optimizer.param_groups):
                raise ValueError("Expected {} lr_lambdas, but got {}".format(len(optimizer.param_groups), len(lr_lambda)))

            self.lr_lambdas = list(lr_lambda)
        for index, fn in enumerate(self.lr_lambdas):
            if not callable(fn):
                raise TypeError(
                    "lr_lambda at index {} must be callable, got {}".format(
                        index, type(fn).__name__
                    )
                )

        super(LambdaLR, self).__init__(optimizer, last_epoch)

    def state_dict(self):
        state = {
            key: copy.deepcopy(value)
            for key, value in self.__dict__.items()
            if key not in ("optimizer", "lr_lambdas")
        }
        state["lr_lambdas"] = [
            None
            if isinstance(fn, (FunctionType, type))
            or not isinstance(getattr(fn, "__dict__", None), dict)
            else copy.deepcopy(fn.__dict__)
            for fn in self.lr_lambdas
        ]
        return state

    def load_state_dict(self, state_dict):
        if not isinstance(state_dict, dict):
            raise TypeError("scheduler state_dict must be a dictionary")
        lambda_states = state_dict.get("lr_lambdas", None)
        if lambda_states is not None:
            if not isinstance(lambda_states, (list, tuple)) or len(lambda_states) != len(self.lr_lambdas):
                raise ValueError(
                    "Expected {} lr_lambdas in state_dict, got {}".format(
                        len(self.lr_lambdas),
                        len(lambda_states) if isinstance(lambda_states, (list, tuple)) else type(lambda_states).__name__,
                    )
                )
        self.__dict__.update(
            {
                key: copy.deepcopy(value)
                for key, value in state_dict.items()
                if key not in ("optimizer", "lr_lambdas")
            }
        )
        if lambda_states is not None:
            for index, attrs in enumerate(lambda_states):
                fn = self.lr_lambdas[index]
                if (
                    attrs is not None
                    and not isinstance(fn, (FunctionType, type))
                    and isinstance(getattr(fn, "__dict__", None), dict)
                ):
                    fn.__dict__.update(copy.deepcopy(attrs))
        if "_last_lr" not in state_dict or self._last_lr is None:
            self._last_lr = [
                group.get("lr", self.optimizer.lr)
                for group in self.optimizer.param_groups
            ]

    def get_lr(self):
        return [base_lr * lmbda(self.last_epoch)
                for lmbda, base_lr in zip(self.lr_lambdas, self.base_lrs)]
