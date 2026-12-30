"""Integer shape expressions exposed lazily as torch.utils._sympy.functions."""

import math

try:
    import sympy
except ModuleNotFoundError as error:
    if error.name != "sympy":
        raise
    sympy = None


if sympy is None:
    class _IntegerFunction:
        """Concrete arithmetic remains available without symbolic support."""

        def __new__(cls, *args):
            return cls.eval(*args)
else:
    class _IntegerFunction(sympy.Function):
        is_integer = True


def _integers(*values):
    return sympy is None or all(value.is_Integer for value in values)


def _is_zero_val(value):
    return bool(value == 0 or getattr(value, "is_zero", False))


def _zero_int():
    return sympy.Integer(0) if sympy is not None else 0


class FloorDiv(_IntegerFunction):
    """Keep symbolic operands intact so shape consumers can recover a shard."""

    nargs = (2,)

    @property
    def base(self):
        return self.args[0]

    @property
    def divisor(self):
        return self.args[1]

    @classmethod
    def eval(cls, base, divisor):
        if _is_zero_val(divisor):
            raise ZeroDivisionError("division by zero")
        if _integers(base, divisor):
            return base // divisor
        if _is_zero_val(base):
            return _zero_int()
        if divisor == 1 and (sympy is None or base.is_integer):
            return base

    def _eval_is_nonnegative(self):
        base, divisor = self.args
        if base.is_nonnegative and divisor.is_positive:
            return True
        if base.is_nonpositive and divisor.is_negative:
            return True
        return None

    def _eval_is_negative(self):
        base, divisor = self.args
        if base.is_negative and divisor.is_positive:
            return True
        if base.is_positive and divisor.is_negative:
            return True
        return None


class CleanDiv(FloorDiv):
    pass


class Mod(_IntegerFunction):
    nargs = (2,)

    @classmethod
    def eval(cls, base, divisor):
        if _is_zero_val(divisor):
            raise ZeroDivisionError("modulo by zero")
        if getattr(base, "is_negative", False) or (isinstance(base, int) and base < 0):
            raise ValueError(f"Mod requires non-negative dividend, got {base!r}")
        if getattr(divisor, "is_nonpositive", False) or (isinstance(divisor, int) and divisor <= 0):
            raise ValueError(f"Mod requires positive divisor, got {divisor!r}")
        if _is_zero_val(base):
            return _zero_int()
        if divisor == 1 and (sympy is None or base.is_integer or base.is_nonnegative):
            return _zero_int()
        if _integers(base, divisor):
            return base % divisor

    def _eval_is_nonnegative(self):
        base, divisor = self.args
        if divisor.is_positive or base.is_nonnegative:
            return True
        return None


class ModularIndexing(_IntegerFunction):
    nargs = (3,)

    @classmethod
    def eval(cls, base, divisor, modulus):
        if _is_zero_val(divisor) or _is_zero_val(modulus):
            raise ZeroDivisionError("division or modulo by zero")
        if modulus == 1 and (sympy is None or base.is_integer or base.is_nonnegative):
            return _zero_int()
        if _integers(base, divisor, modulus):
            return (base // divisor) % modulus

    def _eval_is_nonnegative(self):
        if self.args[2].is_positive:
            return True
        return None


class _ToInt(_IntegerFunction):
    nargs = (1,)

    @classmethod
    def eval(cls, value):
        if sympy is None:
            return cls.convert(value)
        if value.is_number and value.is_finite:
            return sympy.Integer(cls.convert(value))


class CeilToInt(_ToInt):
    convert = staticmethod(math.ceil)


class FloorToInt(_ToInt):
    convert = staticmethod(math.floor)


class RoundToInt(_ToInt):
    convert = staticmethod(round)


class TruncToInt(_ToInt):
    convert = staticmethod(int)
