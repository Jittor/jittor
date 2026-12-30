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
        if divisor == 0:
            raise ZeroDivisionError("division by zero")
        if _integers(base, divisor):
            return base // divisor
        if divisor == 1 and base.is_integer:
            return base


class CleanDiv(FloorDiv):
    pass


class Mod(_IntegerFunction):
    nargs = (2,)

    @classmethod
    def eval(cls, base, divisor):
        if divisor == 0:
            raise ZeroDivisionError("modulo by zero")
        if _integers(base, divisor):
            return base % divisor


class ModularIndexing(_IntegerFunction):
    nargs = (3,)

    @classmethod
    def eval(cls, base, divisor, modulus):
        if divisor == 0 or modulus == 0:
            raise ZeroDivisionError("division or modulo by zero")
        if _integers(base, divisor, modulus):
            return (base // divisor) % modulus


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
