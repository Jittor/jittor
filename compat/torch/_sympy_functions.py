"""Integer shape expressions exposed lazily as torch.utils._sympy.functions."""

import math

from ..diagnostics import swallowed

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


def _one_int():
    return sympy.Integer(1) if sympy is not None else 1


def _quotient_is_exact_int(quotient):
    if sympy is None:
        return False
    if isinstance(quotient, sympy.Mul):
        rationals = quotient.atoms(sympy.Rational)
        if not all(r.q == 1 for r in rationals):
            return False
    return bool(quotient.is_integer)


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
        if _is_zero_val(base):
            return _zero_int()
        if divisor == 1 and (sympy is None or base.is_integer):
            return base
        if divisor == -1 and (sympy is None or base.is_integer):
            return -base
        if base == divisor:
            return _one_int()
        if _integers(base, divisor):
            return base // divisor
        if sympy is None:
            return None
        if isinstance(base, FloorDiv):
            return FloorDiv(base.args[0], base.args[1] * divisor)
        if isinstance(divisor, sympy.Integer):
            quotients = sympy.S.Zero
            terms = []
            for term in sympy.Add.make_args(base):
                quotient = term / divisor
                if _quotient_is_exact_int(quotient):
                    terms.append(term)
                    quotients += quotient
            if terms:
                return FloorDiv(base - sympy.Add(*terms, evaluate=False), divisor) + quotients
        try:
            gcd = sympy.gcd(base, divisor)
            if gcd != 1 and getattr(gcd, "is_positive", False):
                return FloorDiv(sympy.simplify(base / gcd), sympy.simplify(divisor / gcd))
        except sympy.PolynomialError as exc:
            swallowed("simplify FloorDiv via sympy.gcd", exc)
        return None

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
    is_nonnegative = True

    @classmethod
    def eval(cls, base, divisor):
        if _is_zero_val(divisor):
            raise ZeroDivisionError("modulo by zero")
        if _is_zero_val(base) or base == divisor or base == -divisor or divisor == 1:
            return _zero_int()
        if _integers(base, divisor):
            if base < 0:
                raise AssertionError(base)
            if divisor < 1:
                raise AssertionError(divisor)
            return base % divisor
        if sympy is None:
            return None
        if divisor.is_Number and base.is_Number:
            if base < 0:
                raise AssertionError(base)
            if divisor < 1:
                raise AssertionError(divisor)
            return base % divisor
        if getattr(base, "is_negative", False):
            raise AssertionError(base)
        if getattr(divisor, "is_nonpositive", False):
            raise AssertionError(divisor)
        if divisor.is_Number and divisor == 2:
            if base.is_even:
                return sympy.S.Zero
            if base.is_odd:
                return sympy.S.One
        r = base / divisor
        if _quotient_is_exact_int(r):
            return sympy.S.Zero
        less = base < divisor
        if getattr(less, "is_Boolean", False) and bool(less) and getattr(r, "is_positive", False):
            return base
        return None

    def _eval_is_nonnegative(self):
        return True


class ModularIndexing(_IntegerFunction):
    nargs = (3,)

    @classmethod
    def eval(cls, base, divisor, modulus):
        if _is_zero_val(divisor) or _is_zero_val(modulus):
            raise ZeroDivisionError("division or modulo by zero")
        if _is_zero_val(base) or modulus == 1:
            return _zero_int()
        if _integers(base, divisor, modulus):
            return (base // divisor) % modulus
        if sympy is None:
            return None
        try:
            if divisor != 1:
                gcd = sympy.gcd(base, divisor)
                if gcd != 1 and getattr(gcd, "is_positive", False):
                    return ModularIndexing(
                        sympy.simplify(base / gcd),
                        sympy.simplify(divisor / gcd),
                        modulus,
                    )
        except sympy.PolynomialError as exc:
            swallowed("simplify ModularIndexing via sympy.gcd", exc)
        if isinstance(base, sympy.Add):
            new_terms = []
            all_positive = True
            mod_div = modulus * divisor
            for term in base.args:
                try:
                    g = sympy.gcd(term, mod_div)
                except sympy.PolynomialError:
                    g = sympy.S.One
                if g != mod_div:
                    if (isinstance(term, sympy.Integer) and term < 0) or (
                        isinstance(term, sympy.Mul)
                        and isinstance(term.args[0], sympy.Integer)
                        and term.args[0] < 0
                    ):
                        all_positive = False
                        break
                    new_terms.append(term)
            if len(new_terms) != len(base.args) and all_positive:
                return ModularIndexing(sum(new_terms), divisor, modulus)
        if isinstance(base, FloorDiv):
            return ModularIndexing(base.args[0], base.args[1] * divisor, modulus)
        if base == divisor and modulus != 1:
            return Mod(_one_int(), modulus)
        return None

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
