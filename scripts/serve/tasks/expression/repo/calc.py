"""A small calculator."""


class CalcError(ValueError):
    """The text is no valid expression, or it has no value."""


def evaluate(text, variables=None):
    """The value of an arithmetic expression as a float.

    - numbers such as `2`, `.5`, `1.` and `1e-3`
    - `+`, `-`, `*`, `/` and `%`, which work as in Python
    - `^` for powers. It binds tighter than a sign on its left, and
      `2^3^2` is `2^(3^2)`. The exponent may have a sign, as in `2^-1`
    - parentheses and the signs `-x` and `+x`
    - the functions `min` and `max` with one or more arguments, `sqrt` and `abs` with one
    - names from `variables`. A variable may have the name of a function, because a function
      always has a `(` after it

    Raises CalcError for anything else: unknown names, wrong numbers of
    arguments, a division by zero, the root of a negative number, an overflow.
    """
    raise NotImplementedError
