"""Wrap a function of the model, named as `package.module:Class.method`, before the script imports it.

The script later imports the same module object, so it calls the wrapper. Calls are counted from 0.
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable
from typing import Any, Self

type Around = Callable[[int, Callable[..., Any], tuple[Any, ...], dict[str, Any]], Any]


def resolve(target: str) -> tuple[Any, str, Any]:
    """The object that holds the function, the name of the attribute, and the function."""
    module_name, _, path = target.partition(":")
    if not path:
        raise ValueError(f"{target}: expected package.module:Class.method")
    owner: Any = importlib.import_module(module_name)
    *parents, name = path.split(".")
    for parent in parents:
        owner = getattr(owner, parent)
    return (
        owner,
        name,
        vars(owner)[name] if isinstance(owner, type) else getattr(owner, name),
    )


class Hook:
    """Call `around(number, function, args, kwargs)` in place of a function while entered."""

    def __init__(self, target: str, around: Around) -> None:
        """target: package.module:Class.method or package.module:function."""
        self.target = target
        self.around = around
        self.calls = 0
        self._owner: Any = None

    def __enter__(self) -> Self:
        """Install the wrapper."""
        owner, name, function = resolve(self.target)
        self._owner, self._name, self._function = owner, name, function
        hook = self

        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            number = hook.calls
            hook.calls += 1
            return hook.around(number, function, args, kwargs)

        setattr(owner, name, wrapper)
        return self

    def __exit__(self, *_: object) -> None:
        """Put the function back."""
        setattr(self._owner, self._name, self._function)


class Window:
    """Whether the run is inside chosen calls of a function. calls: their numbers, negative from the end is not
    known in advance, so None means every call."""

    def __init__(self, target: str, calls: set[int] | None = None) -> None:
        """See the class."""
        self.calls = calls
        self.depth = 0
        self.hook = Hook(target, self._around)

    def _around(
        self,
        number: int,
        function: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        inside = self.calls is None or number in self.calls
        self.depth += inside
        try:
            return function(*args, **kwargs)
        finally:
            self.depth -= inside

    def __call__(self) -> bool:
        """Whether ops now belong to the window."""
        return self.depth > 0

    def __enter__(self) -> Self:
        """Install the hook."""
        self.hook.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        """Remove the hook."""
        self.hook.__exit__(*args)
