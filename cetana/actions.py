"""Actions: the agent's capabilities, registered explicitly.

An action is a plain Python callable with a name and a description. The
description is what deliberation sees; the callable is what execution runs.
Keeping the registry explicit means the agent can never "hallucinate" a
capability — a planned step naming an unknown action is a plan failure,
caught and handled, not silently improvised around.

An action can also carry its own safety rules: a ``precondition`` on the
agent's beliefs, and ``requires_approval`` for anything a person should sign
off. Both are enforced by the architecture at execution time, whatever the
LLM planned.
"""

from __future__ import annotations

import inspect
import types
import typing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, Optional, Union

if TYPE_CHECKING:
    from .beliefs import BeliefStore


@dataclass
class ActionResult:
    ok: bool
    observation: Any  # what execution reports back — becomes a belief


ActionFn = Callable[..., Any]
# Returns None/True when the action may run; False or a reason when it may not.
Precondition = Callable[["BeliefStore"], Union[bool, str, None]]

_CHECKED_TYPES = (bool, int, float, str, list, dict)


def ok(observation: Any = None) -> ActionResult:
    return ActionResult(True, observation)


def fail(observation: Any = None) -> ActionResult:
    return ActionResult(False, observation)


class ActionRegistry:
    def __init__(self) -> None:
        self._actions: Dict[str, "RegisteredAction"] = {}

    def register(
        self,
        name: str,
        description: str,
        *,
        requires_approval: bool = False,
        precondition: Optional[Precondition] = None,
    ) -> Callable[[ActionFn], ActionFn]:
        """Decorator: ``@actions.register("open_door", "Opens a named door")``.

        Args:
            requires_approval: The agent's ``approver`` must say yes before
                each execution. With no approver, the action never runs.
            precondition: ``(beliefs) -> None | bool | str``. Return False or
                a reason string to stop the action from running.
        """

        def decorator(fn: ActionFn) -> ActionFn:
            self.add(
                name,
                description,
                fn,
                requires_approval=requires_approval,
                precondition=precondition,
            )
            return fn

        return decorator

    def add(
        self,
        name: str,
        description: str,
        fn: ActionFn,
        *,
        requires_approval: bool = False,
        precondition: Optional[Precondition] = None,
    ) -> None:
        self._actions[name] = RegisteredAction(
            name, description, fn, requires_approval, precondition
        )

    def __contains__(self, name: str) -> bool:
        return name in self._actions

    def __getitem__(self, name: str) -> "RegisteredAction":
        return self._actions[name]

    def __iter__(self) -> Iterator["RegisteredAction"]:
        return iter(self._actions.values())

    def __len__(self) -> int:
        return len(self._actions)

    def render(self) -> str:
        """Listing shown to the LLM during planning, with each action's
        parameters so the planner does not have to guess argument names."""
        if not self._actions:
            return "(no actions available)"
        lines = []
        for a in self:
            note = " [needs human approval]" if a.requires_approval else ""
            lines.append(f"- {a.name}{a.params}: {a.description}{note}")
        return "\n".join(lines)


@dataclass
class RegisteredAction:
    name: str
    description: str
    fn: ActionFn
    requires_approval: bool = False
    precondition: Optional[Precondition] = None

    def __call__(self, **kwargs: Any) -> Any:
        return self.fn(**kwargs)

    @property
    def _signature(self) -> Optional[inspect.Signature]:
        try:
            return inspect.signature(self.fn)
        except (TypeError, ValueError):  # some builtins have no signature
            return None

    @property
    def _hints(self) -> Dict[str, Any]:
        try:
            return typing.get_type_hints(self.fn)
        except Exception:  # unresolvable annotations: skip type checks
            return {}

    @property
    def params(self) -> str:
        """Parameter list for the planner, e.g. ``(dish: str, servings=2)``."""
        sig = self._signature
        if sig is None:
            return "(...)"
        hints = self._hints
        parts = []
        for p in sig.parameters.values():
            if p.kind is p.VAR_POSITIONAL:
                continue  # actions are called with keyword arguments only
            if p.kind is p.VAR_KEYWORD:
                parts.append(f"**{p.name}")
                continue
            text = p.name
            hint = hints.get(p.name)
            if hint is not None:
                text += f": {getattr(hint, '__name__', None) or str(hint)}"
            if p.default is not p.empty:
                text += f"={p.default!r}"
            parts.append(text)
        return f"({', '.join(parts)})"

    def check_args(self, args: Dict[str, Any]) -> Optional[str]:
        """Return why ``args`` cannot be passed to this action, or None.

        Checks the argument names against the signature, and the values
        against simple type hints (``int``, ``float``, ``str``, ``bool``,
        ``list``, ``dict`` and ``Optional`` of those).
        """
        sig = self._signature
        if sig is None:
            return None
        try:
            sig.bind(**args)
        except TypeError as e:
            return str(e)
        hints = self._hints
        for name, value in args.items():
            hint = hints.get(name)
            if hint is not None and not _fits(value, hint):
                wanted = getattr(hint, "__name__", None) or str(hint)
                return (
                    f"argument {name!r} should be {wanted}, "
                    f"got {type(value).__name__} {value!r}"
                )
        return None

    def check_precondition(self, beliefs: "BeliefStore") -> Optional[str]:
        """Return why the precondition fails against ``beliefs``, or None."""
        if self.precondition is None:
            return None
        verdict = self.precondition(beliefs)
        if verdict is None or verdict is True:
            return None
        if isinstance(verdict, str) and verdict:
            return verdict
        return f"precondition of {self.name!r} not met"


def _fits(value: Any, hint: Any) -> bool:
    """Whether a JSON value fits a simple type hint. Hints this function
    does not understand always fit."""
    if typing.get_origin(hint) is Union or isinstance(hint, types.UnionType):
        return any(_fits(value, member) for member in typing.get_args(hint))
    if hint is type(None):
        return value is None
    if hint not in _CHECKED_TYPES:
        return True
    if hint is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if hint is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, hint)
