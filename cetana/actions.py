"""Actions: the agent's capabilities, registered explicitly.

An action is a plain Python callable with a name and a description. The
description is what deliberation sees; the callable is what execution runs.
Keeping the registry explicit means the agent can never "hallucinate" a
capability — a planned step naming an unknown action is a plan failure,
caught and handled, not silently improvised around.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator


@dataclass
class ActionResult:
    ok: bool
    observation: Any  # what execution reports back — becomes a belief


ActionFn = Callable[..., ActionResult]


def ok(observation: Any = None) -> ActionResult:
    return ActionResult(True, observation)


def fail(observation: Any = None) -> ActionResult:
    return ActionResult(False, observation)


class ActionRegistry:
    def __init__(self) -> None:
        self._actions: Dict[str, "RegisteredAction"] = {}

    def register(
        self, name: str, description: str
    ) -> Callable[[ActionFn], ActionFn]:
        """Decorator: ``@actions.register("open_door", "Opens a named door")``."""

        def decorator(fn: ActionFn) -> ActionFn:
            self._actions[name] = RegisteredAction(name, description, fn)
            return fn

        return decorator

    def add(self, name: str, description: str, fn: ActionFn) -> None:
        self._actions[name] = RegisteredAction(name, description, fn)

    def __contains__(self, name: str) -> bool:
        return name in self._actions

    def __getitem__(self, name: str) -> "RegisteredAction":
        return self._actions[name]

    def __iter__(self) -> Iterator["RegisteredAction"]:
        return iter(self._actions.values())

    def render(self) -> str:
        """Listing shown to the LLM during planning."""
        if not self._actions:
            return "(no actions available)"
        return "\n".join(f"- {a.name}: {a.description}" for a in self)


@dataclass
class RegisteredAction:
    name: str
    description: str
    fn: ActionFn

    def __call__(self, **kwargs: Any) -> ActionResult:
        return self.fn(**kwargs)
