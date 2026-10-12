"""The belief base: what the agent currently holds to be true.

Beliefs are explicit, sourced, and timestamped — never buried in a prompt.
This is the point of a BDI architecture: you can always ask an agent
*what it believed* when it acted, and where that belief came from.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterator, Optional


class Source(Enum):
    PERCEPT = "percept"  # observed from the environment
    ACTION = "action"  # result of the agent's own action
    INFERENCE = "inference"  # derived by the LLM during deliberation
    GIVEN = "given"  # supplied at construction (background knowledge)


@dataclass
class Belief:
    key: str
    value: Any
    source: Source
    cycle: int  # the deliberation cycle this belief was adopted in
    confidence: float = 1.0

    def __repr__(self) -> str:
        return (
            f"Belief({self.key}={self.value!r}, {self.source.value}, "
            f"cycle={self.cycle}, conf={self.confidence})"
        )


class BeliefStore:
    """A revisable, queryable set of beliefs.

    Later beliefs about the same key replace earlier ones (simple revision);
    the store keeps the replaced belief in ``history`` so revisions stay
    auditable.
    """

    def __init__(self) -> None:
        self._beliefs: Dict[str, Belief] = {}
        self.history: list[Belief] = []

    def adopt(
        self,
        key: str,
        value: Any,
        source: Source,
        cycle: int,
        confidence: float = 1.0,
    ) -> Belief:
        old = self._beliefs.get(key)
        if old is not None:
            self.history.append(old)
        belief = Belief(key, value, source, cycle, confidence)
        self._beliefs[key] = belief
        return belief

    def drop(self, key: str) -> Optional[Belief]:
        belief = self._beliefs.pop(key, None)
        if belief is not None:
            self.history.append(belief)
        return belief

    def get(self, key: str, default: Any = None) -> Any:
        belief = self._beliefs.get(key)
        return default if belief is None else belief.value

    def belief(self, key: str) -> Optional[Belief]:
        return self._beliefs.get(key)

    def __contains__(self, key: str) -> bool:
        return key in self._beliefs

    def __iter__(self) -> Iterator[Belief]:
        return iter(self._beliefs.values())

    def __len__(self) -> int:
        return len(self._beliefs)

    def as_dict(self) -> Dict[str, Any]:
        return {b.key: b.value for b in self}

    def render(self) -> str:
        """Human/LLM-readable listing of current beliefs."""
        if not self._beliefs:
            return "(no beliefs)"
        lines = []
        for b in sorted(self._beliefs.values(), key=lambda b: b.key):
            lines.append(
                f"- {b.key} = {b.value!r}  [{b.source.value}, cycle {b.cycle}]"
            )
        return "\n".join(lines)
