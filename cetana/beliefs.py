"""The belief base: what the agent currently holds to be true.

Beliefs are explicit, sourced, and timestamped — never buried in a prompt.
This is the point of a BDI architecture: you can always ask an agent
*what it believed* when it acted, and where that belief came from.

Beliefs also carry a confidence. A weaker report does not overwrite a
stronger belief, confidence can decay as a belief ages, and a belief can be
given a time-to-live after which it is forgotten.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterator, List, Optional


class Source(Enum):
    PERCEPT = "percept"  # observed from the environment
    ACTION = "action"  # result of the agent's own action
    INFERENCE = "inference"  # derived by the agent itself
    GIVEN = "given"  # supplied at construction (background knowledge)


@dataclass
class Percept:
    """A percept with a confidence and/or a lifetime.

    Pass plain values for certain, permanent percepts; wrap a value in
    ``Percept`` when it is uncertain or should expire::

        agent.step({"door": Percept("open", confidence=0.6, ttl=3)})
    """

    value: Any
    confidence: float = 1.0
    ttl: Optional[int] = None  # cycles the belief stays valid; None = forever


@dataclass
class Belief:
    key: str
    value: Any
    source: Source
    cycle: int  # the deliberation cycle this belief was adopted in
    confidence: float = 1.0
    ttl: Optional[int] = None

    def strength(self, cycle: int, decay: float = 1.0) -> float:
        """Confidence at ``cycle``, after ``decay`` per cycle of age."""
        return float(self.confidence * decay ** max(0, cycle - self.cycle))

    def expired(self, cycle: int) -> bool:
        return self.ttl is not None and cycle - self.cycle >= self.ttl

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "source": self.source.value,
            "cycle": self.cycle,
            "confidence": self.confidence,
            "ttl": self.ttl,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Belief":
        return cls(
            key=data["key"],
            value=data["value"],
            source=Source(data["source"]),
            cycle=data["cycle"],
            confidence=data.get("confidence", 1.0),
            ttl=data.get("ttl"),
        )

    def __repr__(self) -> str:
        return (
            f"Belief({self.key}={self.value!r}, {self.source.value}, "
            f"cycle={self.cycle}, conf={self.confidence})"
        )


class BeliefStore:
    """A revisable, queryable set of beliefs.

    A new belief about a key replaces the old one unless the old one is
    currently held with more confidence. Replaced beliefs go to ``history``
    and refused ones to ``rejected``, so every revision stays auditable.

    Args:
        decay: Factor applied to a belief's confidence for each cycle of age
            (1.0 = beliefs never weaken).
        forget_below: Beliefs whose decayed confidence falls below this are
            dropped by ``expire``.
    """

    def __init__(self, decay: float = 1.0, forget_below: float = 0.0) -> None:
        if not 0.0 < decay <= 1.0:
            raise ValueError(f"decay must be in (0, 1], got {decay}")
        if not 0.0 <= forget_below <= 1.0:
            raise ValueError(f"forget_below must be in [0, 1], got {forget_below}")
        self.decay = decay
        self.forget_below = forget_below
        self._beliefs: Dict[str, Belief] = {}
        self.history: List[Belief] = []
        self.rejected: List[Belief] = []

    def adopt(
        self,
        key: str,
        value: Any,
        source: Source,
        cycle: int,
        confidence: float = 1.0,
        ttl: Optional[int] = None,
    ) -> Belief:
        """Adopt a belief and return the belief now held for ``key``.

        If the existing belief is stronger than ``confidence``, it is kept
        and returned, and the refused one is appended to ``rejected``.
        """
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {confidence}")
        if ttl is not None and ttl < 1:
            raise ValueError(f"ttl must be at least 1 cycle, got {ttl}")
        new = Belief(key, value, source, cycle, confidence, ttl)
        old = self._beliefs.get(key)
        if old is not None:
            if confidence < old.strength(cycle, self.decay):
                self.rejected.append(new)
                return old
            self.history.append(old)
        self._beliefs[key] = new
        return new

    def drop(self, key: str) -> Optional[Belief]:
        belief = self._beliefs.pop(key, None)
        if belief is not None:
            self.history.append(belief)
        return belief

    def expire(self, cycle: int) -> List[Belief]:
        """Forget beliefs past their time-to-live or decayed below
        ``forget_below``. Returns what was forgotten."""
        gone = [
            b
            for b in self._beliefs.values()
            if b.expired(cycle) or b.strength(cycle, self.decay) < self.forget_below
        ]
        for b in gone:
            self.drop(b.key)
        return gone

    def strength(self, key: str, cycle: int) -> float:
        """Current confidence in ``key`` (0.0 if not believed)."""
        belief = self._beliefs.get(key)
        return 0.0 if belief is None else belief.strength(cycle, self.decay)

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

    def render(self, cycle: Optional[int] = None) -> str:
        """Human/LLM-readable listing of current beliefs. Given ``cycle``,
        beliefs held with less than full confidence say so."""
        if not self._beliefs:
            return "(no beliefs)"
        lines = []
        for b in sorted(self._beliefs.values(), key=lambda b: b.key):
            tags = f"{b.source.value}, cycle {b.cycle}"
            strength = b.strength(b.cycle if cycle is None else cycle, self.decay)
            if strength < 1.0:
                tags += f", confidence {strength:.2f}"
            lines.append(f"- {b.key} = {b.value!r}  [{tags}]")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "forget_below": self.forget_below,
            "beliefs": [b.to_dict() for b in self],
            "history": [b.to_dict() for b in self.history],
            "rejected": [b.to_dict() for b in self.rejected],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BeliefStore":
        store = cls(data.get("decay", 1.0), data.get("forget_below", 0.0))
        for b in data.get("beliefs", []):
            belief = Belief.from_dict(b)
            store._beliefs[belief.key] = belief
        store.history = [Belief.from_dict(b) for b in data.get("history", [])]
        store.rejected = [Belief.from_dict(b) for b in data.get("rejected", [])]
        return store
