"""Desires and intentions: what the agent wants, and what it has committed to.

The desire/intention distinction is the heart of BDI (Bratman 1987;
Rao & Georgeff 1995): an agent may *want* many incompatible things, but it
*commits* to few — and commitment is what makes behaviour coherent over time
instead of flip-flopping every cycle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


@dataclass
class Desire:
    """A goal the agent might pursue. Generated, not necessarily adopted."""

    id: str
    description: str
    priority: float = 0.5  # 0..1, higher = more urgent
    # Proposed by the LLM rather than given with pursue(). Its id is the LLM's
    # choice, so achieving it is recorded apart from goals you pursue.
    proposed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "priority": self.priority,
            "proposed": self.proposed,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Desire":
        return cls(
            data["id"],
            data["description"],
            data.get("priority", 0.5),
            data.get("proposed", False),
        )


class IntentionStatus(Enum):
    ACTIVE = "active"
    SUSPENDED = "suspended"  # preempted by a more urgent goal; will resume
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DROPPED = "dropped"


@dataclass
class Step:
    """One planned action: what to do and why this step exists."""

    action: str
    args: Dict[str, Any] = field(default_factory=dict)
    rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "args": dict(self.args),
            "rationale": self.rationale,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Step":
        return cls(
            data["action"], dict(data.get("args", {})), data.get("rationale", "")
        )


@dataclass
class Intention:
    """A desire the agent has committed to, with a concrete plan.

    The plan is a sequence of steps; ``cursor`` points at the next one.
    Plans are revisable — deliberation may replace the remaining steps —
    but revision is explicit and recorded, never silent.
    """

    desire: Desire
    plan: List[Step]
    committed_cycle: int
    status: IntentionStatus = IntentionStatus.ACTIVE
    cursor: int = 0
    replans: int = 0  # how many times this intention has been replanned
    # Every step executed or blocked for this intention, oldest first:
    # {"cycle", "action", "args", "ok", "observation"}.
    taken: List[Dict[str, Any]] = field(default_factory=list)
    # Set while a failed step awaits a new plan ({"step", "observation"}), so
    # that if asking the LLM fails, the replan is retried, not the step.
    pending_replan: Optional[Dict[str, Any]] = None

    @property
    def current_step(self) -> Optional[Step]:
        if self.status is IntentionStatus.ACTIVE and self.cursor < len(self.plan):
            return self.plan[self.cursor]
        return None

    @property
    def done(self) -> bool:
        return self.cursor >= len(self.plan)

    def advance(self) -> None:
        self.cursor += 1

    def replace_remaining(self, steps: List[Step]) -> None:
        """Revise the plan from the cursor onward (keeps executed prefix)."""
        self.plan = self.plan[: self.cursor] + steps

    def render(self) -> str:
        lines = [f"Intention[{self.status.value}] {self.desire.description}"]
        for i, s in enumerate(self.plan):
            marker = "->" if i == self.cursor else ("ok" if i < self.cursor else "  ")
            args = ", ".join(f"{k}={v!r}" for k, v in s.args.items())
            lines.append(f"  {marker} {s.action}({args})")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "desire": self.desire.to_dict(),
            "plan": [s.to_dict() for s in self.plan],
            "committed_cycle": self.committed_cycle,
            "status": self.status.value,
            "cursor": self.cursor,
            "replans": self.replans,
            "taken": [dict(t) for t in self.taken],
            "pending_replan": (
                None if self.pending_replan is None else dict(self.pending_replan)
            ),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Intention":
        return cls(
            desire=Desire.from_dict(data["desire"]),
            plan=[Step.from_dict(s) for s in data["plan"]],
            committed_cycle=data["committed_cycle"],
            status=IntentionStatus(data.get("status", "active")),
            cursor=data.get("cursor", 0),
            replans=data.get("replans", 0),
            taken=[dict(t) for t in data.get("taken", [])],
            pending_replan=data.get("pending_replan"),
        )
