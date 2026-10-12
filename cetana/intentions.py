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


class IntentionStatus(Enum):
    ACTIVE = "active"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DROPPED = "dropped"


@dataclass
class Step:
    """One planned action: what to do and why this step exists."""

    action: str
    args: Dict[str, Any] = field(default_factory=dict)
    rationale: str = ""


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
