"""The trace: an auditable record of every deliberation cycle.

An agent that cannot answer "why did you do that?" is a liability. The trace
records, per cycle: what was perceived, which beliefs changed, what options
were considered, what was chosen and why, what was executed, and what came
back. ``Trace.explain()`` renders the whole cognitive history as text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional


@dataclass
class CycleRecord:
    cycle: int
    percepts: dict = field(default_factory=dict)
    beliefs_changed: List[str] = field(default_factory=list)
    options: List[str] = field(default_factory=list)
    chosen: Optional[str] = None
    deliberation_reason: str = ""
    plan: List[str] = field(default_factory=list)
    executed: Optional[str] = None
    result_ok: Optional[bool] = None
    observation: Any = None
    intention_status: Optional[str] = None
    note: str = ""

    def add_note(self, text: str) -> None:
        """Append to the note, so several events in one cycle all show."""
        if text:
            self.note = f"{self.note}; {text}" if self.note else text


class Trace:
    def __init__(self) -> None:
        self.records: List[CycleRecord] = []

    def start_cycle(self, cycle: int) -> CycleRecord:
        record = CycleRecord(cycle=cycle)
        self.records.append(record)
        return record

    @property
    def last(self) -> Optional[CycleRecord]:
        return self.records[-1] if self.records else None

    def explain(self) -> str:
        """The agent's cognitive history, human-readable."""
        lines: List[str] = []
        for r in self.records:
            lines.append(f"cycle {r.cycle}:")
            if r.percepts:
                lines.append(f"  perceived: {r.percepts}")
            if r.beliefs_changed:
                lines.append(f"  beliefs changed: {', '.join(r.beliefs_changed)}")
            if r.options:
                lines.append(f"  options: {'; '.join(r.options)}")
            if r.chosen:
                lines.append(f"  committed to: {r.chosen} — {r.deliberation_reason}")
            if r.plan:
                lines.append(f"  plan: {' -> '.join(r.plan)}")
            if r.executed:
                status = "ok" if r.result_ok else "FAILED"
                lines.append(
                    f"  executed: {r.executed} [{status}] obs={r.observation!r}"
                )
            if r.intention_status:
                lines.append(f"  intention: {r.intention_status}")
            if r.note:
                lines.append(f"  note: {r.note}")
        return "\n".join(lines) if lines else "(no cycles yet)"
