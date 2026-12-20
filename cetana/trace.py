"""The trace: an auditable record of every deliberation cycle.

An agent that cannot answer "why did you do that?" is a liability. The trace
records, per cycle: what was perceived, which beliefs changed, what options
were considered, what was chosen and why, what was executed, what came back,
and the exact prompts and replies exchanged with the LLM.

- ``Trace.explain()`` renders the whole cognitive history as text.
- ``Trace.why()`` answers the question for one particular action.
- ``Trace.why_not()`` explains why an option was passed over.
- ``Trace.to_json()`` / ``Trace.from_json()`` move it in and out of storage.
- ``Trace.replay_llm()`` re-runs the recorded LLM replies, so a production
  run can be reproduced exactly, with no API calls.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Dict, List, Optional


class ReplayError(LookupError):
    """A replayed run asked the LLM something the recording does not hold."""


def frozen(value: Any) -> Any:
    """A copy of ``value`` for the record, so that changing the original later
    cannot rewrite history. A value that cannot be copied (a lock, an open
    file) is recorded as it is."""
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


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
    # Structured detail of the executed step (``executed`` is its text form).
    action: Optional[str] = None
    args: Dict[str, Any] = field(default_factory=dict)
    rationale: str = ""  # the planner's stated reason for this step
    intention: Optional[str] = None  # the commitment this step served
    committed_cycle: Optional[int] = None  # when that commitment was made
    beliefs: Dict[str, Any] = field(default_factory=dict)  # held when it acted
    idle: bool = False  # deliberation found nothing worth pursuing
    # Options weighed this cycle: [{"id", "description", "priority"}].
    considered: List[Dict[str, Any]] = field(default_factory=list)
    chosen_id: Optional[str] = None
    blocked: Optional[str] = None  # why a guard/precondition/approver stopped it
    beliefs_expired: List[str] = field(default_factory=list)
    # Every LLM exchange this cycle: [{"purpose", "prompt", "response"}].
    llm_calls: List[Dict[str, Any]] = field(default_factory=list)

    def add_note(self, text: str) -> None:
        """Append to the note, so several events in one cycle all show."""
        if text:
            self.note = f"{self.note}; {text}" if self.note else text

    def to_dict(self) -> Dict[str, Any]:
        """This record as plain data. Lists and dicts are copied; the values
        inside them (observations, belief values) are not, so an action that
        returns something uncopyable still exports."""
        data: Dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            data[f.name] = value.copy() if isinstance(value, (list, dict)) else value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CycleRecord":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Explanation:
    """Why the agent took one particular action.

    Everything here was recorded when the action ran; nothing is
    reconstructed afterwards or asked of the LLM again.
    """

    cycle: int
    action: str
    args: Dict[str, Any]
    rationale: str  # why this step, according to the planner
    intention: str  # the commitment the step served
    committed_cycle: Optional[int]
    commitment_reason: str  # why the agent committed to that intention
    beliefs: Dict[str, Any]  # what the agent believed when it acted
    ok: bool
    observation: Any
    blocked: Optional[str] = None  # set if a safety check stopped the action

    def __str__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.args.items())
        status = "ok" if self.ok else ("BLOCKED" if self.blocked else "FAILED")
        lines = [f"cycle {self.cycle}: {self.action}({args}) [{status}]"]
        if self.rationale:
            lines.append(f"  because: {self.rationale}")
        serving = f"  serving: {self.intention}"
        if self.committed_cycle is not None:
            serving += f" (committed in cycle {self.committed_cycle}"
            if self.commitment_reason:
                serving += f": {self.commitment_reason}"
            serving += ")"
        lines.append(serving)
        if self.beliefs:
            held = ", ".join(f"{k}={v!r}" for k, v in sorted(self.beliefs.items()))
            lines.append(f"  believing: {held}")
        if self.blocked:
            lines.append(f"  blocked: {self.blocked}")
        else:
            lines.append(f"  observed: {self.observation!r}")
        return "\n".join(lines)


@dataclass
class Rejection:
    """Why the agent passed over an option it had considered."""

    cycle: int
    option: str  # the option's id
    description: str
    priority: Optional[float]
    chosen_instead: Optional[str]  # None if the agent chose to do nothing
    reason: str  # the stated reason for the choice that was made

    def __str__(self) -> str:
        priority = "" if self.priority is None else f" (priority {self.priority})"
        lines = [f"cycle {self.cycle}: considered {self.description!r}{priority}"]
        if self.chosen_instead is None:
            lines.append("  chose to pursue nothing instead")
        else:
            lines.append(f"  committed instead to: {self.chosen_instead}")
        if self.reason:
            lines.append(f"  because: {self.reason}")
        return "\n".join(lines)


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
            if r.beliefs_expired:
                lines.append(f"  beliefs forgotten: {', '.join(r.beliefs_expired)}")
            if r.options:
                lines.append(f"  options: {'; '.join(r.options)}")
            if r.chosen:
                lines.append(f"  committed to: {r.chosen} — {r.deliberation_reason}")
            if r.plan:
                lines.append(f"  plan: {' -> '.join(r.plan)}")
            if r.executed:
                status = "ok" if r.result_ok else ("BLOCKED" if r.blocked else "FAILED")
                lines.append(
                    f"  executed: {r.executed} [{status}] obs={r.observation!r}"
                )
                if r.rationale:
                    lines.append(f"  because: {r.rationale}")
            if r.intention_status:
                lines.append(f"  intention: {r.intention_status}")
            if r.note:
                lines.append(f"  note: {r.note}")
        return "\n".join(lines) if lines else "(no cycles yet)"

    def why(
        self, action: Optional[str] = None, cycle: Optional[int] = None
    ) -> Explanation:
        """Explain one executed action.

        With no arguments, explains the most recent action. ``action`` picks
        the most recent execution of that action; ``cycle`` picks the action
        executed in that cycle. Raises ``LookupError`` if nothing matches.
        """
        matches = [
            r
            for r in self.records
            if r.action is not None
            and (action is None or r.action == action)
            and (cycle is None or r.cycle == cycle)
        ]
        if not matches:
            wanted = " ".join(
                part
                for part in (
                    f"action {action!r}" if action is not None else "",
                    f"in cycle {cycle}" if cycle is not None else "",
                )
                if part
            )
            raise LookupError(f"no executed {wanted or 'action'} in the trace")
        r = matches[-1]
        assert r.action is not None
        committed = next(
            (c for c in self.records if c.cycle == r.committed_cycle), None
        )
        return Explanation(
            cycle=r.cycle,
            action=r.action,
            args=dict(r.args),
            rationale=r.rationale,
            intention=r.intention or "",
            committed_cycle=r.committed_cycle,
            commitment_reason=committed.deliberation_reason if committed else "",
            beliefs=dict(r.beliefs),
            ok=bool(r.result_ok),
            observation=r.observation,
            blocked=r.blocked,
        )

    def why_not(self, option: str) -> Rejection:
        """Explain why an option was considered but not chosen.

        ``option`` is an option id, or text contained in its description.
        Returns the most recent time it was passed over. Raises
        ``LookupError`` if it was never considered, or only ever chosen.
        """
        needle = option.lower()
        by_id: Callable[[Dict[str, Any]], bool] = (
            lambda o: str(o.get("id", "")).lower() == needle
        )
        by_text: Callable[[Dict[str, Any]], bool] = (
            lambda o: needle in str(o.get("description", "")).lower()
        )
        known_id = any(by_id(o) for r in self.records for o in r.considered)
        matches = by_id if known_id else by_text  # an exact id beats loose text
        chosen_in: Optional[int] = None
        for r in reversed(self.records):
            for o in r.considered:
                if not matches(o):
                    continue
                if o.get("id") == r.chosen_id:
                    chosen_in = chosen_in or r.cycle
                    continue
                return Rejection(
                    cycle=r.cycle,
                    option=str(o.get("id", "")),
                    description=str(o.get("description", "")),
                    priority=o.get("priority"),
                    chosen_instead=r.chosen,
                    reason=r.deliberation_reason,
                )
        if chosen_in is not None:
            raise LookupError(
                f"{option!r} was chosen in cycle {chosen_in}, never passed over"
            )
        raise LookupError(f"the agent never considered an option matching {option!r}")

    # -- export / import ------------------------------------------------------

    def to_dict(self) -> List[Dict[str, Any]]:
        """Every cycle as plain data, for logging or storage."""
        return [r.to_dict() for r in self.records]

    def to_json(self, **kwargs: Any) -> str:
        """The trace as JSON. Values JSON cannot represent are written as
        their ``repr``, so an unusual observation never breaks the export."""
        kwargs.setdefault("default", repr)
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_dict(cls, data: List[Dict[str, Any]]) -> "Trace":
        trace = cls()
        trace.records = [CycleRecord.from_dict(d) for d in data]
        return trace

    @classmethod
    def from_json(cls, text: str) -> "Trace":
        return cls.from_dict(json.loads(text))

    # -- replay ---------------------------------------------------------------

    @property
    def llm_calls(self) -> List[Dict[str, Any]]:
        """Every recorded LLM exchange, in order."""
        return [call for r in self.records for call in r.llm_calls]

    def replay_llm(self, strict: bool = True) -> Callable[[str], Any]:
        """An LLM callable that returns this trace's recorded replies in
        order, so the same run can be reproduced without calling a model.

        With ``strict`` (the default) each prompt must match the recorded
        one; a mismatch raises ``ReplayError``, which is how you find out
        that a code or prompt change made the agent think differently.
        """
        calls = self.llm_calls
        position = 0

        def replay(prompt: str) -> Any:
            nonlocal position
            if position >= len(calls):
                raise ReplayError(
                    f"the recording holds {len(calls)} LLM calls, but the "
                    "replayed run asked for another"
                )
            call = calls[position]
            if strict and call.get("prompt") != prompt:
                raise ReplayError(
                    f"LLM call {position + 1} ({call.get('purpose')}) diverged "
                    "from the recording: the prompt is different"
                )
            position += 1
            return call.get("response")

        return replay
