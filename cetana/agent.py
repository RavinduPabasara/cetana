"""The BDI control loop.

One cycle:

    perceive -> revise beliefs -> (deliberate & commit if uncommitted)
             -> execute next step -> observe -> update intention

The loop is deterministic architecture code; the LLM is consulted only at
the two marked decision points (see ``deliberation``). Commitment persists
across cycles — an agent does not re-deliberate while an intention is
active unless the intention fails. That persistence is what distinguishes
a BDI agent from a prompt loop.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from .actions import ActionRegistry
from .beliefs import BeliefStore, Source
from .deliberation import LLM, DeliberationError, Deliberator
from .intentions import Intention, IntentionStatus
from .trace import Trace


class BDIAgent:
    def __init__(
        self,
        goal_context: str,
        llm: LLM,
        actions: Optional[ActionRegistry] = None,
        max_replans: int = 2,
    ) -> None:
        self.goal_context = goal_context
        self.actions = actions or ActionRegistry()
        self.deliberator = Deliberator(llm)
        self.beliefs = BeliefStore()
        self.intention: Optional[Intention] = None
        self.trace = Trace()
        self.cycle = 0
        self.max_replans = max_replans
        self._replans_used = 0

    # -- construction helpers -------------------------------------------------

    def believe(self, key: str, value: Any) -> None:
        """Adopt background knowledge before running."""
        self.beliefs.adopt(key, value, Source.GIVEN, cycle=self.cycle)

    # -- the loop -------------------------------------------------------------

    def step(self, percepts: Optional[Dict[str, Any]] = None) -> Trace:
        """Run one full BDI cycle. Returns the trace for inspection."""
        self.cycle += 1
        record = self.trace.start_cycle(self.cycle)

        # 1. Perceive: incoming percepts become beliefs.
        for key, value in (percepts or {}).items():
            self.beliefs.adopt(key, value, Source.PERCEPT, self.cycle)
            record.beliefs_changed.append(key)
        record.percepts = dict(percepts or {})

        # 2. Deliberate only when uncommitted.
        if self.intention is None or self.intention.status is not IntentionStatus.ACTIVE:
            options, chosen, reason = self.deliberator.deliberate(
                self.goal_context, self.beliefs, self.actions
            )
            record.options = [f"{d.id}: {d.description}" for d in options]
            record.deliberation_reason = reason
            if chosen is None:
                record.note = "nothing to pursue; idle"
                return self.trace
            steps, plan_reason = self.deliberator.plan(
                chosen, self.beliefs, self.actions, context=self.goal_context
            )
            self.intention = Intention(
                desire=chosen, plan=steps, committed_cycle=self.cycle
            )
            self._replans_used = 0
            record.chosen = chosen.description
            record.plan = [s.action for s in steps]
            record.note = plan_reason

        # 3. Execute the next step of the committed intention.
        step = self.intention.current_step
        if step is None:
            self._finish(IntentionStatus.SUCCEEDED, record)
            return self.trace

        result = self.actions[step.action](**step.args)
        record.executed = f"{step.action}({step.args})"
        record.result_ok = result.ok
        record.observation = result.observation

        # 4. Observation becomes a belief either way.
        self.beliefs.adopt(
            f"last_result.{step.action}", result.observation, Source.ACTION, self.cycle
        )
        record.beliefs_changed.append(f"last_result.{step.action}")

        # 5. Update the intention.
        if result.ok:
            self.intention.advance()
            if self.intention.done:
                self._finish(IntentionStatus.SUCCEEDED, record)
        else:
            self._handle_failure(step, result.observation, record)

        return self.trace

    def run(
        self, percepts: Optional[Dict[str, Any]] = None, max_cycles: int = 20
    ) -> Trace:
        """Cycle until the current intention resolves or nothing is pursued."""
        first = True
        for _ in range(max_cycles):
            self.step(percepts if first else None)
            first = False
            last = self.trace.last
            if last is not None and last.note == "nothing to pursue; idle":
                break
            if self.intention is None:
                break
        return self.trace

    # -- internals ------------------------------------------------------------

    def _handle_failure(self, step: Any, observation: Any, record: Any) -> None:
        if self._replans_used >= self.max_replans:
            self._finish(IntentionStatus.FAILED, record)
            return
        self._replans_used += 1
        try:
            revised, reason = self.deliberator.replan(
                self.intention.desire,
                step,
                observation,
                self.beliefs,
                self.actions,
                context=self.goal_context,
            )
        except DeliberationError as e:
            record.note = f"replan error: {e}"
            self._finish(IntentionStatus.FAILED, record)
            return
        if revised is None:
            record.note = f"gave up: {reason}"
            self._finish(IntentionStatus.DROPPED, record)
            return
        self.intention.advance()  # move past the failed step
        self.intention.replace_remaining(revised)
        record.note = f"replanned: {reason}"
        record.plan = [s.action for s in revised]

    def _finish(self, status: IntentionStatus, record: Any) -> None:
        assert self.intention is not None
        self.intention.status = status
        record.intention_status = status.value
        if status is IntentionStatus.SUCCEEDED:
            self.beliefs.adopt(
                f"achieved.{self.intention.desire.id}", True, Source.INFERENCE, self.cycle
            )
        self.intention = None

    def explain(self) -> str:
        """Why the agent did what it did — the whole cognitive history."""
        return self.trace.explain()
