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

from typing import Any, Callable, Dict, Optional

from .actions import ActionRegistry, ActionResult, fail
from .beliefs import BeliefStore, Source
from .deliberation import LLM, DeliberationError, Deliberator
from .intentions import Intention, IntentionStatus
from .trace import CycleRecord, Trace

_IDLE = "nothing to pursue; idle"

Reconsider = Callable[[Intention, Dict[str, Any]], bool]


class BDIAgent:
    """A BDI agent.

    Args:
        goal_context: What the agent is for, shown to the LLM at every
            deliberation.
        llm: Any callable ``(prompt: str) -> str``.
        actions: The agent's capabilities.
        max_replans: How many times a failing intention may be replanned
            before it is marked failed.
        reconsider: Optional ``(intention, percepts) -> bool``, called when
            new percepts arrive while an intention is active. Returning True
            drops the intention and deliberates afresh in the same cycle. By
            default the agent never reconsiders (a "bold" agent, in Kinny &
            Georgeff's terms) and only re-deliberates when an intention ends.
    """

    def __init__(
        self,
        goal_context: str,
        llm: LLM,
        actions: Optional[ActionRegistry] = None,
        max_replans: int = 2,
        reconsider: Optional[Reconsider] = None,
    ) -> None:
        self.goal_context = goal_context
        self.actions = actions or ActionRegistry()
        self.deliberator = Deliberator(llm)
        self.beliefs = BeliefStore()
        self.intention: Optional[Intention] = None
        self.trace = Trace()
        self.cycle = 0
        self.max_replans = max_replans
        self.reconsider = reconsider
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

        # 2. Optionally reconsider the current commitment in light of percepts.
        if (
            percepts
            and self.reconsider is not None
            and self.intention is not None
            and self.reconsider(self.intention, dict(percepts))
        ):
            dropped = self.intention.desire.description
            self._finish(IntentionStatus.DROPPED, record)
            record.add_note(f"reconsidered after new percepts; dropped: {dropped}")

        # 3. Deliberate only when uncommitted.
        if (
            self.intention is None
            or self.intention.status is not IntentionStatus.ACTIVE
        ):
            try:
                options, chosen, reason = self.deliberator.deliberate(
                    self.goal_context, self.beliefs, self.actions
                )
            except DeliberationError as e:
                record.add_note(f"deliberation error: {e}")
                raise
            record.options = [f"{d.id}: {d.description}" for d in options]
            record.deliberation_reason = reason
            if chosen is None:
                record.add_note(_IDLE)
                return self.trace
            try:
                steps, plan_reason = self.deliberator.plan(
                    chosen, self.beliefs, self.actions, context=self.goal_context
                )
            except DeliberationError as e:
                record.chosen = chosen.description
                record.add_note(f"planning error: {e}")
                raise
            self.intention = Intention(
                desire=chosen, plan=steps, committed_cycle=self.cycle
            )
            self._replans_used = 0
            record.chosen = chosen.description
            record.plan = [s.action for s in steps]
            record.add_note(plan_reason)

        # 4. Execute the next step of the committed intention.
        step = self.intention.current_step
        if step is None:
            self._finish(IntentionStatus.SUCCEEDED, record)
            return self.trace

        result = self._execute(step.action, step.args)
        record.executed = f"{step.action}({step.args})"
        record.result_ok = result.ok
        record.observation = result.observation

        # 5. Observation becomes a belief either way.
        self.beliefs.adopt(
            f"last_result.{step.action}", result.observation, Source.ACTION, self.cycle
        )
        record.beliefs_changed.append(f"last_result.{step.action}")

        # 6. Update the intention.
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
            if last is not None and last.note.endswith(_IDLE):
                break
            if self.intention is None:
                break
        return self.trace

    # -- internals ------------------------------------------------------------

    def _execute(self, name: str, args: Dict[str, Any]) -> ActionResult:
        """Run an action. An exception, or a return value that is not an
        ActionResult, is a failed step (and so triggers a replan), not a
        crash of the whole agent."""
        try:
            result = self.actions[name](**args)
        except Exception as e:
            return fail(f"{type(e).__name__}: {e}")
        if not isinstance(result, ActionResult):
            return fail(
                f"action {name!r} returned {type(result).__name__}, not an "
                "ActionResult; return ok(...) or fail(...)"
            )
        return result

    def _handle_failure(self, step: Any, observation: Any, record: CycleRecord) -> None:
        intention = self.intention
        assert intention is not None
        if self._replans_used >= self.max_replans:
            self._finish(IntentionStatus.FAILED, record)
            return
        self._replans_used += 1
        try:
            revised, reason = self.deliberator.replan(
                intention.desire,
                step,
                observation,
                self.beliefs,
                self.actions,
                context=self.goal_context,
            )
        except DeliberationError as e:
            record.add_note(f"replan error: {e}")
            self._finish(IntentionStatus.FAILED, record)
            return
        if revised is None:
            record.add_note(f"gave up: {reason}")
            self._finish(IntentionStatus.DROPPED, record)
            return
        intention.advance()  # move past the failed step
        intention.replace_remaining(revised)
        record.add_note(f"replanned: {reason}")
        record.plan = [s.action for s in revised]

    def _finish(self, status: IntentionStatus, record: CycleRecord) -> None:
        assert self.intention is not None
        self.intention.status = status
        record.intention_status = status.value
        if status is IntentionStatus.SUCCEEDED:
            self.beliefs.adopt(
                f"achieved.{self.intention.desire.id}",
                True,
                Source.INFERENCE,
                self.cycle,
            )
        self.intention = None

    def explain(self) -> str:
        """Why the agent did what it did — the whole cognitive history."""
        return self.trace.explain()
