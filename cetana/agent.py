"""The BDI control loop.

One cycle:

    perceive -> revise beliefs -> choose what to work on
             -> safety checks -> execute next step -> observe -> update

The loop is deterministic architecture code; the LLM is consulted only at
the marked decision points (see ``deliberation``). Commitment persists
across cycles — an agent does not re-deliberate while an intention is
active unless the intention fails. That persistence is what distinguishes
a BDI agent from a prompt loop.

The cycle is written once, as a generator that *asks* for the things only
the outside world can provide (an LLM reply, an action's result, a person's
approval). ``step`` answers those requests synchronously and ``astep``
awaits them, so sync and async agents share exactly the same logic.
"""

from __future__ import annotations

import inspect
import warnings
from typing import (
    Any,
    Callable,
    Dict,
    Generator,
    List,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)

from .actions import ActionRegistry, ActionResult, RegisteredAction, fail
from .beliefs import BeliefStore, Percept, Source
from .deliberation import LLM, DeliberationError, Deliberator
from .intentions import Desire, Intention, IntentionStatus, Step
from .trace import CycleRecord, Explanation, Rejection, Trace, frozen

_IDLE = "nothing to pursue; idle"
_LIVE = (IntentionStatus.ACTIVE, IntentionStatus.SUSPENDED)

T = TypeVar("T")
Request = Tuple[Any, ...]
Ask = Generator[Request, Any, T]

Reconsider = Callable[[Intention, Dict[str, Any]], bool]
# (step, beliefs) -> a reason to block the step, or None to allow it.
Guard = Callable[[Step, BeliefStore], Optional[str]]
# (step, intention) -> whether a person approves. May be async with astep.
Approver = Callable[[Step, Intention], Any]


class BDIAgent:
    """A BDI agent.

    Args:
        goal_context: What the agent is for, shown to the LLM at every
            deliberation.
        llm: Any callable ``(prompt) -> str | dict`` (async is fine with
            ``astep`` / ``arun``).
        actions: The agent's capabilities.
        max_replans: How many times a failing intention may be replanned
            before it is marked failed.
        reconsider: Optional ``(intention, percepts) -> bool``, called when
            new percepts arrive while an intention is active. Returning True
            drops the intention and deliberates afresh in the same cycle. By
            default the agent never reconsiders (a "bold" agent, in Kinny &
            Georgeff's terms) and only re-deliberates when an intention ends.
        repair_attempts: How many times to show the LLM its own invalid
            reply, with the reason it was rejected, and ask again.
        guards: Functions ``(step, beliefs) -> reason | None`` checked before
            every action. A reason blocks the step.
        approver: ``(step, intention) -> bool``, asked before any action
            registered with ``requires_approval=True``. Without an approver
            such actions never run.
        belief_decay: Factor applied to a belief's confidence per cycle of
            age (1.0 = no decay).
        forget_below: Beliefs whose decayed confidence drops below this are
            forgotten.
        on_cycle: Called with each finished ``CycleRecord``, for live
            logging or monitoring.
        record_llm: Keep every prompt and reply in the trace (needed for
            ``Trace.replay_llm``). Turn off to keep traces small.
    """

    def __init__(
        self,
        goal_context: str,
        llm: LLM,
        actions: Optional[ActionRegistry] = None,
        max_replans: int = 2,
        reconsider: Optional[Reconsider] = None,
        *,
        repair_attempts: int = 0,
        guards: Sequence[Guard] = (),
        approver: Optional[Approver] = None,
        belief_decay: float = 1.0,
        forget_below: float = 0.0,
        on_cycle: Optional[Callable[[CycleRecord], None]] = None,
        record_llm: bool = True,
    ) -> None:
        self.goal_context = goal_context
        # Not ``actions or ...``: an empty registry is falsy, but the caller may
        # still be about to register actions in it.
        self.actions = actions if actions is not None else ActionRegistry()
        self.deliberator = Deliberator(llm)
        self.beliefs = BeliefStore(decay=belief_decay, forget_below=forget_below)
        self.intentions: List[Intention] = []  # active and suspended
        self.desires: List[Desire] = []  # goals queued by pursue()
        self.trace = Trace()
        self.cycle = 0
        self.max_replans = max_replans
        self.reconsider = reconsider
        self.repair_attempts = repair_attempts
        self.guards = list(guards)
        self.approver = approver
        self.on_cycle = on_cycle
        self.record_llm = record_llm

    # -- state ----------------------------------------------------------------

    @property
    def intention(self) -> Optional[Intention]:
        """The intention being worked on right now, if any. Suspended
        intentions are in ``intentions``."""
        return next(
            (i for i in self.intentions if i.status is IntentionStatus.ACTIVE), None
        )

    def believe(
        self,
        key: str,
        value: Any,
        confidence: float = 1.0,
        ttl: Optional[int] = None,
    ) -> None:
        """Adopt background knowledge."""
        self.beliefs.adopt(key, value, Source.GIVEN, self.cycle, confidence, ttl)

    def pursue(
        self, description: str, priority: float = 0.5, id: Optional[str] = None
    ) -> Desire:
        """Give the agent an explicit goal.

        Goals wait in a queue and are planned only when their turn comes, so
        plans are made against current beliefs. A goal more urgent than the
        current intention preempts it: the current intention is suspended,
        not dropped, and resumes afterwards.
        """
        if not 0.0 <= priority <= 1.0:
            raise ValueError(f"priority must be in [0, 1], got {priority}")
        taken = {d.id for d in self.desires} | {i.desire.id for i in self.intentions}
        if id is None:
            n = len(taken) + 1
            while f"goal{n}" in taken:
                n += 1
            id = f"goal{n}"
        elif id in taken:
            raise ValueError(f"a goal with id {id!r} is already being pursued")
        desire = Desire(id=id, description=description, priority=priority)
        self.desires.append(desire)
        return desire

    # -- running --------------------------------------------------------------

    def step(self, percepts: Optional[Dict[str, Any]] = None) -> Trace:
        """Run one full BDI cycle. Returns the trace for inspection."""
        cycle = self._cycle(percepts)
        try:
            request = next(cycle)
            while True:
                request = cycle.send(self._answer(request))
        except StopIteration:
            return self.trace

    async def astep(self, percepts: Optional[Dict[str, Any]] = None) -> Trace:
        """``step`` for async LLM clients, actions and approvers. Sync ones
        work here too."""
        cycle = self._cycle(percepts)
        try:
            request = next(cycle)
            while True:
                request = cycle.send(await self._aanswer(request))
        except StopIteration:
            return self.trace

    def run(
        self, percepts: Optional[Dict[str, Any]] = None, max_cycles: int = 20
    ) -> Trace:
        """Cycle until every goal is resolved or nothing is worth pursuing.

        Stopping at ``max_cycles`` with work left is noted in the trace and
        warned about (``RuntimeWarning``); call ``run()`` again to go on."""
        for i in range(max_cycles):
            self.step(percepts if i == 0 else None)
            if self._settled():
                break
        else:
            self._stopped_early(max_cycles)
        return self.trace

    async def arun(
        self, percepts: Optional[Dict[str, Any]] = None, max_cycles: int = 20
    ) -> Trace:
        """``run`` for async LLM clients, actions and approvers."""
        for i in range(max_cycles):
            await self.astep(percepts if i == 0 else None)
            if self._settled():
                break
        else:
            self._stopped_early(max_cycles)
        return self.trace

    def _stopped_early(self, max_cycles: int) -> None:
        if self._settled() or self.trace.last is None:
            return
        message = (
            f"stopped after max_cycles={max_cycles} with work left; "
            "call run() again to continue"
        )
        self.trace.last.add_note(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)

    def _settled(self) -> bool:
        last = self.trace.last
        if last is not None and last.idle:
            return True
        return not self.intentions and not self.desires

    # -- explaining -----------------------------------------------------------

    def explain(self) -> str:
        """Why the agent did what it did — the whole cognitive history."""
        return self.trace.explain()

    def why(
        self, action: Optional[str] = None, cycle: Optional[int] = None
    ) -> Explanation:
        """Why the agent took one action: the step's rationale, the intention
        it served and why that was chosen, and what the agent believed at the
        time. Defaults to the most recent action; see ``Trace.why``."""
        return self.trace.why(action=action, cycle=cycle)

    def why_not(self, option: str) -> Rejection:
        """Why an option the agent considered was passed over; see
        ``Trace.why_not``."""
        return self.trace.why_not(option)

    # -- saving and restoring -------------------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        """The agent's whole mental state as plain data: beliefs, queued
        goals, intentions, and the trace. It is JSON-serialisable as long as
        your belief values and observations are."""
        return {
            "goal_context": self.goal_context,
            "cycle": self.cycle,
            "max_replans": self.max_replans,
            "beliefs": self.beliefs.to_dict(),
            "desires": [d.to_dict() for d in self.desires],
            "intentions": [i.to_dict() for i in self.intentions],
            "trace": self.trace.to_dict(),
        }

    @classmethod
    def restore(
        cls,
        snapshot: Dict[str, Any],
        llm: LLM,
        actions: Optional[ActionRegistry] = None,
        **options: Any,
    ) -> "BDIAgent":
        """Rebuild an agent from ``snapshot()`` and carry on where it stopped.

        The LLM, actions and any hooks are code, not state, so they are
        passed in again. Raises ``ValueError`` if a saved plan needs an
        action that ``actions`` no longer has.
        """
        options.setdefault("max_replans", snapshot.get("max_replans", 2))
        agent = cls(snapshot["goal_context"], llm, actions, **options)
        agent.cycle = snapshot.get("cycle", 0)
        agent.beliefs = BeliefStore.from_dict(snapshot.get("beliefs", {}))
        agent.desires = [Desire.from_dict(d) for d in snapshot.get("desires", [])]
        agent.intentions = [
            Intention.from_dict(i) for i in snapshot.get("intentions", [])
        ]
        agent.trace = Trace.from_dict(snapshot.get("trace", []))
        missing = sorted(
            {
                s.action
                for i in agent.intentions
                for s in i.plan[i.cursor :]
                if s.action not in agent.actions
            }
        )
        if missing:
            raise ValueError(
                f"the saved plans need actions that are not registered: {missing}"
            )
        return agent

    # -- answering the cycle's requests ---------------------------------------

    def _answer(self, request: Request) -> Any:
        kind = request[0]
        if kind == "llm":
            reply = self.deliberator.llm(request[1])
            if inspect.isawaitable(reply):
                _discard(reply)
                raise TypeError("the LLM is async: use astep() / arun()")
            return reply
        if kind == "approve":
            assert self.approver is not None
            verdict = self.approver(request[1], request[2])
            if inspect.isawaitable(verdict):
                _discard(verdict)
                raise TypeError("the approver is async: use astep() / arun()")
            return bool(verdict)
        action, args = request[1], request[2]
        try:
            result = action(**args)
        except Exception as e:
            return fail(f"{type(e).__name__}: {e}")
        if inspect.isawaitable(result):
            _discard(result)
            return fail(
                f"action {action.name!r} is async: run the agent with "
                "astep() / arun()"
            )
        return _as_result(action.name, result)

    async def _aanswer(self, request: Request) -> Any:
        kind = request[0]
        if kind == "llm":
            reply = self.deliberator.llm(request[1])
            return await reply if inspect.isawaitable(reply) else reply
        if kind == "approve":
            assert self.approver is not None
            verdict = self.approver(request[1], request[2])
            return bool(await verdict if inspect.isawaitable(verdict) else verdict)
        action, args = request[1], request[2]
        try:
            result = action(**args)
            if inspect.isawaitable(result):
                result = await result
        except Exception as e:
            return fail(f"{type(e).__name__}: {e}")
        return _as_result(action.name, result)

    # -- the cycle ------------------------------------------------------------

    def _cycle(self, percepts: Optional[Dict[str, Any]]) -> Ask[None]:
        self.cycle += 1
        record = self.trace.start_cycle(self.cycle)
        try:
            yield from self._think_and_act(record, percepts or {})
        finally:
            if self.on_cycle is not None:
                self.on_cycle(record)

    def _think_and_act(
        self, record: CycleRecord, percepts: Dict[str, Any]
    ) -> Ask[None]:
        # 1. Forget what has expired, then take in the new percepts.
        for gone in self.beliefs.expire(self.cycle):
            record.beliefs_expired.append(gone.key)
        plain: Dict[str, Any] = {}
        for key, raw in percepts.items():
            p = raw if isinstance(raw, Percept) else Percept(raw)
            plain[key] = p.value
            held = self.beliefs.adopt(
                key, p.value, Source.PERCEPT, self.cycle, p.confidence, p.ttl
            )
            if held.cycle == self.cycle and held.source is Source.PERCEPT:
                record.beliefs_changed.append(key)
            else:
                record.add_note(
                    f"kept belief {key}={held.value!r}: the new report "
                    f"(confidence {p.confidence}) is weaker"
                )
        record.percepts = {k: frozen(v) for k, v in plain.items()}

        # 2. Optionally reconsider the current commitment in light of percepts.
        current = self.intention
        if (
            percepts
            and self.reconsider is not None
            and current is not None
            and self.reconsider(current, dict(plain))
        ):
            dropped = current.desire.description
            self._finish(current, IntentionStatus.DROPPED, record)
            record.add_note(f"reconsidered after new percepts; dropped: {dropped}")

        # 3. Decide what to work on. The LLM is consulted only if the agent
        #    is not already committed.
        intention = yield from self._select(record)
        if intention is None:
            return

        # A failed step whose replan could not be obtained (the LLM call
        # raised) is replanned now; the step itself is not run again.
        if intention.pending_replan is not None:
            record.intention = intention.desire.description
            record.add_note("retrying the replan of a failed step")
            yield from self._replan(intention, record)
            return

        # 4. Execute the next step of the committed intention.
        step = intention.current_step
        if step is None:
            self._finish(intention, IntentionStatus.SUCCEEDED, record)
            return
        action = self.actions[step.action]
        record.action = step.action
        record.args = frozen(step.args)
        record.rationale = step.rationale
        record.intention = intention.desire.description
        record.committed_cycle = intention.committed_cycle
        # What it believed when it acted.
        record.beliefs = {k: frozen(v) for k, v in self.beliefs.as_dict().items()}
        record.executed = f"{step.action}({step.args})"

        blocked = self._blocked(step, action)
        if blocked is None and action.requires_approval:
            if self.approver is None:
                blocked = "needs approval, and the agent has no approver"
            elif not (yield ("approve", step, intention)):
                blocked = "approval denied"
            else:
                blocked = _misfit(step, action)  # the approver may edit args
        # Guards and the approver may have changed the arguments: record what
        # is actually run (or was blocked), not what was planned.
        args = frozen(step.args)
        record.args = frozen(args)
        record.executed = f"{step.action}({args})"
        if blocked is not None:
            record.blocked = blocked
            result = fail(f"blocked: {blocked}")
        else:
            # The action gets its own copy, so it cannot rewrite the plan.
            result = yield ("act", action, args)
        record.result_ok = result.ok
        record.observation = frozen(result.observation)
        intention.taken.append(
            {
                "cycle": self.cycle,
                "action": step.action,
                "args": frozen(record.args),
                "ok": result.ok,
                "observation": frozen(result.observation),
            }
        )

        # 5. Observation becomes a belief either way.
        self.beliefs.adopt(
            f"last_result.{step.action}", result.observation, Source.ACTION, self.cycle
        )
        record.beliefs_changed.append(f"last_result.{step.action}")

        # 6. Update the intention.
        if result.ok:
            intention.advance()
            if intention.done:
                self._finish(intention, IntentionStatus.SUCCEEDED, record)
        else:
            yield from self._handle_failure(intention, step, result.observation, record)

    def _select(self, record: CycleRecord) -> Ask[Optional[Intention]]:
        """Pick the intention to work on this cycle: the most urgent of the
        live intentions and the queued goals. With neither, deliberate."""
        current = self.intention
        live = [i for i in self.intentions if i.status in _LIVE]
        # max() keeps the first of equals: the active intention, then the
        # longest-suspended one. Equal urgency never preempts.
        ordered = ([current] if current else []) + [i for i in live if i is not current]
        top = max(ordered, key=lambda i: i.desire.priority, default=None)
        queued = max(self.desires, key=lambda d: d.priority, default=None)

        if queued is not None and (
            top is None or queued.priority > top.desire.priority
        ):
            record.chosen = queued.description
            record.chosen_id = queued.id
            record.deliberation_reason = f"pursued goal, priority {queued.priority}"
            intention = yield from self._commit(queued, record)
            # Only now: whatever goes wrong while planning (a bad reply, a
            # network error, a cancelled task), the goal stays queued.
            self.desires.remove(queued)
            if current is not None:
                current.status = IntentionStatus.SUSPENDED
                record.add_note(f"preempted: {current.desire.description}")
            return intention

        if top is not None:
            if top.status is IntentionStatus.SUSPENDED:
                # Only one intention is active at a time. Normal running never
                # lets a suspended intention outrank the active one, but a
                # restored snapshot can, so the active one yields here.
                if current is not None:
                    current.status = IntentionStatus.SUSPENDED
                    record.add_note(f"preempted: {current.desire.description}")
                top.status = IntentionStatus.ACTIVE
                record.add_note(f"resumed: {top.desire.description}")
            return top

        try:
            options, chosen, reason = yield from self._ask(
                record,
                "deliberate",
                self.deliberator.options_prompt(
                    self.goal_context, self.beliefs, self.actions, self.cycle
                ),
                self.deliberator.parse_options,
            )
        except DeliberationError as e:
            record.add_note(f"deliberation error: {e}")
            raise
        record.options = [f"{d.id}: {d.description}" for d in options]
        record.considered = [d.to_dict() for d in options]
        record.deliberation_reason = reason
        if chosen is None:
            record.idle = True
            record.add_note(_IDLE)
            return None
        record.chosen = chosen.description
        record.chosen_id = chosen.id
        return (yield from self._commit(chosen, record))

    def _commit(self, desire: Desire, record: CycleRecord) -> Ask[Intention]:
        """Plan ``desire`` and commit to it."""
        actions = self.actions
        try:
            steps, plan_reason = yield from self._ask(
                record,
                "plan",
                self.deliberator.plan_prompt(
                    desire, self.beliefs, actions, self.goal_context, self.cycle
                ),
                lambda reply: self.deliberator.parse_plan(reply, actions),
            )
        except DeliberationError as e:
            record.add_note(f"planning error: {e}")
            raise
        intention = Intention(desire=desire, plan=steps, committed_cycle=self.cycle)
        self.intentions.append(intention)
        record.plan = [s.action for s in steps]
        record.add_note(plan_reason)
        return intention

    def _ask(
        self,
        record: CycleRecord,
        purpose: str,
        prompt: str,
        parse: Callable[[Any], T],
    ) -> Ask[T]:
        """Ask the LLM and validate the reply. An invalid reply is shown back
        to the LLM with the reason, up to ``repair_attempts`` times."""
        attempt = prompt
        for tries_left in range(self.repair_attempts, -1, -1):
            reply = yield ("llm", attempt)
            if self.record_llm:
                record.llm_calls.append(
                    {
                        "purpose": purpose,
                        "prompt": attempt,
                        "response": frozen(reply),
                    }
                )
            try:
                return parse(reply)
            except DeliberationError as e:
                if not tries_left:
                    raise
                record.add_note(f"asked the LLM to repair its {purpose} reply: {e}")
                attempt = self.deliberator.repair_prompt(prompt, reply, e)
        raise AssertionError("unreachable")  # pragma: no cover

    def _blocked(self, step: Step, action: RegisteredAction) -> Optional[str]:
        """Why the architecture refuses to run ``step``, or None."""
        for guard in self.guards:
            reason = guard(step, self.beliefs)
            if reason:
                return str(reason)
        return _misfit(step, action) or action.check_precondition(self.beliefs)

    def _handle_failure(
        self,
        intention: Intention,
        step: Step,
        observation: Any,
        record: CycleRecord,
    ) -> Ask[None]:
        if intention.replans >= self.max_replans:
            self._finish(intention, IntentionStatus.FAILED, record)
            return
        intention.replans += 1
        intention.pending_replan = {
            "step": step.to_dict(),
            "observation": frozen(observation),
        }
        yield from self._replan(intention, record)

    def _replan(self, intention: Intention, record: CycleRecord) -> Ask[None]:
        """Ask for a new plan after ``intention.pending_replan``'s failed
        step. If the LLM call itself raises, the request stays pending and is
        retried next cycle."""
        pending = intention.pending_replan
        assert pending is not None
        step = Step.from_dict(pending["step"])
        actions = self.actions
        try:
            revised, reason = yield from self._ask(
                record,
                "replan",
                self.deliberator.replan_prompt(
                    intention.desire,
                    step,
                    pending.get("observation"),
                    self.beliefs,
                    actions,
                    self.goal_context,
                    self.cycle,
                    taken=intention.taken,
                ),
                lambda reply: self.deliberator.parse_replan(reply, actions),
            )
        except DeliberationError as e:
            intention.pending_replan = None
            record.add_note(f"replan error: {e}")
            self._finish(intention, IntentionStatus.FAILED, record)
            return
        intention.pending_replan = None
        if revised is None:
            record.add_note(f"gave up: {reason}")
            self._finish(intention, IntentionStatus.DROPPED, record)
            return
        intention.advance()  # move past the failed step
        intention.replace_remaining(revised)
        record.add_note(f"replanned: {reason}")
        record.plan = [s.action for s in revised]

    def _finish(
        self, intention: Intention, status: IntentionStatus, record: CycleRecord
    ) -> None:
        intention.status = status
        record.intention_status = status.value
        if status is IntentionStatus.SUCCEEDED:
            # An LLM-proposed goal's id is the LLM's choice: keep it out of
            # "achieved.<id>", which preconditions may rely on for your goals.
            desire = intention.desire
            key = f"achieved.{'proposed.' if desire.proposed else ''}{desire.id}"
            self.beliefs.adopt(key, True, Source.INFERENCE, self.cycle)
        self.intentions.remove(intention)


def _misfit(step: Step, action: RegisteredAction) -> Optional[str]:
    """Why the step's (possibly edited) arguments no longer fit, or None."""
    problem = action.check_args(step.args)
    return None if problem is None else f"arguments do not fit: {problem}"


def _as_result(name: str, result: Any) -> ActionResult:
    """A return value that is not an ActionResult is a failed step (and so
    triggers a replan), not a crash of the whole agent."""
    if isinstance(result, ActionResult):
        return result
    return fail(
        f"action {name!r} returned {type(result).__name__}, not an "
        "ActionResult; return ok(...) or fail(...)"
    )


def _discard(awaitable: Any) -> None:
    """Close a coroutine we are not going to await, so Python does not warn."""
    close = getattr(awaitable, "close", None)
    if close is not None:
        close()
