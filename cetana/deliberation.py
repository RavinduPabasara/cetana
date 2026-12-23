"""Deliberation: the points where an LLM fills cognitive gaps.

The architecture decides *when* to think; the LLM decides *what* to think.
Only two decisions are delegated:

1. **Option generation + filtering** — given beliefs and available actions,
   propose desires and choose which one to commit to.
2. **Planning** — given a committed desire, produce a concrete step sequence
   using only registered actions (and revise it when a step fails).

Everything else — belief revision, commitment persistence, scheduling,
execution, safety checks, success/failure bookkeeping — is deterministic
architecture code.

An LLM is any callable taking the prompt and returning either text that
contains a JSON object, or an already-parsed ``dict`` (for clients using a
provider's structured-output mode; ``OPTIONS_SCHEMA`` and ``PLAN_SCHEMA``
describe the expected shapes). The library has no provider dependency, so a
stub function works for tests and any client works in production.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .actions import ActionRegistry
from .beliefs import BeliefStore
from .intentions import Desire, Step

# (prompt) -> str | dict. With ``BDIAgent.astep`` it may also be async.
LLM = Callable[[str], Any]


class DeliberationError(RuntimeError):
    """The LLM's response could not be turned into a valid decision."""


OPTIONS_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "options": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "description": {"type": "string"},
                    "priority": {"type": "number", "description": "from 0 to 1"},
                },
                "required": ["id", "description"],
            },
        },
        "chosen": {"type": ["string", "null"]},
        "reason": {"type": "string"},
    },
    "required": ["options", "chosen", "reason"],
}

PLAN_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "plan": {
            "type": ["array", "null"],
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "args": {"type": "object"},
                    "rationale": {"type": "string"},
                },
                "required": ["action"],
            },
        },
        "reason": {"type": "string"},
    },
    "required": ["plan", "reason"],
}


def _extract_json(response: Any, *keys: str) -> Dict[str, Any]:
    """Turn an LLM response into a dict: either it already is one, or it is
    text containing a JSON object (optionally in a code fence, optionally
    surrounded by prose).

    Only objects with at least one of ``keys`` count as the answer. That skips
    unrelated JSON in the prose, and stops a truncated reply from being
    mistaken for one of the smaller objects inside it.
    """
    if isinstance(response, Mapping):
        return dict(response)
    if not isinstance(response, str):
        raise DeliberationError(
            f"LLM must return text or a dict, got {type(response).__name__}"
        )
    decoder = json.JSONDecoder()
    first_error: Optional[json.JSONDecodeError] = None
    answer: Optional[Dict[str, Any]] = None
    start = response.find("{")
    while start != -1:
        try:
            obj, end = decoder.raw_decode(response, start)
        except json.JSONDecodeError as e:
            first_error = first_error or e
            start = response.find("{", start + 1)
            continue
        if any(key in obj for key in keys):
            # An object that opens a code fence is the answer; failing that,
            # the first one is. Fences *inside* an object are never looked at,
            # because the scan resumes after the object's end.
            if re.search(r"```(?:json)?\s*$", response[:start]):
                return dict(obj)
            answer = answer or obj
        start = response.find("{", end)
    if answer is not None:
        return answer
    if first_error is not None:
        raise DeliberationError(
            f"invalid JSON in LLM response: {first_error}"
        ) from first_error
    raise DeliberationError(
        f"no JSON object with {' or '.join(map(repr, keys))} found in LLM "
        f"response: {response[:200]!r}"
    )


def _parse_options(raw: Any) -> List[Desire]:
    if not isinstance(raw, list):
        raise DeliberationError(f"'options' must be a list, got {raw!r}")
    options = []
    for i, o in enumerate(raw):
        if not isinstance(o, dict):
            raise DeliberationError(f"each option must be an object, got {o!r}")
        try:
            priority = float(o.get("priority", 0.5))
        except (TypeError, ValueError):
            raise DeliberationError(
                f"option priority must be a number, got {o.get('priority')!r}"
            ) from None
        if not 0.0 <= priority <= 1.0:  # also false for NaN
            # The same range pursue() accepts. Beyond it, an option could
            # never be preempted by the caller's own goals.
            raise DeliberationError(
                f"option priority must be between 0 and 1, got {priority}"
            )
        options.append(
            Desire(
                id=str(o.get("id", f"opt{i}")),
                description=str(o.get("description", "")),
                priority=priority,
                proposed=True,
            )
        )
    return options


OPTIONS_PROMPT = """\
You are the deliberation faculty of a BDI (belief-desire-intention) agent.

The agent's goal context:
{context}

Current beliefs:
{beliefs}

Available actions:
{actions}

Propose up to {max_options} candidate goals (desires) the agent could pursue
right now, then choose the single best one to commit to. Each priority is a
number from 0 to 1, higher meaning more urgent. Respond with JSON:

{{"options": [{{"id": "short_id", "description": "...", "priority": 0.0}}],
 "chosen": "short_id",
 "reason": "one sentence"}}

If nothing is worth pursuing (the goal context is satisfied or unreachable),
respond {{"options": [], "chosen": null, "reason": "..."}}.
"""


PLAN_PROMPT = """\
You are the planning faculty of a BDI agent.

The agent's overall goal context:
{context}

Committed goal: {desire}

Current beliefs:
{beliefs}

Available actions (you may ONLY use these):
{actions}

Produce a short plan (1-{max_steps} steps). Respond with JSON:

{{"plan": [{{"action": "action_name", "args": {{}}, "rationale": "why"}}],
 "reason": "one sentence on the strategy"}}
"""


REPLAN_PROMPT = """\
You are the planning faculty of a BDI agent. A step just FAILED.

The agent's overall goal context:
{context}

Committed goal: {desire}

Steps already taken for this goal, oldest first (do not repeat one that
succeeded unless the goal needs it done again):
{taken}

Failed step: {failed_step} — observation: {observation!r}

Current beliefs:
{beliefs}

Available actions (you may ONLY use these):
{actions}

Either produce a revised plan for the remaining work, or give up. Respond
with JSON:

{{"plan": [{{"action": "action_name", "args": {{}}, "rationale": "why"}}],
 "reason": "..."}}

To give up respond {{"plan": null, "reason": "..."}}.
"""


REPAIR_PROMPT = """\
{prompt}
Your previous reply was rejected: {error}

Previous reply:
{response}

Reply again with only the corrected JSON object.
"""


def _render_taken(taken: Sequence[Mapping[str, Any]], limit: int = 200) -> str:
    if not taken:
        return "(none)"
    lines = []
    for t in taken:
        args = ", ".join(f"{k}={v!r}" for k, v in dict(t.get("args") or {}).items())
        observed = repr(t.get("observation"))
        if len(observed) > limit:
            observed = observed[:limit] + "..."
        status = "ok" if t.get("ok") else "FAILED"
        lines.append(
            f"- cycle {t.get('cycle')}: {t.get('action')}({args}) -> {status}: "
            f"{observed}"
        )
    return "\n".join(lines)


class Deliberator:
    """Builds the deliberation prompts and validates the replies.

    The ``*_prompt`` and ``parse_*`` methods are pure, so the agent can run
    them with a sync or an async LLM. ``deliberate``, ``plan`` and ``replan``
    are the same steps composed around a direct, synchronous LLM call.
    """

    def __init__(self, llm: LLM, max_options: int = 4, max_steps: int = 6) -> None:
        self.llm = llm
        self.max_options = max_options
        self.max_steps = max_steps

    # -- option generation ----------------------------------------------------

    def options_prompt(
        self,
        context: str,
        beliefs: BeliefStore,
        actions: ActionRegistry,
        cycle: Optional[int] = None,
    ) -> str:
        return OPTIONS_PROMPT.format(
            context=context,
            beliefs=beliefs.render(cycle),
            actions=actions.render(),
            max_options=self.max_options,
        )

    @staticmethod
    def parse_options(response: Any) -> Tuple[List[Desire], Optional[Desire], str]:
        data = _extract_json(response, "options", "chosen")
        options = _parse_options(data.get("options") or [])
        chosen_id = data.get("chosen")
        chosen = next((d for d in options if d.id == chosen_id), None)
        if chosen_id is not None and chosen is None:
            # Choosing something it never proposed is a malformed decision,
            # not a decision to stay idle.
            raise DeliberationError(
                f"chosen option {chosen_id!r} is not among the proposed options "
                f"{[d.id for d in options]}"
            )
        return options, chosen, str(data.get("reason", ""))

    def deliberate(
        self, context: str, beliefs: BeliefStore, actions: ActionRegistry
    ) -> Tuple[List[Desire], Optional[Desire], str]:
        """Generate options and choose one. Returns (options, chosen, reason)."""
        return self.parse_options(
            self.llm(self.options_prompt(context, beliefs, actions))
        )

    # -- planning -------------------------------------------------------------

    def plan_prompt(
        self,
        desire: Desire,
        beliefs: BeliefStore,
        actions: ActionRegistry,
        context: str = "",
        cycle: Optional[int] = None,
    ) -> str:
        return PLAN_PROMPT.format(
            context=context,
            desire=desire.description,
            beliefs=beliefs.render(cycle),
            actions=actions.render(),
            max_steps=self.max_steps,
        )

    def parse_plan(
        self, response: Any, actions: ActionRegistry
    ) -> Tuple[List[Step], str]:
        data = _extract_json(response, "plan")
        steps = self._parse_steps(data.get("plan"), actions)
        if not steps:
            raise DeliberationError("planner returned an empty plan")
        return steps, str(data.get("reason", ""))

    def plan(
        self,
        desire: Desire,
        beliefs: BeliefStore,
        actions: ActionRegistry,
        context: str = "",
    ) -> Tuple[List[Step], str]:
        prompt = self.plan_prompt(desire, beliefs, actions, context)
        return self.parse_plan(self.llm(prompt), actions)

    # -- replanning -----------------------------------------------------------

    def replan_prompt(
        self,
        desire: Desire,
        failed_step: Step,
        observation: Any,
        beliefs: BeliefStore,
        actions: ActionRegistry,
        context: str = "",
        cycle: Optional[int] = None,
        taken: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        """``taken`` is ``Intention.taken``: the steps already executed or
        blocked for this goal, so the replanner does not repeat them."""
        return REPLAN_PROMPT.format(
            taken=_render_taken(taken),
            context=context,
            desire=desire.description,
            failed_step=f"{failed_step.action}({failed_step.args})",
            observation=observation,
            beliefs=beliefs.render(cycle),
            actions=actions.render(),
        )

    def parse_replan(
        self, response: Any, actions: ActionRegistry
    ) -> Tuple[Optional[List[Step]], str]:
        """Returns (steps or None to give up, reason).

        An empty plan also counts as giving up: the failed step's work is
        still undone, so there is nothing that could make the goal succeed.
        """
        data = _extract_json(response, "plan")
        reason = str(data.get("reason", ""))
        steps = self._parse_steps(data.get("plan"), actions)
        if not steps:
            return None, reason or "replanner returned an empty plan"
        return steps, reason

    def replan(
        self,
        desire: Desire,
        failed_step: Step,
        observation: Any,
        beliefs: BeliefStore,
        actions: ActionRegistry,
        context: str = "",
    ) -> Tuple[Optional[List[Step]], str]:
        """Revise after failure. Returns (steps or None to give up, reason)."""
        prompt = self.replan_prompt(
            desire, failed_step, observation, beliefs, actions, context
        )
        return self.parse_replan(self.llm(prompt), actions)

    # -- shared ---------------------------------------------------------------

    @staticmethod
    def repair_prompt(prompt: str, response: Any, error: Exception) -> str:
        """The original prompt plus the rejected reply and why it was
        rejected, for one more attempt."""
        return REPAIR_PROMPT.format(prompt=prompt, response=response, error=error)

    @staticmethod
    def _parse_steps(raw: Any, actions: ActionRegistry) -> List[Step]:
        if raw is None:
            return []
        if not isinstance(raw, list):
            raise DeliberationError(f"'plan' must be a list, got {raw!r}")
        steps: List[Step] = []
        for s in raw:
            if not isinstance(s, dict):
                raise DeliberationError(f"each plan step must be an object, got {s!r}")
            name = str(s.get("action", ""))
            if name not in actions:
                raise DeliberationError(
                    f"plan uses unknown action {name!r}; available: "
                    f"{[a.name for a in actions]}"
                )
            args = s.get("args") or {}
            if not isinstance(args, dict):
                raise DeliberationError(f"step args must be an object, got {args!r}")
            problem = actions[name].check_args(args)
            if problem:
                raise DeliberationError(
                    f"plan calls {name} with bad arguments: {problem}"
                )
            steps.append(
                Step(
                    action=name,
                    args=copy.deepcopy(args),  # never share the LLM's own reply
                    rationale=str(s.get("rationale", "")),
                )
            )
        return steps
