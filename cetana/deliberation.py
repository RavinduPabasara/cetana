"""Deliberation: the points where an LLM fills cognitive gaps.

The architecture decides *when* to think; the LLM decides *what* to think.
Only two decisions are delegated:

1. **Option generation + filtering** — given beliefs and available actions,
   propose desires and choose which one to commit to.
2. **Planning** — given a committed desire, produce a concrete step sequence
   using only registered actions (and revise it when a step fails).

Everything else — belief revision, commitment persistence, execution,
success/failure bookkeeping — is deterministic architecture code. An LLM is
any callable ``(prompt: str) -> str``; the library has no provider
dependency, so a stub function works for tests and any client works in
production.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from .actions import ActionRegistry
from .beliefs import BeliefStore
from .intentions import Desire, Step

LLM = Callable[[str], str]


class DeliberationError(RuntimeError):
    """The LLM's response could not be turned into a valid decision."""


def _extract_json(text: str) -> Dict[str, Any]:
    """Pull the first JSON object out of an LLM response."""
    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start = min((i for i in (text.find("{"), text.find("[")) if i != -1), default=-1)
    if start == -1:
        raise DeliberationError(f"no JSON object found in LLM response: {text[:200]!r}")
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(text[start:])
    except json.JSONDecodeError as e:
        raise DeliberationError(f"invalid JSON in LLM response: {e}") from e
    if not isinstance(obj, dict):
        raise DeliberationError(f"expected a JSON object, got {obj!r}")
    return obj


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
        options.append(
            Desire(
                id=str(o.get("id", f"opt{i}")),
                description=str(o.get("description", "")),
                priority=priority,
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
right now, then choose the single best one to commit to. Respond with JSON:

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

Failed step: {failed_step} — observation: {observation}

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


class Deliberator:
    def __init__(self, llm: LLM, max_options: int = 4, max_steps: int = 6) -> None:
        self.llm = llm
        self.max_options = max_options
        self.max_steps = max_steps

    def deliberate(
        self, context: str, beliefs: BeliefStore, actions: ActionRegistry
    ) -> Tuple[List[Desire], Optional[Desire], str]:
        """Generate options and choose one. Returns (options, chosen, reason)."""
        prompt = OPTIONS_PROMPT.format(
            context=context,
            beliefs=beliefs.render(),
            actions=actions.render(),
            max_options=self.max_options,
        )
        data = _extract_json(self.llm(prompt))
        options = _parse_options(data.get("options") or [])
        chosen_id = data.get("chosen")
        chosen = next((d for d in options if d.id == chosen_id), None)
        return options, chosen, str(data.get("reason", ""))

    def plan(
        self,
        desire: Desire,
        beliefs: BeliefStore,
        actions: ActionRegistry,
        context: str = "",
    ) -> Tuple[List[Step], str]:
        prompt = PLAN_PROMPT.format(
            context=context,
            desire=desire.description,
            beliefs=beliefs.render(),
            actions=actions.render(),
            max_steps=self.max_steps,
        )
        data = _extract_json(self.llm(prompt))
        steps = self._parse_steps(data.get("plan"), actions)
        if not steps:
            raise DeliberationError("planner returned an empty plan")
        return steps, str(data.get("reason", ""))

    def replan(
        self,
        desire: Desire,
        failed_step: Step,
        observation: Any,
        beliefs: BeliefStore,
        actions: ActionRegistry,
        context: str = "",
    ) -> Tuple[Optional[List[Step]], str]:
        """Revise after failure. Returns (steps or None to give up, reason).

        An empty plan also counts as giving up: the failed step's work is
        still undone, so there is nothing that could make the goal succeed.
        """
        prompt = REPLAN_PROMPT.format(
            context=context,
            desire=desire.description,
            failed_step=f"{failed_step.action}({failed_step.args})",
            observation=observation,
            beliefs=beliefs.render(),
            actions=actions.render(),
        )
        data = _extract_json(self.llm(prompt))
        reason = str(data.get("reason", ""))
        steps = self._parse_steps(data.get("plan"), actions)
        if not steps:
            return None, reason or "replanner returned an empty plan"
        return steps, reason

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
                Step(action=name, args=args, rationale=str(s.get("rationale", "")))
            )
        return steps
