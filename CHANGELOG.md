# Changelog

## 0.3.0

### Added
- **Explanations.** `agent.why(action=None, cycle=None)` explains one executed
  action: the step's rationale, the intention it served, why the agent
  committed to it, the beliefs held when it ran, and what was observed.
  `agent.why_not(option)` explains why a considered option was passed over.
- **Safety checks enforced by the architecture.** Actions can be registered
  with `requires_approval=True` (the agent's `approver` must agree; with no
  approver they never run) and with a `precondition` on beliefs. `guards` on
  the agent see every step before it runs. A blocked step is recorded with
  its reason and treated as a failed step.
- **Typed arguments.** Simple type hints on actions (`int`, `float`, `str`,
  `bool`, `list`, `dict`, `Optional`) are checked at planning time and shown
  to the planner.
- **Goals and scheduling.** `agent.pursue(description, priority)` queues an
  explicit goal. The most urgent goal runs first; a more urgent goal suspends
  the current intention (new `IntentionStatus.SUSPENDED`), which later
  resumes. `agent.intentions` and `agent.desires` expose the state.
- **Belief confidence.** Beliefs carry a confidence and an optional
  time-to-live. A weaker report does not replace a stronger belief
  (`BeliefStore.rejected`), confidence can decay per cycle (`belief_decay`),
  and weak or expired beliefs are forgotten (`forget_below`, `ttl`). Wrap a
  percept in `Percept(value, confidence, ttl)` to use this.
- **Record and replay.** The trace records every prompt and reply.
  `Trace.replay_llm()` replays them, reproducing a run with no API calls and
  raising `ReplayError` where a changed agent diverges. `Trace.to_json()`,
  `Trace.from_json()`, `to_dict()`, `from_dict()`.
- **Persistence.** `agent.snapshot()` and `BDIAgent.restore()` save and resume
  an agent mid-plan.
- **Async.** `agent.astep()` / `agent.arun()` accept async LLMs, actions and
  approvers, sharing one implementation of the cycle with the sync API.
- **Repair.** `repair_attempts=N` sends an invalid LLM reply back with the
  reason it was rejected.
- **Structured replies.** An LLM callable may return a parsed `dict`;
  `OPTIONS_SCHEMA` and `PLAN_SCHEMA` describe the expected shapes. JSON
  surrounded by prose containing stray braces is now found.
- **Anthropic adapter.** `cetana.llms.anthropic_llm()` and
  `async_anthropic_llm()`, installed with `pip install "cetana[anthropic]"`.
- `on_cycle` callback for live monitoring; `explain()` shows each step's
  rationale, forgotten beliefs, and blocked steps.

### Fixed
- If the LLM chose an option id that was not among the options it proposed,
  the agent silently went idle. This now raises `DeliberationError`.
- The planner's per-step rationale was parsed but never recorded.
- `anthropic_llm(betas=[...])` dropped the fallback beta header while still
  sending `fallbacks`, which the API rejects; the header is now added to the
  caller's betas.
- Resuming a suspended intention that outranks the active one (possible after
  `restore()` of an edited snapshot) left two intentions active; the active
  one is now suspended.

### Changed
- `explain()` output has additional lines (`because:`, `beliefs forgotten:`).
- `run()` now continues until every queued goal is resolved, not just the
  first intention. With a single goal the behaviour is unchanged.
- The replan budget (`max_replans`) is counted per intention.

## 0.2.0
- Action exceptions and bad return values are failed steps, not crashes.
- Optional `reconsider` hook for dropping a commitment on new percepts.
- Plan arguments are checked against action signatures before anything runs.

## 0.1.0
- Initial release.
