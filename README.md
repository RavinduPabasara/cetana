# cetana

**Auditable BDI agents — a cognitive architecture for the LLM era.**

[![PyPI version](https://img.shields.io/pypi/v/cetana.svg)](https://pypi.org/project/cetana/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Most LLM agents are a prompt loop: state lives in a transcript, "goals" are
whatever the last completion implied, and nobody can say *why* the agent did
what it did. The classical answer to exactly this problem is 30 years old:
the **Belief–Desire–Intention** architecture (Bratman 1987; Rao & Georgeff
1995) — explicit mental state, deliberate commitment, coherent behaviour
over time.

`cetana` is BDI rebuilt for LLMs, on one principle:

> **The architecture decides when to think. The LLM decides what to think.**

- **Beliefs** are a revisable, sourced, timestamped store with confidence
  and expiry — not lines in a prompt
- **Intentions** are commitments: the agent does *not* re-deliberate every
  cycle, so behaviour is stable, cheap, and predictable
- The **LLM is consulted at exactly two points** — option generation and
  planning — through a provider-agnostic `(prompt) -> str` callable
- **Safety is enforced by the architecture, not requested of the LLM**:
  plans may only use registered actions with arguments of the right names
  and types, and approval gates, preconditions and guards are checked in
  code before anything runs
- Every cycle is recorded: `agent.why("cook")` answers *"why did you do
  that?"*, `agent.why_not("nap")` answers *"why didn't you?"*, and a stored
  trace can be **replayed** exactly, with no API calls

Zero dependencies. Any LLM client, sync or async. Fully deterministic under
test (script the LLM, assert the behaviour).

*cetanā* (චේතනා) is the Pali term for volition — in Buddhist psychology,
the mental factor that directs the mind toward action.

## Installation

```bash
pip install cetana
```

## Quick start

```python
from cetana import ActionRegistry, BDIAgent, ok, fail

actions = ActionRegistry()

@actions.register("check_fridge", "See what ingredients are available")
def check_fridge():
    return ok({"rice": True, "eggs": 2})

@actions.register("cook", "Cook a named dish")
def cook(dish):
    return ok(f"{dish} ready")

# Any callable (prompt: str) -> str works: a stub, a local model, any SDK.
# For Claude there is a ready-made one:  pip install "cetana[anthropic]"
from cetana.llms import anthropic_llm
llm = anthropic_llm()   # claude-opus-5-5; credentials from the environment

agent = BDIAgent("Feed the household dinner", llm, actions)
agent.believe("time", "evening")

agent.run()

print(agent.explain())
# cycle 1:
#   options: cook_dinner: Cook rice for dinner; wait: ...
#   committed to: Cook rice for dinner — it's evening and rice is available
#   plan: check_fridge -> cook
#   executed: check_fridge({}) [ok] obs={'rice': True, 'eggs': 2}
# cycle 2:
#   executed: cook({'dish': 'rice'}) [ok] obs='rice ready'
#   intention: succeeded
```

## Ask it why

`explain()` is the full history. `why()` answers the question for a single
action: the step's rationale, the intention it served and why the agent
committed to it, and what the agent believed at that moment.

```python
print(agent.why("cook"))
# cycle 2: cook(dish='rice') [ok]
#   because: rice is the only ingredient on hand
#   serving: Cook rice for dinner (committed in cycle 1: it's evening and rice is available)
#   believing: last_result.check_fridge={'rice': True, 'eggs': 2}, time='evening'
#   observed: 'rice ready'

why = agent.why()          # most recent action
why = agent.why(cycle=1)   # whatever ran in cycle 1
why.rationale, why.intention, why.beliefs   # all plain attributes
```

Nothing is reconstructed after the fact or asked of the LLM again: every
field was recorded when the action ran.

For an audit log, export the whole trace:

```python
agent.trace.to_json(indent=2)   # or .to_dict()
```

## Ask it why not

```python
print(agent.why_not("nap"))
# cycle 1: considered 'Take a nap' (priority 0.2)
#   committed instead to: Cook rice for dinner
#   because: it's evening and rice is available
```

## Safety the LLM cannot talk its way past

The planner proposes; the architecture decides whether a step may run.

```python
@actions.register("send_email", "Send the drafted email", requires_approval=True)
def send_email(to: str): ...

@actions.register(
    "archive", "Archive the thread",
    precondition=lambda beliefs: None if beliefs.get("replied") else "not replied yet",
)
def archive(): ...

def office_hours(step, beliefs):          # a guard: return a reason to block
    if step.action == "send_email" and beliefs.get("hour", 12) >= 22:
        return "no emails after 10pm"

agent = BDIAgent(
    "Handle my inbox", llm, actions,
    approver=lambda step, intention: input(f"Run {step.action}? ") == "y",
    guards=[office_hours],
)
```

- `requires_approval` actions run only if your `approver` says yes. With no
  approver they never run.
- A `precondition` is checked against the agent's beliefs at execution time.
- `guards` see every step before it runs.
- Type hints on an action are enforced: `cups: int` rejects `"two"` at
  planning time, before anything executes.

A blocked step is a failed step: it is recorded with the reason
(`why.blocked`), the planner is told, and it may replan around it — but it
cannot make the step run.

## Goals, priorities and interruptions

Besides letting the LLM propose what to pursue, you can hand the agent goals:

```python
agent.pursue("Write the weekly report", priority=0.4)
agent.step()                                   # starts the report
agent.pursue("Deal with the fire alarm", priority=0.9)
agent.run()
# the report is suspended, the alarm handled, then the report resumes
```

Goals are planned only when their turn comes, so plans are made against
current beliefs. A more urgent goal suspends the current intention rather
than dropping it; equal urgency never preempts.

## Beliefs with confidence and a shelf life

```python
from cetana import Percept

agent = BDIAgent(goal, llm, actions, belief_decay=0.9, forget_below=0.2)
agent.believe("door", "closed", confidence=0.9)
agent.step({
    "door": Percept("open", confidence=0.4),   # weaker: the belief is kept
    "smell": Percept("smoke", ttl=3),          # forgotten after 3 cycles
})
```

A weaker report does not overwrite a stronger belief (it goes to
`beliefs.rejected`, so the refusal is auditable). Confidence can decay with
age, so an old belief eventually yields to a fresh one, and beliefs can
expire. The LLM is shown each belief's current confidence.

## Record, replay, resume

Every prompt and reply is in the trace, so a production run can be
reproduced exactly, offline:

```python
stored = agent.trace.to_json()                 # ship this to your logs

from cetana import Trace
llm = Trace.from_json(stored).replay_llm()     # the recorded replies, in order
BDIAgent(goal, llm, actions).run()             # same run, no API calls
```

Replay is strict by default: if a code or prompt change makes the agent ask
the LLM something different, it raises `ReplayError` at the call that
diverged. That turns any stored trace into a regression test.

To stop and continue later, save the whole mental state:

```python
saved = agent.snapshot()                       # plain data; json.dumps works
agent = BDIAgent.restore(saved, llm, actions)  # carries on mid-plan
```

## Async

```python
agent = BDIAgent(goal, async_llm, actions)     # async LLM, actions, approver
await agent.arun()                             # or: await agent.astep(percepts)
```

Sync and async agents run the same cycle code, so they behave identically.

## Unreliable LLM output

```python
agent = BDIAgent(goal, llm, actions, repair_attempts=1)
```

An invalid reply (bad JSON, an unknown action, wrong argument types) is sent
back to the LLM once with the exact reason it was rejected. Off by default,
so the number of LLM calls stays predictable. If your client uses a
provider's structured-output mode, return the parsed `dict` instead of text;
`cetana.OPTIONS_SCHEMA` and `cetana.PLAN_SCHEMA` describe the shapes.

For live monitoring, pass `on_cycle=print` (or your logger): it receives
each finished `CycleRecord`.

## The cycle

```
percepts ──> revise beliefs ──> committed? ──yes──> safety checks ──> execute ──> observe
                                   │ no                 │ blocked                    │
                                   └─> deliberate (LLM) ─> commit        replan <────┘ on failure
```

Deterministic architecture code does perception, belief revision, commitment
bookkeeping, execution, and failure accounting. The LLM fills two cognitive
gaps — *what is worth pursuing?* and *how?* — and on step failure, a bounded
replan (*still worth it? new plan or give up?*).

## Why commitment matters

A prompt-loop agent reconsiders everything every turn — one odd completion
and it wanders. A BDI agent deliberates, commits, and then *executes* until
the intention succeeds, fails, or is deliberately dropped. Fewer LLM calls,
stabler behaviour, and a meaningful answer to "what is the agent doing right
now?": read `agent.intention`.

Commitment is the default, not a cage. Pass `reconsider` to decide when new
percepts should break it:

```python
def reconsider(intention, percepts):
    return percepts.get("guests_cancelled", False)

agent = BDIAgent("Feed the household dinner", llm, actions, reconsider=reconsider)
```

It is plain Python, so *when* to reconsider stays an architectural decision
you can test, rather than something the LLM is asked every cycle.

## When things go wrong

| What happens | What the agent does |
|---|---|
| An action raises, or returns something other than `ok()` / `fail()` | The step fails with the error as its observation, and the agent replans |
| A plan names an unknown action, or arguments the action doesn't accept | `DeliberationError` (while replanning: the intention fails) |
| The LLM's reply is not a JSON object of the expected shape, or gives a priority outside 0–1 | `DeliberationError` |
| The LLM call itself raises (a timeout, a rate limit) | The error reaches you; goals and intentions are kept, so you can call `step()` again. A replan that could not be obtained is retried; the failed step is not run again |
| The LLM "chooses" an option it never proposed | `DeliberationError` (it is not treated as choosing to idle) |
| A guard, precondition or approver blocks a step | The step fails with `blocked: <reason>`, and the agent replans |
| The replanner gives up, or returns an empty plan | The intention is dropped, never marked achieved |
| `run()` reaches `max_cycles` with work left | A `RuntimeWarning`, and a note in the trace; call `run()` again to continue |
| Replans run out (`max_replans`) | The intention fails |

Every one of these is recorded in the trace, so `agent.explain()` shows it.

## Testing your agent

The LLM port makes agents deterministic under test:

```python
class ScriptedLLM:
    def __init__(self, *responses):
        self.responses = list(responses)
    def __call__(self, prompt):
        return self.responses.pop(0)
```

Script deliberation, assert on `agent.trace` — no API key, no flakiness.
This library's own test suite works exactly this way.

## Status & roadmap

0.4.0. The core loop, safety checks, goal scheduling, belief confidence,
explanations, replay, persistence and async are implemented and covered by
the test suite (which runs entirely on scripted LLMs). It is still a young
library: the API may change before 1.0, and it has not yet been proven in
large production deployments. See the [changelog](CHANGELOG.md).

Planned: several intentions progressing in the same cycle, plan libraries
(reusing plans that worked), and adapters for more providers. The design is
discussed in my [Artificial Cognitive Systems
series](https://medium.com/@karurpabe) on Medium.

## License

MIT — see [LICENSE](LICENSE).

## Author

**Ravindu Pabasara Karunarathna** — also the author of
[tokscope](https://github.com/RavinduPabasara/tokscope),
[slnic](https://pypi.org/project/slnic/), and
[sinhaladate](https://pypi.org/project/sinhaladate/).
