"""cetana — auditable BDI (belief-desire-intention) agents with LLM deliberation.

Named for cetanā (චේතනා), the Pali term for volition — the mental factor
that directs the mind toward action.

The architecture decides when to think; the LLM decides what to think.
Beliefs, desires, intentions, and every deliberation cycle are explicit
Python objects you can inspect, test, and audit — never state buried in a
prompt transcript.

    >>> from cetana import BDIAgent, ActionRegistry, ok
    >>> actions = ActionRegistry()
    >>> @actions.register("greet", "Greet a person by name")
    ... def greet(name):
    ...     return ok(f"greeted {name}")
"""

from .actions import ActionRegistry, ActionResult, RegisteredAction, fail, ok
from .agent import BDIAgent
from .beliefs import Belief, BeliefStore, Percept, Source
from .deliberation import (
    LLM,
    OPTIONS_SCHEMA,
    PLAN_SCHEMA,
    DeliberationError,
    Deliberator,
)
from .intentions import Desire, Intention, IntentionStatus, Step
from .trace import CycleRecord, Explanation, Rejection, ReplayError, Trace

__version__ = "0.3.1"

__all__ = [
    "BDIAgent",
    "ActionRegistry",
    "ActionResult",
    "RegisteredAction",
    "ok",
    "fail",
    "Belief",
    "BeliefStore",
    "Percept",
    "Source",
    "Desire",
    "Intention",
    "IntentionStatus",
    "Step",
    "Deliberator",
    "DeliberationError",
    "LLM",
    "OPTIONS_SCHEMA",
    "PLAN_SCHEMA",
    "Trace",
    "CycleRecord",
    "Explanation",
    "Rejection",
    "ReplayError",
    "__version__",
]
