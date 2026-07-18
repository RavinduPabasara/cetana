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

from .actions import ActionRegistry, ActionResult, fail, ok
from .agent import BDIAgent
from .beliefs import Belief, BeliefStore, Source
from .deliberation import LLM, DeliberationError, Deliberator
from .intentions import Desire, Intention, IntentionStatus, Step
from .trace import CycleRecord, Trace

__version__ = "0.1.0"

__all__ = [
    "BDIAgent",
    "ActionRegistry",
    "ActionResult",
    "ok",
    "fail",
    "Belief",
    "BeliefStore",
    "Source",
    "Desire",
    "Intention",
    "IntentionStatus",
    "Step",
    "Deliberator",
    "DeliberationError",
    "LLM",
    "Trace",
    "CycleRecord",
    "__version__",
]
