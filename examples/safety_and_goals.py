"""Approval gates, preemption, why / why-not, and replay — no API key needed.

The LLM here is scripted, so the run is deterministic. Swap in a real one
(for example ``cetana.llms.anthropic_llm()``) and nothing else changes.

    python examples/safety_and_goals.py
"""

import json

from cetana import ActionRegistry, BDIAgent, Trace, ok

actions = ActionRegistry()


@actions.register("draft_report", "Write the next section of the report")
def draft_report(section: str):
    return ok(f"drafted {section}")


@actions.register("silence_alarm", "Silence the fire alarm", requires_approval=True)
def silence_alarm():
    return ok("alarm silenced")


@actions.register("call_fire_service", "Call the fire service")
def call_fire_service():
    return ok("fire service on the way")


def scripted(*replies):
    queue = [json.dumps(r) for r in replies]
    return lambda prompt: queue.pop(0)


REPLIES = (
    {
        "plan": [
            {
                "action": "draft_report",
                "args": {"section": "intro"},
                "rationale": "start at the top",
            },
            {
                "action": "draft_report",
                "args": {"section": "results"},
                "rationale": "then the findings",
            },
        ],
        "reason": "write it in order",
    },
    {
        "plan": [{"action": "silence_alarm", "rationale": "stop the noise"}],
        "reason": "quickest fix",
    },
    {
        "plan": [
            {
                "action": "call_fire_service",
                "rationale": "a person refused to silence it",
            }
        ],
        "reason": "escalate instead",
    },
)


def approver(step, intention):
    print(f"  [approver] {step.action}? -> no")
    return False


agent = BDIAgent("Run the office", scripted(*REPLIES), actions, approver=approver)
agent.pursue("Write the weekly report", priority=0.4)
agent.step()
agent.pursue("Deal with the fire alarm", priority=0.9)
agent.run()

print(agent.explain())
print()
print(agent.why("silence_alarm"))
print()
print(agent.why("call_fire_service"))

# Replay the stored trace: same decisions, no LLM.
replayed = BDIAgent(
    "Run the office",
    Trace.from_json(agent.trace.to_json()).replay_llm(),
    actions,
    approver=lambda step, intention: False,
)
replayed.pursue("Write the weekly report", priority=0.4)
replayed.step()
replayed.pursue("Deal with the fire alarm", priority=0.9)
replayed.run()
print()
print("replay matches:", replayed.explain() == agent.explain())
