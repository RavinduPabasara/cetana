"""cetana demo: a scripted-LLM agent you can run with no API key.

    python examples/demo.py

Shows the full cognitive lifecycle — deliberation, commitment, a step
failure, a replan, and the audit trail — with a deterministic fake LLM so
the demo always behaves the same.
"""

import json

from cetana import ActionRegistry, BDIAgent, fail, ok

actions = ActionRegistry()


@actions.register("check_pantry", "See which ingredients are available")
def check_pantry():
    return ok({"rice": True, "bread": False})


@actions.register("make_toast", "Toast bread (requires bread)")
def make_toast():
    return fail("no bread in the pantry")


@actions.register("cook_rice", "Cook a pot of rice")
def cook_rice(cups=1):
    return ok(f"{cups} cups of rice ready")


SCRIPT = [
    json.dumps(
        {
            "options": [
                {
                    "id": "toast",
                    "description": "Make toast for breakfast",
                    "priority": 0.8,
                },
                {"id": "rice", "description": "Cook rice", "priority": 0.6},
            ],
            "chosen": "toast",
            "reason": "toast is quicker",
        }
    ),
    json.dumps(
        {
            "plan": [
                {
                    "action": "check_pantry",
                    "args": {},
                    "rationale": "verify ingredients",
                },
                {"action": "make_toast", "args": {}, "rationale": "toast the bread"},
            ],
            "reason": "check first, then toast",
        }
    ),
    json.dumps(
        {
            "plan": [
                {
                    "action": "cook_rice",
                    "args": {"cups": 2},
                    "rationale": "bread is out, rice is in",
                }
            ],
            "reason": "no bread — switch to rice",
        }
    ),
]
responses = iter(SCRIPT)


def scripted_llm(prompt: str) -> str:
    return next(responses)


agent = BDIAgent("Make breakfast for two people", scripted_llm, actions)
agent.believe("people_to_feed", 2)
agent.run(percepts={"time": "morning"})

print("=== agent.explain() ===")
print(agent.explain())
print()
print("=== final beliefs ===")
print(agent.beliefs.render())
