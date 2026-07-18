"""End-to-end tests of the BDI loop with a scripted (deterministic) LLM."""

import json

import pytest

from cetana import ActionRegistry, BDIAgent, IntentionStatus, fail, ok


class ScriptedLLM:
    """Returns queued responses in order; records prompts for assertions."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("LLM called more times than scripted")
        return self.responses.pop(0)


def make_kitchen():
    actions = ActionRegistry()
    log = []

    @actions.register("boil_water", "Boil a pot of water")
    def boil_water():
        log.append("boil_water")
        return ok("water boiling")

    @actions.register("add_rice", "Add rice to the pot")
    def add_rice(cups=1):
        log.append(f"add_rice:{cups}")
        return ok(f"added {cups} cups")

    @actions.register("burn_toast", "This action always fails")
    def burn_toast():
        log.append("burn_toast")
        return fail("the toast is on fire")

    return actions, log


DELIBERATE_COOK = json.dumps(
    {
        "options": [
            {"id": "cook", "description": "Cook rice for dinner", "priority": 0.9},
            {"id": "nap", "description": "Take a nap", "priority": 0.2},
        ],
        "chosen": "cook",
        "reason": "dinner time and rice is available",
    }
)

PLAN_COOK = json.dumps(
    {
        "plan": [
            {"action": "boil_water", "args": {}, "rationale": "need boiling water"},
            {"action": "add_rice", "args": {"cups": 2}, "rationale": "two people"},
        ],
        "reason": "standard rice procedure",
    }
)


class TestHappyPath:
    def test_full_intention_lifecycle(self):
        actions, log = make_kitchen()
        llm = ScriptedLLM(DELIBERATE_COOK, PLAN_COOK)
        agent = BDIAgent("Feed the household", llm, actions)
        agent.believe("rice_available", True)

        trace = agent.run(percepts={"time": "evening"})

        assert log == ["boil_water", "add_rice:2"]
        assert agent.intention is None  # resolved
        statuses = [r.intention_status for r in trace.records if r.intention_status]
        assert statuses == ["succeeded"]
        assert agent.beliefs.get("achieved.cook") is True
        # observations became beliefs
        assert agent.beliefs.get("last_result.add_rice") == "added 2 cups"

    def test_commitment_persists_without_redeliberation(self):
        actions, log = make_kitchen()
        llm = ScriptedLLM(DELIBERATE_COOK, PLAN_COOK)
        agent = BDIAgent("Feed the household", llm, actions)
        agent.step({"time": "evening"})  # deliberates + executes step 1
        agent.step()  # executes step 2 — must NOT call the LLM again
        assert len(llm.prompts) == 2  # one deliberate + one plan, no more

    def test_idle_when_nothing_to_pursue(self):
        actions, _ = make_kitchen()
        llm = ScriptedLLM(json.dumps({"options": [], "chosen": None, "reason": "all done"}))
        agent = BDIAgent("Feed the household", llm, actions)
        trace = agent.run()
        assert trace.last.note == "nothing to pursue; idle"
        assert agent.intention is None


class TestFailureHandling:
    def test_replan_after_failure(self):
        actions, log = make_kitchen()
        deliberate = json.dumps(
            {
                "options": [{"id": "t", "description": "Make toast", "priority": 0.8}],
                "chosen": "t",
                "reason": "breakfast",
            }
        )
        plan_toast = json.dumps(
            {"plan": [{"action": "burn_toast", "args": {}, "rationale": "try toast"}],
             "reason": "toast first"}
        )
        replan_rice = json.dumps(
            {"plan": [{"action": "boil_water", "args": {}, "rationale": "rice instead"},
                      {"action": "add_rice", "args": {}, "rationale": "fallback"}],
             "reason": "toast impossible, cook rice"}
        )
        llm = ScriptedLLM(deliberate, plan_toast, replan_rice)
        agent = BDIAgent("Feed the household", llm, actions)
        trace = agent.run()
        assert log == ["burn_toast", "boil_water", "add_rice:1"]
        statuses = [r.intention_status for r in trace.records if r.intention_status]
        assert statuses == ["succeeded"]

    def test_give_up_drops_intention(self):
        actions, _ = make_kitchen()
        deliberate = json.dumps(
            {"options": [{"id": "t", "description": "Make toast", "priority": 0.8}],
             "chosen": "t", "reason": "breakfast"}
        )
        plan_toast = json.dumps(
            {"plan": [{"action": "burn_toast", "args": {}, "rationale": "try"}],
             "reason": "attempt"}
        )
        give_up = json.dumps({"plan": None, "reason": "no working toaster"})
        idle = json.dumps({"options": [], "chosen": None, "reason": "nothing viable"})
        llm = ScriptedLLM(deliberate, plan_toast, give_up, idle)
        agent = BDIAgent("Feed the household", llm, actions)
        trace = agent.run()
        statuses = [r.intention_status for r in trace.records if r.intention_status]
        assert statuses == ["dropped"]

    def test_replan_budget_exhaustion_fails_intention(self):
        actions, log = make_kitchen()
        deliberate = json.dumps(
            {"options": [{"id": "t", "description": "Toast forever", "priority": 1.0}],
             "chosen": "t", "reason": "stubborn"}
        )
        plan = json.dumps(
            {"plan": [{"action": "burn_toast", "args": {}, "rationale": "try"}],
             "reason": "attempt"}
        )
        retry = json.dumps(
            {"plan": [{"action": "burn_toast", "args": {}, "rationale": "again"}],
             "reason": "retry"}
        )
        idle = json.dumps({"options": [], "chosen": None, "reason": "done"})
        llm = ScriptedLLM(deliberate, plan, retry, retry, idle)
        agent = BDIAgent("Feed the household", llm, actions, max_replans=2)
        trace = agent.run()
        statuses = [r.intention_status for r in trace.records if r.intention_status]
        assert statuses == ["failed"]
        assert log.count("burn_toast") == 3  # original + 2 replans


class TestGuardrails:
    def test_unknown_action_in_plan_rejected(self):
        actions, _ = make_kitchen()
        deliberate = DELIBERATE_COOK
        bad_plan = json.dumps(
            {"plan": [{"action": "order_pizza", "args": {}, "rationale": "easy"}],
             "reason": "shortcut"}
        )
        llm = ScriptedLLM(deliberate, bad_plan)
        agent = BDIAgent("Feed the household", llm, actions)
        from cetana import DeliberationError

        with pytest.raises(DeliberationError, match="unknown action"):
            agent.step()

    def test_json_in_code_fence_parsed(self):
        actions, log = make_kitchen()
        fenced = f"Here is my decision:\n```json\n{DELIBERATE_COOK}\n```"
        llm = ScriptedLLM(fenced, PLAN_COOK)
        agent = BDIAgent("Feed the household", llm, actions)
        agent.step()
        assert log == ["boil_water"]


class TestAuditability:
    def test_explain_answers_why(self):
        actions, _ = make_kitchen()
        llm = ScriptedLLM(DELIBERATE_COOK, PLAN_COOK)
        agent = BDIAgent("Feed the household", llm, actions)
        agent.run(percepts={"time": "evening"})
        explanation = agent.explain()
        assert "committed to: Cook rice for dinner" in explanation
        assert "dinner time and rice is available" in explanation
        assert "boil_water" in explanation

    def test_belief_revision_keeps_history(self):
        actions, _ = make_kitchen()
        llm = ScriptedLLM(DELIBERATE_COOK, PLAN_COOK)
        agent = BDIAgent("Feed the household", llm, actions)
        agent.believe("rice_available", True)
        agent.step({"rice_available": False})
        assert agent.beliefs.get("rice_available") is False
        assert any(
            b.key == "rice_available" and b.value is True for b in agent.beliefs.history
        )
