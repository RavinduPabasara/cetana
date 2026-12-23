"""End-to-end tests of the BDI loop with a scripted (deterministic) LLM."""

import json

import pytest

from cetana import ActionRegistry, BDIAgent, DeliberationError, fail, ok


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
        assert agent.beliefs.get("achieved.proposed.cook") is True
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
        llm = ScriptedLLM(
            json.dumps({"options": [], "chosen": None, "reason": "all done"})
        )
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
            {
                "plan": [
                    {"action": "burn_toast", "args": {}, "rationale": "try toast"}
                ],
                "reason": "toast first",
            }
        )
        replan_rice = json.dumps(
            {
                "plan": [
                    {"action": "boil_water", "args": {}, "rationale": "rice instead"},
                    {"action": "add_rice", "args": {}, "rationale": "fallback"},
                ],
                "reason": "toast impossible, cook rice",
            }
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
            {
                "options": [{"id": "t", "description": "Make toast", "priority": 0.8}],
                "chosen": "t",
                "reason": "breakfast",
            }
        )
        plan_toast = json.dumps(
            {
                "plan": [{"action": "burn_toast", "args": {}, "rationale": "try"}],
                "reason": "attempt",
            }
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
            {
                "options": [
                    {"id": "t", "description": "Toast forever", "priority": 1.0}
                ],
                "chosen": "t",
                "reason": "stubborn",
            }
        )
        plan = json.dumps(
            {
                "plan": [{"action": "burn_toast", "args": {}, "rationale": "try"}],
                "reason": "attempt",
            }
        )
        retry = json.dumps(
            {
                "plan": [{"action": "burn_toast", "args": {}, "rationale": "again"}],
                "reason": "retry",
            }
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
            {
                "plan": [{"action": "order_pizza", "args": {}, "rationale": "easy"}],
                "reason": "shortcut",
            }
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


def plan_json(*steps, reason="r"):
    return json.dumps(
        {
            "plan": [{"action": a, "args": args, "rationale": ""} for a, args in steps],
            "reason": reason,
        }
    )


DELIBERATE_TOAST = json.dumps(
    {
        "options": [{"id": "t", "description": "Make toast", "priority": 0.8}],
        "chosen": "t",
        "reason": "breakfast",
    }
)
IDLE = json.dumps({"options": [], "chosen": None, "reason": "nothing viable"})


class TestRobustness:
    def test_empty_replan_gives_up_instead_of_succeeding(self):
        actions, _ = make_kitchen()
        llm = ScriptedLLM(
            DELIBERATE_TOAST,
            plan_json(("burn_toast", {})),
            json.dumps({"plan": [], "reason": ""}),
            IDLE,
        )
        agent = BDIAgent("Feed the household", llm, actions)
        trace = agent.run()
        statuses = [r.intention_status for r in trace.records if r.intention_status]
        assert statuses == ["dropped"]
        assert agent.beliefs.get("achieved.t") is None

    def test_action_exception_is_a_failed_step(self):
        actions, log = make_kitchen()

        @actions.register("explode", "Raises an error")
        def explode():
            raise RuntimeError("kaboom")

        llm = ScriptedLLM(
            DELIBERATE_COOK,
            plan_json(("explode", {})),
            plan_json(("boil_water", {})),
        )
        agent = BDIAgent("Feed the household", llm, actions)
        trace = agent.run()
        assert trace.records[0].result_ok is False
        assert trace.records[0].observation == "RuntimeError: kaboom"
        assert "RuntimeError: kaboom" in llm.prompts[2]  # the replan prompt
        assert log == ["boil_water"]

    def test_action_returning_plain_value_is_a_failed_step(self):
        actions, _ = make_kitchen()
        actions.add("sloppy", "Forgets to return ok()", lambda: "done")
        llm = ScriptedLLM(DELIBERATE_COOK, plan_json(("sloppy", {})))
        agent = BDIAgent("Feed the household", llm, actions, max_replans=0)
        trace = agent.run()
        assert "not an ActionResult" in trace.records[0].observation
        assert trace.records[0].intention_status == "failed"

    def test_bad_arguments_rejected_at_planning(self):
        actions, _ = make_kitchen()
        llm = ScriptedLLM(DELIBERATE_COOK, plan_json(("add_rice", {"kilos": 2})))
        agent = BDIAgent("Feed the household", llm, actions)
        from cetana import DeliberationError

        with pytest.raises(DeliberationError, match="bad arguments"):
            agent.step()
        assert "planning error" in agent.trace.last.note

    def test_bad_arguments_in_replan_fail_the_intention(self):
        actions, _ = make_kitchen()
        llm = ScriptedLLM(
            DELIBERATE_TOAST,
            plan_json(("burn_toast", {})),
            plan_json(("boil_water", {"litres": 1})),
        )
        agent = BDIAgent("Feed the household", llm, actions)
        trace = agent.run()
        assert trace.records[0].intention_status == "failed"
        assert "bad arguments" in trace.records[0].note

    def test_actions_rendered_with_parameters(self):
        actions, _ = make_kitchen()
        assert "- add_rice(cups=1): Add rice to the pot" in actions.render()
        assert "- boil_water(): Boil a pot of water" in actions.render()

    @pytest.mark.parametrize(
        "response",
        [
            "[1, 2]",
            "I would rather not decide.",
            json.dumps({"options": "cook", "chosen": "cook"}),
            json.dumps({"options": ["cook"], "chosen": "cook"}),
            json.dumps({"options": [{"id": "c", "priority": "high"}], "chosen": "c"}),
        ],
    )
    def test_malformed_deliberation_raises_deliberation_error(self, response):
        actions, _ = make_kitchen()
        agent = BDIAgent("Feed the household", ScriptedLLM(response), actions)
        from cetana import DeliberationError

        with pytest.raises(DeliberationError):
            agent.step()
        assert agent.trace.last.note.startswith("deliberation error")

    def test_malformed_plan_steps_raise_deliberation_error(self):
        actions, _ = make_kitchen()
        bad = json.dumps({"plan": ["boil_water"], "reason": ""})
        agent = BDIAgent("Feed", ScriptedLLM(DELIBERATE_COOK, bad), actions)
        from cetana import DeliberationError

        with pytest.raises(DeliberationError, match="must be an object"):
            agent.step()


class TestReconsideration:
    def test_bold_agent_ignores_percepts(self):
        actions, log = make_kitchen()
        llm = ScriptedLLM(DELIBERATE_COOK, PLAN_COOK)
        agent = BDIAgent("Feed the household", llm, actions)
        agent.step()
        agent.step({"guests_cancelled": True})
        assert log == ["boil_water", "add_rice:2"]

    def test_reconsider_drops_and_redeliberates(self):
        actions, log = make_kitchen()
        llm = ScriptedLLM(DELIBERATE_COOK, PLAN_COOK, IDLE)
        seen = []

        def reconsider(intention, percepts):
            seen.append((intention.desire.id, percepts))
            return percepts.get("guests_cancelled", False)

        agent = BDIAgent("Feed the household", llm, actions, reconsider=reconsider)
        agent.step()
        agent.step({"guests_cancelled": True})
        assert seen == [("cook", {"guests_cancelled": True})]
        assert log == ["boil_water"]  # add_rice never ran
        record = agent.trace.last
        assert record.intention_status == "dropped"
        assert record.note == (
            "reconsidered after new percepts; dropped: Cook rice for dinner; "
            "nothing to pursue; idle"
        )
        assert agent.intention is None

    def test_reconsider_not_called_without_percepts(self):
        actions, _ = make_kitchen()
        calls = []
        agent = BDIAgent(
            "Feed the household",
            ScriptedLLM(DELIBERATE_COOK, PLAN_COOK),
            actions,
            reconsider=lambda i, p: calls.append(p) or False,
        )
        agent.run()
        assert calls == []


class TestWhy:
    def run_kitchen(self):
        actions, _ = make_kitchen()
        agent = BDIAgent(
            "Feed the household", ScriptedLLM(DELIBERATE_COOK, PLAN_COOK), actions
        )
        agent.believe("rice_available", True)
        agent.run(percepts={"time": "evening"})
        return agent

    def test_why_defaults_to_the_most_recent_action(self):
        why = self.run_kitchen().why()

        assert why.action == "add_rice"
        assert why.args == {"cups": 2}
        assert why.rationale == "two people"
        assert why.intention == "Cook rice for dinner"
        assert why.committed_cycle == 1
        assert why.commitment_reason == "dinner time and rice is available"
        assert why.ok is True
        assert why.observation == "added 2 cups"

    def test_why_by_action_name_and_by_cycle(self):
        agent = self.run_kitchen()

        assert agent.why("boil_water").cycle == 1
        assert agent.why(cycle=2).action == "add_rice"

    def test_why_reports_beliefs_held_when_the_action_ran(self):
        agent = self.run_kitchen()

        first, second = agent.why(cycle=1), agent.why(cycle=2)
        assert first.beliefs == {"rice_available": True, "time": "evening"}
        # the first step's observation is a belief by the time the second runs
        assert second.beliefs["last_result.boil_water"] == "water boiling"
        assert "last_result.boil_water" not in first.beliefs

    def test_why_explains_a_failed_action(self):
        actions, _ = make_kitchen()
        plan = json.dumps({"plan": [{"action": "burn_toast", "rationale": "hungry"}]})
        give_up = json.dumps({"plan": None, "reason": "no toaster"})
        agent = BDIAgent("Eat", ScriptedLLM(DELIBERATE_COOK, plan, give_up), actions)
        agent.run()

        why = agent.why("burn_toast")
        assert why.ok is False
        assert why.observation == "the toast is on fire"
        assert "[FAILED]" in str(why)

    def test_why_renders_as_readable_text(self):
        text = str(self.run_kitchen().why("add_rice"))

        assert text.splitlines()[0] == "cycle 2: add_rice(cups=2) [ok]"
        assert "because: two people" in text
        assert "serving: Cook rice for dinner (committed in cycle 1" in text
        assert "believing: " in text and "rice_available=True" in text

    @pytest.mark.parametrize("query", [{"action": "nap"}, {"cycle": 99}, {}])
    def test_why_raises_lookup_error_when_nothing_matches(self, query):
        agent = BDIAgent("Idle", ScriptedLLM(), ActionRegistry())
        if query:
            agent = self.run_kitchen()

        with pytest.raises(LookupError):
            agent.why(**query)

    def test_explain_includes_step_rationale(self):
        assert "because: need boiling water" in self.run_kitchen().explain()


class TestTraceExport:
    def test_to_dict_has_one_entry_per_cycle(self):
        actions, _ = make_kitchen()
        agent = BDIAgent(
            "Feed the household", ScriptedLLM(DELIBERATE_COOK, PLAN_COOK), actions
        )
        data = agent.run().to_dict()

        assert [d["cycle"] for d in data] == [1, 2]
        assert data[0]["action"] == "boil_water"
        assert data[0]["plan"] == ["boil_water", "add_rice"]
        assert data[1]["intention_status"] == "succeeded"

    def test_to_json_round_trips(self):
        actions, _ = make_kitchen()
        agent = BDIAgent(
            "Feed the household", ScriptedLLM(DELIBERATE_COOK, PLAN_COOK), actions
        )
        trace = agent.run()

        assert json.loads(trace.to_json()) == trace.to_dict()

    def test_to_json_survives_unserialisable_observations(self):
        import threading

        actions = ActionRegistry()
        marker = threading.Lock()  # neither JSON-serialisable nor copyable
        actions.add("probe", "Return something JSON cannot hold", lambda: ok(marker))
        plan = json.dumps({"plan": [{"action": "probe"}]})
        agent = BDIAgent("Probe", ScriptedLLM(DELIBERATE_COOK, plan), actions)

        data = json.loads(agent.run().to_json())

        assert data[0]["observation"] == repr(marker)


class TestChosenOption:
    def test_choosing_an_unproposed_option_is_an_error_not_idleness(self):
        response = json.dumps(
            {
                "options": [{"id": "cook", "description": "Cook rice"}],
                "chosen": "order_pizza",
                "reason": "hungry",
            }
        )
        agent = BDIAgent("Eat", ScriptedLLM(response), ActionRegistry())

        with pytest.raises(DeliberationError, match="order_pizza"):
            agent.step()

    def test_idle_cycle_is_flagged_on_the_record(self):
        nothing = json.dumps({"options": [], "chosen": None, "reason": "all done"})
        agent = BDIAgent("Rest", ScriptedLLM(nothing), ActionRegistry())

        trace = agent.run()

        assert len(trace.records) == 1
        assert trace.last.idle is True
