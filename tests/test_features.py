"""Tests for safety checks, scheduling, belief confidence, repair, replay,
persistence, async, and the Anthropic adapter. All run on a scripted LLM."""

import asyncio
import json
from types import SimpleNamespace
from typing import Optional

import pytest

from cetana import (
    ActionRegistry,
    BDIAgent,
    BeliefStore,
    DeliberationError,
    IntentionStatus,
    Percept,
    ReplayError,
    Source,
    Trace,
    fail,
    ok,
)
from cetana.llms import anthropic_llm, async_anthropic_llm


class ScriptedLLM:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("LLM called more times than scripted")
        return self.responses.pop(0)


def options(chosen="a", **descriptions):
    descriptions = descriptions or {"a": "Do the thing", "b": "Do nothing useful"}
    return json.dumps(
        {
            "options": [
                {"id": k, "description": v, "priority": 0.5}
                for k, v in descriptions.items()
            ],
            "chosen": chosen,
            "reason": "it is the most useful",
        }
    )


def plan(*steps, reason="straightforward"):
    return json.dumps(
        {
            "plan": [
                (
                    {"action": s, "args": {}, "rationale": f"need to {s}"}
                    if isinstance(s, str)
                    else s
                )
                for s in steps
            ],
            "reason": reason,
        }
    )


GIVE_UP = json.dumps({"plan": None, "reason": "nothing else to try"})
NOTHING = json.dumps({"options": [], "chosen": None, "reason": "all done"})


def make_office():
    actions = ActionRegistry()
    log = []

    @actions.register("draft", "Draft the email")
    def draft():
        log.append("draft")
        return ok("drafted")

    @actions.register("send", "Send the email", requires_approval=True)
    def send():
        log.append("send")
        return ok("sent")

    @actions.register(
        "archive",
        "Archive the thread",
        precondition=lambda b: None if b.get("replied") else "not replied yet",
    )
    def archive():
        log.append("archive")
        return ok("archived")

    @actions.register("alarm", "Handle the fire alarm")
    def alarm():
        log.append("alarm")
        return ok("handled")

    return actions, log


# -- safety -------------------------------------------------------------------


class TestApproval:
    def test_approved_action_runs(self):
        actions, log = make_office()
        asked = []

        def approver(step, intention):
            asked.append((step.action, intention.desire.description))
            return True

        agent = BDIAgent(
            "Reply", ScriptedLLM(options(), plan("send")), actions, approver=approver
        )
        agent.run()

        assert log == ["send"]
        assert asked == [("send", "Do the thing")]

    def test_denied_action_never_runs_and_triggers_replan(self):
        actions, log = make_office()
        llm = ScriptedLLM(options(), plan("send"), GIVE_UP)
        agent = BDIAgent("Reply", llm, actions, approver=lambda s, i: False)
        agent.run()

        assert log == []
        record = agent.trace.records[0]
        assert record.blocked == "approval denied"
        assert record.result_ok is False
        assert "blocked: approval denied" in llm.prompts[-1]
        assert record.intention_status == "dropped"

    def test_without_an_approver_the_action_is_refused(self):
        actions, log = make_office()
        agent = BDIAgent(
            "Reply", ScriptedLLM(options(), plan("send"), GIVE_UP), actions
        )
        agent.run()

        assert log == []
        assert "no approver" in agent.trace.records[0].blocked

    def test_actions_that_need_no_approval_do_not_ask(self):
        actions, log = make_office()
        agent = BDIAgent(
            "Reply",
            ScriptedLLM(options(), plan("draft")),
            actions,
            approver=lambda s, i: pytest.fail("should not be asked"),
        )
        agent.run()

        assert log == ["draft"]

    def test_planner_is_told_which_actions_need_approval(self):
        actions, _ = make_office()
        assert "send(): Send the email [needs human approval]" in actions.render()


class TestPreconditionsAndGuards:
    def test_precondition_blocks_until_beliefs_allow_it(self):
        actions, log = make_office()
        agent = BDIAgent(
            "Tidy", ScriptedLLM(options(), plan("archive"), GIVE_UP), actions
        )
        agent.run()
        assert log == []
        assert agent.trace.records[0].blocked == "not replied yet"

        agent = BDIAgent("Tidy", ScriptedLLM(options(), plan("archive")), actions)
        agent.believe("replied", True)
        agent.run()
        assert log == ["archive"]

    def test_guard_blocks_a_step_and_is_recorded(self):
        actions, log = make_office()

        def office_hours(step, beliefs):
            if step.action == "draft" and beliefs.get("hour", 12) >= 22:
                return "no emails after 10pm"
            return None

        llm = ScriptedLLM(options(), plan("draft"), GIVE_UP)
        agent = BDIAgent("Reply", llm, actions, guards=[office_hours])
        agent.believe("hour", 23)
        agent.run()

        assert log == []
        why = agent.why("draft")
        assert why.blocked == "no emails after 10pm"
        assert "[BLOCKED]" in str(why)
        assert "BLOCKED" in agent.explain()

    def test_blocked_step_can_be_replanned_around(self):
        actions, log = make_office()
        llm = ScriptedLLM(options(), plan("send"), plan("draft"))
        agent = BDIAgent("Reply", llm, actions, approver=lambda s, i: False)
        agent.run()

        assert log == ["draft"]
        assert agent.trace.last.intention_status == "succeeded"


class TestTypedArguments:
    def make(self):
        actions = ActionRegistry()

        @actions.register("cook", "Cook rice")
        def cook(cups: int, dish: str = "rice", note: Optional[str] = None):
            return ok(f"{cups} cups of {dish}")

        return actions

    def test_wrong_type_is_rejected_at_planning(self):
        bad = plan({"action": "cook", "args": {"cups": "two"}})
        agent = BDIAgent("Eat", ScriptedLLM(options(), bad), self.make())

        with pytest.raises(DeliberationError, match="'cups' should be int"):
            agent.step()

    def test_bool_is_not_an_int_and_none_fits_optional(self):
        cook = self.make()["cook"]

        assert cook.check_args({"cups": True}) is not None
        assert cook.check_args({"cups": 2, "note": None}) is None
        assert cook.check_args({"cups": 2, "note": 5}) is not None

    def test_type_hints_are_shown_to_the_planner(self):
        assert "cook(cups: int, dish: str='rice'" in self.make().render()


# -- scheduling ---------------------------------------------------------------


class TestGoalsAndScheduling:
    def test_pursued_goal_is_planned_without_option_generation(self):
        actions, log = make_office()
        llm = ScriptedLLM(plan("draft"))
        agent = BDIAgent("Office", llm, actions)
        agent.pursue("Write the reply")
        agent.run()

        assert log == ["draft"]
        assert len(llm.prompts) == 1 and "Write the reply" in llm.prompts[0]
        assert agent.trace.records[0].chosen == "Write the reply"

    def test_goals_run_in_priority_order(self):
        actions, log = make_office()
        agent = BDIAgent("Office", ScriptedLLM(plan("alarm"), plan("draft")), actions)
        agent.pursue("Write the reply", priority=0.3)
        agent.pursue("Deal with the alarm", priority=0.9)
        agent.run()

        assert log == ["alarm", "draft"]
        assert not agent.intentions and not agent.desires

    def test_urgent_goal_preempts_and_the_first_resumes(self):
        actions, log = make_office()
        llm = ScriptedLLM(plan("draft", "draft"), plan("alarm"))
        agent = BDIAgent("Office", llm, actions)
        agent.pursue("Write the reply", priority=0.4)
        agent.step()
        assert log == ["draft"]

        agent.pursue("Deal with the alarm", priority=0.9)
        agent.step()
        assert log == ["draft", "alarm"]
        assert "preempted: Write the reply" in agent.trace.last.note
        suspended = [i for i in agent.intentions if i.desire.priority == 0.4]
        assert suspended[0].status is IntentionStatus.SUSPENDED

        agent.run()
        assert log == ["draft", "alarm", "draft"]
        assert any("resumed: Write the reply" in r.note for r in agent.trace.records)
        assert agent.beliefs.get("achieved.goal1") is True

    def test_resuming_an_outranking_intention_suspends_the_active_one(self):
        # A hand-edited or older snapshot can hold an active intention that
        # a suspended one outranks. Resuming must not leave both active.
        actions, log = make_office()
        agent = BDIAgent("Office", ScriptedLLM(plan("draft", "draft")), actions)
        agent.pursue("Write the reply", priority=0.4)
        agent.step()
        saved = agent.snapshot()
        saved["intentions"].append(
            {
                "desire": {
                    "id": "goal2",
                    "description": "Deal with the alarm",
                    "priority": 0.9,
                },
                "plan": [{"action": "alarm"}, {"action": "alarm"}],
                "committed_cycle": 1,
                "status": "suspended",
            }
        )

        restored = BDIAgent.restore(saved, ScriptedLLM(), actions)
        restored.step()

        assert log == ["draft", "alarm"]
        assert "preempted: Write the reply" in restored.trace.last.note
        status = {i.desire.description: i.status for i in restored.intentions}
        assert status == {
            "Write the reply": IntentionStatus.SUSPENDED,
            "Deal with the alarm": IntentionStatus.ACTIVE,
        }

    def test_equal_priority_does_not_preempt(self):
        actions, log = make_office()
        llm = ScriptedLLM(plan("draft", "draft"), plan("alarm"))
        agent = BDIAgent("Office", llm, actions)
        agent.pursue("Write the reply")
        agent.step()
        agent.pursue("Deal with the alarm")
        agent.run()

        assert log == ["draft", "draft", "alarm"]

    def test_a_goal_whose_planning_fails_is_not_lost(self):
        actions, _ = make_office()
        agent = BDIAgent("Office", ScriptedLLM("not json"), actions)
        agent.pursue("Write the reply")

        with pytest.raises(DeliberationError):
            agent.step()
        assert [d.description for d in agent.desires] == ["Write the reply"]

    def test_duplicate_goal_id_and_bad_priority_are_rejected(self):
        agent = BDIAgent("Office", ScriptedLLM(), ActionRegistry())
        agent.pursue("One", id="x")

        with pytest.raises(ValueError):
            agent.pursue("Two", id="x")
        with pytest.raises(ValueError):
            agent.pursue("Three", priority=2)


# -- beliefs ------------------------------------------------------------------


class TestBeliefConfidence:
    def test_weaker_report_does_not_overwrite_a_stronger_belief(self):
        store = BeliefStore()
        store.adopt("door", "closed", Source.PERCEPT, cycle=1, confidence=0.9)
        held = store.adopt("door", "open", Source.PERCEPT, cycle=1, confidence=0.4)

        assert held.value == "closed" and store.get("door") == "closed"
        assert [b.value for b in store.rejected] == ["open"]

    def test_decay_lets_a_fresh_report_win_later(self):
        store = BeliefStore(decay=0.5)
        store.adopt("door", "closed", Source.PERCEPT, cycle=1, confidence=0.9)

        assert store.strength("door", cycle=3) == pytest.approx(0.225)
        store.adopt("door", "open", Source.PERCEPT, cycle=3, confidence=0.4)
        assert store.get("door") == "open"
        assert [b.value for b in store.history] == ["closed"]

    def test_ttl_and_forget_below_expire_beliefs(self):
        store = BeliefStore(decay=0.5, forget_below=0.2)
        store.adopt("smell", "smoke", Source.PERCEPT, cycle=1, ttl=2)
        store.adopt("mood", "calm", Source.PERCEPT, cycle=1, confidence=0.5)
        store.adopt("name", "Ada", Source.GIVEN, cycle=1)

        assert store.expire(cycle=2) == []
        gone = {b.key for b in store.expire(cycle=3)}
        assert gone == {"smell", "mood"}
        assert "name" in store

    def test_agent_takes_uncertain_percepts_and_forgets_them(self):
        actions, _ = make_office()
        agent = BDIAgent("Office", ScriptedLLM(NOTHING, NOTHING, NOTHING), actions)
        agent.believe("door", "closed")

        agent.step(
            {"door": Percept("open", confidence=0.3), "smell": Percept("smoke", ttl=1)}
        )
        assert agent.beliefs.get("door") == "closed"
        assert "kept belief door='closed'" in agent.trace.last.note
        assert agent.trace.last.percepts == {"door": "open", "smell": "smoke"}
        assert agent.trace.last.beliefs_changed == ["smell"]

        agent.step()
        assert "smell" not in agent.beliefs
        assert agent.trace.last.beliefs_expired == ["smell"]
        assert "beliefs forgotten: smell" in agent.explain()

    def test_confidence_is_shown_to_the_llm(self):
        store = BeliefStore()
        store.adopt("door", "open", Source.PERCEPT, cycle=1, confidence=0.6)

        assert "confidence 0.60" in store.render(cycle=1)

    @pytest.mark.parametrize(
        "kwargs", [{"confidence": 1.5}, {"confidence": -0.1}, {"ttl": 0}]
    )
    def test_invalid_confidence_or_ttl_is_rejected(self, kwargs):
        with pytest.raises(ValueError):
            BeliefStore().adopt("k", 1, Source.GIVEN, cycle=0, **kwargs)


# -- reliability --------------------------------------------------------------


class TestRepair:
    def test_invalid_reply_is_sent_back_with_the_reason(self):
        actions, log = make_office()
        llm = ScriptedLLM(options(), plan("teleport"), plan("draft"))
        agent = BDIAgent("Reply", llm, actions, repair_attempts=1)
        agent.run()

        assert log == ["draft"]
        assert "unknown action 'teleport'" in llm.prompts[2]
        assert "Previous reply" in llm.prompts[2]
        assert "asked the LLM to repair its plan reply" in agent.trace.records[0].note

    def test_repair_attempts_are_bounded(self):
        actions, _ = make_office()
        llm = ScriptedLLM("nope", "still nope", "never json")
        agent = BDIAgent("Reply", llm, actions, repair_attempts=2)

        with pytest.raises(DeliberationError):
            agent.step()
        assert len(llm.prompts) == 3

    def test_no_repair_by_default(self):
        actions, _ = make_office()
        llm = ScriptedLLM("nope")

        with pytest.raises(DeliberationError):
            BDIAgent("Reply", llm, actions).step()
        assert len(llm.prompts) == 1


class TestStructuredReplies:
    def test_llm_may_return_parsed_dicts(self):
        actions, log = make_office()
        llm = ScriptedLLM(json.loads(options()), json.loads(plan("draft")))
        BDIAgent("Reply", llm, actions).run()

        assert log == ["draft"]

    def test_json_surrounded_by_prose_with_stray_braces(self):
        actions, log = make_office()
        chatty = (
            "Sure {thinking}! Here is the plan: " + plan("draft") + " Hope it helps."
        )
        BDIAgent("Reply", ScriptedLLM(options(), chatty), actions).run()

        assert log == ["draft"]


# -- audit --------------------------------------------------------------------


class TestWhyNot:
    def run(self):
        actions, _ = make_office()
        llm = ScriptedLLM(options(a="Write the reply", b="Take a nap"), plan("draft"))
        agent = BDIAgent("Office", llm, actions)
        agent.run()
        return agent

    def test_why_not_names_what_was_chosen_instead(self):
        rejection = self.run().why_not("b")

        assert rejection.description == "Take a nap"
        assert rejection.chosen_instead == "Write the reply"
        assert rejection.reason == "it is the most useful"
        assert "committed instead to: Write the reply" in str(rejection)

    def test_why_not_matches_description_text(self):
        assert self.run().why_not("nap").option == "b"

    def test_why_not_for_the_chosen_or_an_unknown_option(self):
        agent = self.run()

        with pytest.raises(LookupError, match="was chosen"):
            agent.why_not("a")
        with pytest.raises(LookupError, match="never considered"):
            agent.why_not("pizza")


class TestReplay:
    def record(self):
        actions, log = make_office()
        llm = ScriptedLLM(options(), plan("send"), plan("draft"))
        agent = BDIAgent("Reply", llm, actions, approver=lambda s, i: False)
        agent.run()
        return agent, actions, log

    def test_trace_records_every_llm_exchange(self):
        agent, _, _ = self.record()

        assert [c["purpose"] for c in agent.trace.llm_calls] == [
            "deliberate",
            "plan",
            "replan",
        ]

    def test_replay_reproduces_the_run_from_a_stored_trace(self):
        agent, actions, log = self.record()
        stored = agent.trace.to_json()
        log.clear()

        replayed = BDIAgent(
            "Reply",
            Trace.from_json(stored).replay_llm(),
            actions,
            approver=lambda s, i: False,
        )
        replayed.run()

        assert log == ["draft"]
        assert replayed.explain() == agent.explain()

    def test_replay_detects_that_behaviour_changed(self):
        agent, actions, _ = self.record()
        changed = BDIAgent("A different goal", agent.trace.replay_llm(), actions)

        with pytest.raises(ReplayError, match="diverged"):
            changed.run()

    def test_replay_runs_out(self):
        agent, _, _ = self.record()
        llm = agent.trace.replay_llm(strict=False)
        for _ in range(3):
            llm("anything")

        with pytest.raises(ReplayError):
            llm("one more")

    def test_recording_can_be_turned_off(self):
        actions, _ = make_office()
        agent = BDIAgent(
            "Reply", ScriptedLLM(options(), plan("draft")), actions, record_llm=False
        )
        agent.run()

        assert agent.trace.llm_calls == []


class TestPersistence:
    def test_snapshot_survives_json_and_resumes_mid_plan(self):
        actions, log = make_office()
        agent = BDIAgent("Office", ScriptedLLM(plan("draft", "alarm")), actions)
        agent.believe("replied", True, confidence=0.8)
        agent.pursue("Write the reply", priority=0.7)
        agent.pursue("Tidy up", priority=0.2)
        agent.step()
        saved = json.dumps(agent.snapshot())

        restored = BDIAgent.restore(
            json.loads(saved), ScriptedLLM(plan("archive")), actions
        )
        assert restored.cycle == 1
        assert restored.beliefs.belief("replied").confidence == 0.8
        assert restored.intention.cursor == 1
        restored.run()

        assert log == ["draft", "alarm", "archive"]
        assert [r.cycle for r in restored.trace.records] == [1, 2, 3]

    def test_restore_refuses_plans_whose_actions_are_gone(self):
        actions, _ = make_office()
        agent = BDIAgent("Office", ScriptedLLM(plan("draft", "alarm")), actions)
        agent.pursue("Write the reply")
        agent.step()

        with pytest.raises(ValueError, match="alarm"):
            BDIAgent.restore(agent.snapshot(), ScriptedLLM(), ActionRegistry())


class TestOnCycle:
    def test_called_once_per_cycle_even_when_the_cycle_raises(self):
        actions, _ = make_office()
        seen = []
        agent = BDIAgent(
            "Reply",
            ScriptedLLM(options(), plan("draft"), "garbage"),
            actions,
            on_cycle=seen.append,
        )
        agent.run()
        with pytest.raises(DeliberationError):
            agent.step()

        assert [r.cycle for r in seen] == [1, 2]
        assert "deliberation error" in seen[-1].note


# -- async --------------------------------------------------------------------


class TestAsync:
    def test_async_llm_action_and_approver(self):
        actions = ActionRegistry()
        log = []

        @actions.register("fetch", "Fetch the page", requires_approval=True)
        async def fetch():
            await asyncio.sleep(0)
            log.append("fetch")
            return ok("page")

        @actions.register("parse", "Parse the page")
        def parse():
            log.append("parse")
            return ok("parsed")

        replies = [options(), plan("fetch", "parse")]

        async def llm(prompt):
            await asyncio.sleep(0)
            return replies.pop(0)

        async def approver(step, intention):
            return True

        agent = BDIAgent("Scrape", llm, actions, approver=approver)
        asyncio.run(agent.arun())

        assert log == ["fetch", "parse"]
        assert agent.trace.last.intention_status == "succeeded"

    def test_async_action_exception_is_a_failed_step(self):
        actions = ActionRegistry()

        @actions.register("fetch", "Fetch the page")
        async def fetch():
            raise ConnectionError("offline")

        agent = BDIAgent(
            "Scrape", ScriptedLLM(options(), plan("fetch"), GIVE_UP), actions
        )
        asyncio.run(agent.arun())

        assert agent.trace.records[0].observation == "ConnectionError: offline"

    def test_sync_step_with_async_llm_says_what_to_do(self):
        async def llm(prompt):
            return NOTHING

        with pytest.raises(TypeError, match="astep"):
            BDIAgent("Idle", llm, ActionRegistry()).step()

    def test_sync_step_with_async_action_fails_the_step_clearly(self):
        actions = ActionRegistry()

        @actions.register("fetch", "Fetch the page")
        async def fetch():
            return ok("page")

        agent = BDIAgent(
            "Scrape", ScriptedLLM(options(), plan("fetch"), GIVE_UP), actions
        )
        agent.run()

        assert "astep" in agent.trace.records[0].observation


# -- the Anthropic adapter (with a fake client: no network, no key) -----------


def message(text="{}", stop_reason="end_turn", category=None):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category=category),
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
    )


class FakeMessages:
    def __init__(self, reply):
        self.reply = reply
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        return self.reply


class FakeClient:
    def __init__(self, reply):
        self.messages = FakeMessages(reply)
        self.beta = SimpleNamespace(messages=FakeMessages(reply))


class TestAnthropicAdapter:
    def test_sends_the_prompt_and_returns_only_the_text(self):
        client = FakeClient(message('{"plan": []}'))
        llm = anthropic_llm(client=client, system="Be terse", refusal_fallback=False)

        assert llm("Plan it") == '{"plan": []}'
        assert client.messages.requests == [
            {
                "model": "claude-opus-5-5",
                "max_tokens": 16000,
                "messages": [{"role": "user", "content": "Plan it"}],
                "system": "Be terse",
            }
        ]

    def test_refusal_fallback_uses_the_beta_endpoint(self):
        client = FakeClient(message())
        anthropic_llm(client=client, output_config={"effort": "low"})("Plan it")

        (request,) = client.beta.messages.requests
        assert request["fallbacks"] == "default"
        assert request["betas"] == ["server-side-fallback-2026-07-01"]
        assert request["output_config"] == {"effort": "low"}
        assert client.messages.requests == []

    def test_refusal_fallback_keeps_the_callers_own_betas(self):
        client = FakeClient(message())
        anthropic_llm(client=client, betas=["other-beta-2026-01-01"])("Plan it")

        (request,) = client.beta.messages.requests
        assert request["betas"] == [
            "other-beta-2026-01-01",
            "server-side-fallback-2026-07-01",
        ]
        assert request["fallbacks"] == "default"

    def test_refusal_and_truncation_raise_deliberation_error(self):
        refused = FakeClient(message(stop_reason="refusal", category="cyber"))
        cut_off = FakeClient(message(stop_reason="max_tokens"))

        with pytest.raises(DeliberationError, match="declined.*cyber"):
            anthropic_llm(client=refused)("x")
        with pytest.raises(DeliberationError, match="max_tokens"):
            anthropic_llm(client=cut_off)("x")

    def test_drives_an_agent_end_to_end(self):
        actions, log = make_office()
        client = FakeClient(None)
        replies = [message(options()), message(plan("draft"))]
        client.beta.messages.create = lambda **request: replies.pop(0)

        BDIAgent("Reply", anthropic_llm(client=client), actions).run()

        assert log == ["draft"]

    def test_async_adapter(self):
        client = FakeClient(None)

        async def create(**request):
            return message(NOTHING)

        client.beta.messages.create = create
        agent = BDIAgent("Idle", async_anthropic_llm(client=client), ActionRegistry())
        asyncio.run(agent.arun())

        assert agent.trace.last.idle is True


def test_fail_is_importable_for_actions():
    assert fail("x").ok is False
