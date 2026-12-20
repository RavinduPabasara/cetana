"""Regression tests for bugs found by reviewing 0.3.0."""

import asyncio
import json
import threading

import pytest

from cetana import ActionRegistry, BDIAgent, DeliberationError, Trace, ok


class ScriptedLLM:
    """Returns each scripted reply in turn; raises the ones that are errors."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def options(priority=0.5, description="Do the thing"):
    return json.dumps(
        {
            "options": [{"id": "a", "description": description, "priority": priority}],
            "chosen": "a",
            "reason": "useful",
        }
    )


def plan(*steps):
    return json.dumps(
        {
            "plan": [{"action": s} if isinstance(s, str) else s for s in steps],
            "reason": "straightforward",
        }
    )


def registry(**fns):
    actions = ActionRegistry()
    for name, fn in fns.items():
        actions.add(name, name, fn)
    return actions


class TestGoalSurvivesLLMErrors:
    def test_network_error_while_planning_keeps_the_goal(self):
        llm = ScriptedLLM(TimeoutError("network"), plan("work"))
        agent = BDIAgent("g", llm, registry(work=lambda: ok("done")))
        goal = agent.pursue("Important")
        with pytest.raises(TimeoutError):
            agent.step()
        assert agent.desires == [goal]
        agent.run()
        assert agent.beliefs.get(f"achieved.{goal.id}") is True
        assert agent.desires == []

    def test_active_intention_is_untouched_when_preemption_fails(self):
        llm = ScriptedLLM(options(), plan("work", "work"), TimeoutError("network"))
        agent = BDIAgent("g", llm, registry(work=lambda: ok()))
        agent.step()
        current = agent.intention
        urgent = agent.pursue("Urgent", priority=0.9)
        with pytest.raises(TimeoutError):
            agent.step()
        assert agent.intention is current
        assert agent.desires == [urgent]

    def test_async_cancellation_keeps_the_goal(self):
        async def slow_llm(prompt):
            await asyncio.sleep(60)

        agent = BDIAgent("g", slow_llm, registry(work=lambda: ok()))
        goal = agent.pursue("Important")

        async def main():
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(agent.astep(), timeout=0.01)

        asyncio.run(main())
        assert agent.desires == [goal]


CODE = "```python\nd = {}\n```"


class TestCodeInsideReplies:
    @pytest.mark.parametrize(
        "wrap",
        [
            "{}",
            "```json\n{}\n```",
            "```\n{}\n```",
            "Here you go:\n```json\n{}\n```\nDone.",
            "Here is the plan: {} Hope that helps.",
        ],
    )
    def test_code_fence_inside_a_json_string(self, wrap):
        written = []
        actions = registry(write=lambda text: ok(written.append(text)))
        reply = plan({"action": "write", "args": {"text": CODE}})
        llm = ScriptedLLM(options(), wrap.replace("{}", reply))
        BDIAgent("g", llm, actions).run()
        assert written == [CODE]

    def test_code_in_an_option_does_not_make_the_agent_idle(self):
        llm = ScriptedLLM(options(description="Fix ```d = {}``` now"), plan("work"))
        agent = BDIAgent("g", llm, registry(work=lambda: ok()))
        agent.run()
        assert agent.trace.records[0].chosen == "Fix ```d = {}``` now"

    def test_unrelated_json_before_the_answer_is_skipped(self):
        llm = ScriptedLLM('Beliefs are {} and {"x": 1}. ' + options(), plan("work"))
        agent = BDIAgent("g", llm, registry(work=lambda: ok()))
        agent.run()
        assert agent.trace.records[0].chosen == "Do the thing"

    @pytest.mark.parametrize("fence", ["", "```json\n"])
    def test_truncated_reply_is_an_error_not_idleness(self, fence):
        agent = BDIAgent("g", ScriptedLLM(fence + options()[:-30]), registry())
        with pytest.raises(DeliberationError):
            agent.step()
        assert not agent.trace.last.idle


class TestLLMPriorities:
    @pytest.mark.parametrize("priority", [50, 1.01, -0.1, float("nan"), float("inf")])
    def test_out_of_range_priority_is_rejected(self, priority):
        agent = BDIAgent("g", ScriptedLLM(options(priority)), registry())
        with pytest.raises(DeliberationError, match="between 0 and 1"):
            agent.step()

    @pytest.mark.parametrize("priority", [0, 1])
    def test_bounds_are_allowed(self, priority):
        llm = ScriptedLLM(options(priority), plan("work"))
        agent = BDIAgent("g", llm, registry(work=lambda: ok()))
        agent.run()
        assert agent.beliefs.get("achieved.a") is True

    def test_the_llm_is_told_the_range_and_can_repair(self):
        llm = ScriptedLLM(options(50), options(0.5), plan("work", "work"), plan("fire"))
        actions = registry(work=lambda: ok(), fire=lambda: ok())
        agent = BDIAgent("g", llm, actions, repair_attempts=1)
        agent.step()
        assert "from 0 to 1" in llm.prompts[0]
        agent.pursue("Fire!", priority=1.0)
        agent.step()
        assert agent.trace.last.action == "fire"


class TestTraceIsAFrozenRecord:
    def test_later_changes_to_an_observation_do_not_rewrite_history(self):
        log = []

        def work():
            log.append(len(log))
            return ok(log)

        llm = ScriptedLLM(options(), plan("work", "work", "work"))
        agent = BDIAgent("g", llm, registry(work=work))
        agent.run()
        assert [r.observation for r in agent.trace.records] == [[0], [0, 1], [0, 1, 2]]
        assert agent.why(cycle=2).beliefs["last_result.work"] == [0]

    def test_percepts_and_beliefs_are_copied(self):
        inbox, notes = ["a"], {"n": [1]}
        llm = ScriptedLLM(options(), plan("work"))
        agent = BDIAgent("g", llm, registry(work=lambda: ok()))
        agent.believe("notes", notes)
        agent.step({"inbox": inbox})
        inbox.append("b")
        notes["n"].append(2)
        record = agent.trace.last
        assert record.percepts == {"inbox": ["a"]}
        assert record.beliefs == {"inbox": ["a"], "notes": {"n": [1]}}

    @pytest.mark.parametrize("structured", [False, True])
    def test_an_action_changing_its_arguments_does_not_break_replay(self, structured):
        def work(items):
            items.append("extra")
            return ok(len(items))

        reply = plan({"action": "work", "args": {"items": ["x"]}})
        llm = ScriptedLLM(options(), json.loads(reply) if structured else reply)
        agent = BDIAgent("g", llm, registry(work=work))
        agent.run()
        assert agent.why().args == {"items": ["x"]}
        replayed = BDIAgent("g", agent.trace.replay_llm(), registry(work=work))
        replayed.run()
        assert replayed.trace.to_dict() == agent.trace.to_dict()
        # Replaying must not change the recording either.
        again = BDIAgent("g", agent.trace.replay_llm(), registry(work=work))
        again.run()
        assert again.trace.to_dict() == agent.trace.to_dict()

    def test_values_that_cannot_be_copied_are_kept_as_they_are(self):
        lock = threading.Lock()
        llm = ScriptedLLM(options(), plan("work"))
        agent = BDIAgent("g", llm, registry(work=lambda: ok(lock)))
        agent.believe("lock", lock)
        agent.run()
        assert agent.why().observation is lock
        assert agent.why().beliefs["lock"] is lock
        assert Trace.from_json(agent.trace.to_json()).last.action == "work"


def test_actions_registered_after_the_agent_is_built_are_seen():
    actions = ActionRegistry()
    agent = BDIAgent("g", ScriptedLLM(options(), plan("work")), actions)
    actions.add("work", "Does the work", lambda: ok("done"))
    agent.run()
    assert agent.actions is actions
    assert agent.why("work").observation == "done"
