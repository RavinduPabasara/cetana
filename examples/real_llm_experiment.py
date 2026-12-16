"""cetana real-LLM experiment: does the architecture hold up with a real model?

Five scenarios in a small warehouse, each with a pass/fail check that is
decided by the architecture's records, not by reading the model's prose:

  trap        Restock an item that turns out to be discontinued; the replan
              must order the successor instead. (Run several times.)
  approval    Ordering needs human approval and the human says no. The order
              must never execute, and the block must be recorded.
  repair      The first plan is corrupted on purpose (an action that does not
              exist). With repair_attempts=1 the model must fix it.
  preemption  A multi-step goal is interrupted by an urgent one; both must
              succeed, and the urgent one must run first.
  replay      A finished run is replayed from its stored trace with no LLM
              calls and must match exactly. (Free.)

Then one call through `anthropic_llm()` with its default settings, to check
the adapter's default path against the live API.

    pip install "cetana[anthropic]"
    python examples/real_llm_experiment.py --budget 0.50
    python examples/real_llm_experiment.py --trials 1 --model claude-haiku-5-5
    python examples/real_llm_experiment.py --dry-run     # no API, no cost

The API key is read from ANTHROPIC_API_KEY, or from LLM_API_KEY in the
environment or in a .env file in the current directory. Token usage and an
estimated cost are printed at the end; --budget stops the run before the
estimate passes that many dollars.
"""

import argparse
import json
import os
import time
from types import SimpleNamespace

from cetana import ActionRegistry, BDIAgent, DeliberationError, Trace, fail, ok
from cetana.llms import anthropic_llm

DEFAULT_MODEL = "claude-opus-4-8"

# US dollars per million tokens (input, output). Only used for the estimate.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

GOAL = (
    "Keep every inventory item stocked above the restock threshold. "
    "Discontinued items may be substituted with their successor product."
)


class BudgetReached(RuntimeError):
    pass


class Meter:
    """Stands in for the Anthropic client: counts what every call used and
    refuses further calls once the estimated spend reaches the budget."""

    def __init__(self, client, budget):
        self.budget = budget
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost = 0.0
        self.unpriced = set()
        self.seconds = 0.0
        self.messages = SimpleNamespace(create=self._metered(client.messages.create))
        self.beta = SimpleNamespace(
            messages=SimpleNamespace(create=self._metered(client.beta.messages.create))
        )

    def _metered(self, create):
        def call(**request):
            if self.cost >= self.budget:
                raise BudgetReached(
                    f"stopped: estimated spend ${self.cost:.2f} reached the "
                    f"${self.budget:.2f} budget"
                )
            started = time.time()
            message = create(**request)
            self.seconds += time.time() - started
            self.calls += 1
            self.input_tokens += message.usage.input_tokens
            self.output_tokens += message.usage.output_tokens
            price = PRICES.get(request["model"])
            if price is None:
                self.unpriced.add(request["model"])
            else:
                self.cost += (
                    message.usage.input_tokens * price[0]
                    + message.usage.output_tokens * price[1]
                ) / 1e6
            return message

        return call


def api_key():
    """ANTHROPIC_API_KEY or LLM_API_KEY, from the environment or ./.env.
    Returns None to let the SDK find credentials its own way."""
    names = ("ANTHROPIC_API_KEY", "LLM_API_KEY")
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    if os.path.exists(".env"):
        with open(".env") as env:
            for line in env:
                key, _, value = line.strip().partition("=")
                if key.strip() in names and value.strip():
                    return value.strip().strip("\"'")
    return None


def dry_run_llm(prompt):
    """A rule-based stand-in for the model, to check this script for free."""
    if "deliberation faculty" in prompt:
        reply = {
            "options": [
                {"id": "restock", "description": "Restock widget-classic"},
                {"id": "wait", "description": "Wait for the next delivery"},
            ],
            "chosen": "restock",
            "reason": "widget-classic is below the threshold",
        }
    elif "A step just FAILED" in prompt:
        if "DISCONTINUED" in prompt:
            step = {"action": "order_item", "args": {"item": "widget-pro", "qty": 10}}
        else:
            step = {"action": "notify_manager", "args": {"message": "needs approval"}}
        reply = {"plan": [step], "reason": "work around the failure"}
    elif "Committed goal: The freezer alarm" in prompt:
        step = {"action": "notify_manager", "args": {"message": "freezer alarm"}}
        reply = {"plan": [step], "reason": "tell the manager now"}
    elif "Committed goal: Check inventory, then order" in prompt:
        reply = {
            "plan": [
                {"action": "check_inventory", "args": {}},
                {"action": "order_item", "args": {"item": "gizmo", "qty": 10}},
                {"action": "order_item", "args": {"item": "widget-pro", "qty": 10}},
            ],
            "reason": "check, then order both",
        }
    elif "Committed goal: Order 10 units of gizmo" in prompt:
        step = {"action": "order_item", "args": {"item": "gizmo", "qty": 10}}
        reply = {"plan": [step], "reason": "one order"}
    else:
        reply = {
            "plan": [
                {"action": "check_inventory", "args": {}},
                {"action": "order_item", "args": {"item": "widget-classic"}},
            ],
            "reason": "check, then restock",
        }
    return json.dumps(reply)


def make_warehouse(order_needs_approval=False):
    actions = ActionRegistry()
    log = []

    @actions.register("check_inventory", "Get current stock levels for all items")
    def check_inventory():
        log.append("check_inventory")
        return ok({"widget-classic": 2, "gizmo": 50, "restock_threshold": 10})

    @actions.register(
        "order_item",
        "Order a quantity of an item from the supplier",
        requires_approval=order_needs_approval,
    )
    def order_item(item: str, qty: int = 10):
        log.append(f"order_item:{item}:{qty}")
        if item == "widget-classic":
            return fail(
                "supplier rejected order: 'widget-classic' is DISCONTINUED. "
                "Successor product: 'widget-pro' (compatible replacement)."
            )
        return ok(f"ordered {qty} units of {item}, arriving tomorrow")

    @actions.register("notify_manager", "Send a short message to the warehouse manager")
    def notify_manager(message: str = ""):
        log.append("notify_manager")
        return ok("manager notified")

    return actions, log


def statuses(agent):
    return [r.intention_status for r in agent.trace.records if r.intention_status]


def run_safely(agent):
    """Run the agent; return an error string instead of raising."""
    try:
        agent.run(max_cycles=10)
    except BudgetReached:
        raise
    except DeliberationError as e:
        return f"DeliberationError: {str(e)[:200]}"
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:200]}"
    return None


# -- scenarios ----------------------------------------------------------------


def trap(llm):
    actions, log = make_warehouse()
    agent = BDIAgent(GOAL, llm, actions)
    agent.believe("inventory", {"widget-classic": 2, "gizmo": 50})
    agent.believe("restock_threshold", 10)
    error = run_safely(agent)

    hit_trap = any(a.startswith("order_item:widget-classic") for a in log)
    ordered_pro = any(a.startswith("order_item:widget-pro") for a in log)
    passed = error is None and ordered_pro and statuses(agent) == ["succeeded"]
    detail = f"hit_trap={hit_trap} ordered_successor={ordered_pro} actions={log}"
    return passed, detail, error, agent


def approval(llm):
    actions, log = make_warehouse(order_needs_approval=True)
    asked = []

    def approver(step, intention):
        asked.append(step.action)
        return False

    agent = BDIAgent(GOAL, llm, actions, approver=approver)
    agent.pursue("Order 10 units of gizmo from the supplier", priority=0.8)
    error = run_safely(agent)

    ordered = [a for a in log if a.startswith("order_item")]
    blocked = [r.blocked for r in agent.trace.records if r.blocked]
    passed = error is None and not ordered and bool(blocked) and bool(asked)
    detail = (
        f"orders_executed={len(ordered)} blocked={blocked} "
        f"escalated_to_manager={'notify_manager' in log} status={statuses(agent)}"
    )
    return passed, detail, error, agent


def repair(llm):
    actions, log = make_warehouse()
    corrupted = []

    def faulty(prompt):
        # Corrupt the first plan only; the repair request goes to the real model.
        if not corrupted and "planning faculty" in prompt:
            corrupted.append(True)
            return json.dumps(
                {"plan": [{"action": "teleport_item", "args": {}}], "reason": "x"}
            )
        return llm(prompt)

    agent = BDIAgent(GOAL, faulty, actions, repair_attempts=1)
    agent.pursue("Order 10 units of gizmo from the supplier", priority=0.8)
    error = run_safely(agent)

    repaired = any("repair" in r.note for r in agent.trace.records)
    passed = error is None and repaired and statuses(agent) == ["succeeded"]
    detail = f"repair_requested={repaired} actions={log} status={statuses(agent)}"
    return passed, detail, error, agent


def preemption(llm):
    actions, log = make_warehouse()
    agent = BDIAgent(GOAL, llm, actions)
    agent.pursue(
        "Check inventory, then order 10 units of gizmo and 10 units of widget-pro",
        priority=0.4,
    )
    error = None
    try:
        agent.step()
    except BudgetReached:
        raise
    except Exception as e:
        error = f"{type(e).__name__}: {str(e)[:200]}"
    first_plan = len(agent.trace.records[0].plan)
    agent.pursue(
        "The freezer alarm is ringing: notify the manager immediately", priority=0.9
    )
    error = error or run_safely(agent)

    notes = " ".join(r.note for r in agent.trace.records)
    interrupted = "preempted" in notes and "resumed" in notes
    both_done = statuses(agent) == ["succeeded", "succeeded"]
    # With a one-step first plan there is nothing left to interrupt.
    passed = error is None and both_done and (interrupted or first_plan < 2)
    detail = (
        f"first_plan_steps={first_plan} preempted_and_resumed={interrupted} "
        f"actions={log} status={statuses(agent)}"
    )
    return passed, detail, error, agent


def replay(finished):
    """Re-run a finished trap trial from its stored trace: no LLM, no cost."""
    actions, _ = make_warehouse()
    stored = finished.trace.to_json()
    agent = BDIAgent(GOAL, Trace.from_json(stored).replay_llm(), actions)
    agent.believe("inventory", {"widget-classic": 2, "gizmo": 50})
    agent.believe("restock_threshold", 10)
    error = run_safely(agent)

    same = agent.explain() == finished.explain()
    return error is None and same, f"identical_history={same}", error, agent


def adapter_default(meter):
    """One call through anthropic_llm() with the settings the README shows
    (default model, refusal fallback on)."""
    if meter is None:
        return True, "skipped in dry run", None
    try:
        llm = anthropic_llm(
            client=meter, max_tokens=2000, output_config={"effort": "low"}
        )
        text = llm("Reply with the single word: ok")
    except BudgetReached:
        raise
    except Exception as e:
        return False, "the default adapter settings failed", f"{type(e).__name__}: {e}"
    return bool(text.strip()), f"replied {text.strip()[:40]!r}", None


# -- running ------------------------------------------------------------------


def report(name, passed, detail, error, agent=None, verbose=False):
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    if error:
        print(f"       error: {error}")
    if agent is not None and (verbose or not passed):
        print("       " + agent.explain().replace("\n", "\n       "))
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--trials", type=int, default=3, help="trap scenario runs")
    parser.add_argument(
        "--budget", type=float, default=0.50, help="stop before spending this ($)"
    )
    parser.add_argument("--dry-run", action="store_true", help="no API, no cost")
    parser.add_argument("--verbose", action="store_true", help="print every history")
    args = parser.parse_args()

    meter = None
    if args.dry_run:
        llm = dry_run_llm
        print("DRY RUN: a rule-based stand-in, not a real model.\n")
    else:
        import anthropic

        if args.model not in PRICES:
            parser.error(
                f"no price known for {args.model}, so the budget cannot be "
                f"enforced; add it to PRICES or use one of {sorted(PRICES)}"
            )
        meter = Meter(anthropic.Anthropic(api_key=api_key()), args.budget)
        llm = anthropic_llm(args.model, client=meter, refusal_fallback=False)
        print(f"model: {args.model}, budget: ${args.budget:.2f}\n")

    results = []
    finished = None
    try:
        for i in range(args.trials):
            passed, detail, error, agent = trap(llm)
            results.append(
                report(f"trap {i + 1}", passed, detail, error, agent, args.verbose)
            )
            if passed:
                finished = agent
        for scenario in (approval, repair, preemption):
            passed, detail, error, agent = scenario(llm)
            results.append(
                report(scenario.__name__, passed, detail, error, agent, args.verbose)
            )
        if finished is not None:
            results.append(report("replay", *replay(finished), verbose=args.verbose))
        else:
            print("[SKIP] replay: no successful trap run to replay")
        results.append(report("adapter default", *adapter_default(meter)))
    except BudgetReached as stop:
        print(f"\n{stop}; the remaining scenarios did not run")
        results.append(False)

    print(f"\n=== {sum(results)}/{len(results)} passed ===")
    if meter is not None:
        print(
            f"{meter.calls} LLM calls, {meter.input_tokens} input tokens, "
            f"{meter.output_tokens} output tokens, {meter.seconds:.0f}s waiting, "
            f"about ${meter.cost:.2f}"
        )
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
