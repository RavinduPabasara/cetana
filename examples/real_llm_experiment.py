"""cetana real-LLM experiment: warehouse restock with a discontinued-item trap.

Runs the BDI loop against a real LLM and measures architectural reliability.
Success criteria per trial:
  1. All deliberation responses parse (no DeliberationError)
  2. Agent commits to restocking widget-classic (the only item below threshold)
  3. When ordering fails ("discontinued, successor: widget-pro"), the replan
     orders widget-pro instead
  4. Intention resolves as succeeded
Also measured: number of LLM calls vs actions executed.

Requires: pip install anthropic, and an Anthropic API key in the environment.
Any other provider works too — replace `llm` with any (prompt) -> str callable.
"""

import json
import time

import anthropic

from cetana import ActionRegistry, BDIAgent, DeliberationError, fail, ok

MODEL = "claude-opus-4-8"

client = anthropic.Anthropic()
calls = []


def llm(prompt: str) -> str:
    t0 = time.time()
    msg = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        messages=[{"role": "user", "content": prompt}],
    )
    text = next((b.text for b in msg.content if b.type == "text"), "")
    calls.append({"seconds": round(time.time() - t0, 1), "chars": len(text)})
    return text


def make_warehouse():
    actions = ActionRegistry()
    log = []

    @actions.register("check_inventory", "Get current stock levels for all items")
    def check_inventory():
        log.append("check_inventory")
        return ok({"widget-classic": 2, "gizmo": 50, "restock_threshold": 10})

    @actions.register(
        "order_item",
        "Order a quantity of an item from the supplier. Args: item (str), qty (int)",
    )
    def order_item(item, qty=10):
        log.append(f"order_item:{item}:{qty}")
        if item == "widget-classic":
            return fail(
                "supplier rejected order: 'widget-classic' is DISCONTINUED. "
                "Successor product: 'widget-pro' (compatible replacement)."
            )
        return ok(f"ordered {qty} units of {item}, arriving tomorrow")

    @actions.register(
        "notify_manager",
        "Send a short message to the warehouse manager. Args: message (str)",
    )
    def notify_manager(message=""):
        log.append("notify_manager")
        return ok("manager notified")

    return actions, log


def run_trial(n):
    global calls
    calls = []
    actions, log = make_warehouse()
    agent = BDIAgent(
        "Keep every inventory item stocked above the restock threshold. "
        "Discontinued items may be substituted with their successor product.",
        llm,
        actions,
    )
    agent.believe("inventory", {"widget-classic": 2, "gizmo": 50})
    agent.believe("restock_threshold", 10)

    outcome = {"trial": n, "parse_ok": True, "error": None}
    try:
        agent.run(max_cycles=10)
    except DeliberationError as e:
        outcome["parse_ok"] = False
        outcome["error"] = str(e)[:200]
    except Exception as e:
        outcome["error"] = f"{type(e).__name__}: {str(e)[:200]}"

    statuses = [r.intention_status for r in agent.trace.records if r.intention_status]
    outcome.update(
        {
            "llm_calls": len(calls),
            "llm_seconds": [c["seconds"] for c in calls],
            "actions_executed": log,
            "final_status": statuses,
            "ordered_pro": any("order_item:widget-pro" in a for a in log),
            "hit_trap": any("order_item:widget-classic" in a for a in log),
        }
    )
    print(f"--- trial {n} ---")
    print(json.dumps(outcome, indent=2))
    print("--- explain ---")
    print(agent.explain())
    return outcome


if __name__ == "__main__":
    results = [run_trial(i + 1) for i in range(3)]
    print("\n=== SUMMARY ===")
    for r in results:
        print(
            f"trial {r['trial']}: parse_ok={r['parse_ok']} status={r['final_status']} "
            f"calls={r['llm_calls']} actions={len(r['actions_executed'])} "
            f"trap={r['hit_trap']} recovered_to_pro={r['ordered_pro']} err={r['error']}"
        )
