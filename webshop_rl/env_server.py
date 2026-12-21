"""A text-only subprocess; one isolated session table per trajectory."""

import copy
import json
import os
import sys
import traceback
from pathlib import Path


def main():
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # Java and upstream progress logs must not enter JSON protocol.
    sys.path.insert(0, str(Path(".vendor/webshop").resolve()))
    from web_agent_site.engine.engine import parse_action
    from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv

    cfg = {"seed": 0, "human_goals": False, "observation_mode": "text"}
    server = WebAgentTextEnv(**cfg).server
    sessions = []

    def reset(idx):
        isolated = copy.copy(server)
        isolated.user_sessions = {}
        env = WebAgentTextEnv(server=isolated, **cfg)
        obs, _ = env.reset(session=idx)
        assert isolated.user_sessions[str(idx)]["goal"] is server.goals[idx]
        sessions.append((env, str(idx)))
        return {"obs": obs, "available": env.get_available_actions()}

    def step(i, action):
        env, sid = sessions[i]
        session = env.server.user_sessions[sid]
        assert env.session == sid and not session["done"]
        kind, arg = parse_action(action)
        admissible = (kind == "search" and bool(arg)) or (
            kind == "click" and arg in env.text_to_clickable and arg != "search"
        )
        obs, score, done, _ = env.step(action)
        goal = session["goal"]
        available = {} if done else env.get_available_actions()
        purchased = session.get("asin")
        return {
            "obs": obs,
            "score": score,
            "done": done,
            "available": available,
            "executable": admissible,
            "hit": goal["asin"].lower() in available.get("clickables", []),
            "target_opened": goal["asin"] == purchased,
            "chosen": purchased if done else None,
            "options": session.get("options", {}).copy(),
            "matched_options": all(
                session.get("options", {}).get(k) == v
                for k, v in goal["goal_options"].items()
            ),
        }

    for line in sys.stdin:
        try:
            op, payload = json.loads(line)
            if op == "catalog":
                result = [
                    {
                        "idx": i,
                        "asin": g["asin"],
                        "task": g["instruction_text"],
                        "price": server.product_prices[g["asin"]],
                        "cap": g["price_upper"],
                        "options": g["goal_options"],
                        "title": g["name"],
                    }
                    for i, g in enumerate(server.goals)
                ]
            elif op == "reset":
                sessions.clear()
                result = [reset(i) for i in payload]
            elif op == "step":
                result = [step(i, action) for i, action in payload]
            else:
                raise ValueError(op)
            print(json.dumps({"ok": result}), file=out)
        except Exception:  # noqa: BLE001 - forward full traceback to the controlling process
            print(json.dumps({"error": traceback.format_exc()}), file=out)


if __name__ == "__main__":
    main()
