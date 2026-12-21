"""Check the upstream option matcher using exact labels, without changing rewards."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(".vendor/webshop").resolve()))


def main():
    from web_agent_site.engine.goal import get_option_reward
    from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv

    g = WebAgentTextEnv(seed=0, human_goals=False, observation_mode="text").server.goals
    splits = json.loads(Path("data/proposed_asins.json").read_text())
    by_asin = {a: k for k, items in splits.items() for a in items}
    eval_ids = json.loads(Path("data/manifest.json").read_text())["eval_ids"]
    out = {}
    for name, subset in {
        **{k: [i for i, x in enumerate(g) if by_asin[x["asin"]] == k] for k in splits},
        **{"fixed_" + k: v for k, v in eval_ids.items()},
    }.items():
        bad = []
        for i in subset:
            opt = g[i]["goal_options"]
            if opt and get_option_reward(list(opt.values()), opt.items())[0] != 1:
                bad.append(i)
        out[name] = {"count": len(subset), "undercounted": len(bad), "ids": bad}
        print(name, len(bad), "/", len(subset))
    Path("reports/options.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
