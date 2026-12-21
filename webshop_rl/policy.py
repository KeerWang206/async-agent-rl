"""Match the upstream WebshopEnvironmentManager prompt and two-turn history."""

from upstream.projection import webshop_projection
from upstream.prompts.webshop import WEBSHOP_TEMPLATE, WEBSHOP_TEMPLATE_NO_HIS

MODEL = "models/Qwen2.5-1.5B-Instruct"
MAX_PROMPT = 4096
MAX_TURNS = 15


def observation(state, task):
    parts = state["obs"].split(" [SEP] ")
    if task not in parts:
        return state["obs"]
    return " [SEP] ".join(f"'{p}'" for p in parts[parts.index(task) + 1 :])


def prompt(task, obs, available, history, depth=2):
    actions = ["search[<your query>]"] if available["has_search_bar"] else []
    actions += [f"click[{txt}]" for txt in available["clickables"]]
    kwargs = {
        "task_description": task,
        "current_observation": obs,
        "available_actions": "\n".join(f"'{s}'," for s in actions),
    }
    if not history or not depth:
        return WEBSHOP_TEMPLATE_NO_HIS.format(**kwargs)
    first = max(0, len(history) - depth)
    lines = [
        f"[Observation {j}: '{prev}', Action {j}: '{act}']"
        for j, (prev, act) in enumerate(history[first:], first + 1)
    ]
    return WEBSHOP_TEMPLATE.format(
        **kwargs,
        step_count=len(history),
        history_length=len(lines),
        action_history="\n".join(lines),
        current_step=len(history) + 1,
    )


def encode(tok, task, state, history):
    obs = observation(state, task)
    for depth in [2, 1, 0]:
        text = prompt(task, obs, state["available"], history, depth)
        ids = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
        if len(ids) <= MAX_PROMPT:
            return obs, ids, depth < 2
    raise ValueError("Observation alone exceeds prompt budget")


def project(text):
    actions, valid = webshop_projection([text])
    return actions[0], bool(valid[0])
