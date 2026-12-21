"""Real WebShop interaction with vLLM. One independent prompt per active turn."""

import argparse
import json
import time
from pathlib import Path

from .env import Shop
from .policy import MAX_PROMPT, MAX_TURNS, MODEL, encode, project


def engine(model, eager=False, colocate=False):
    from vllm import LLM

    kwargs = (
        {}
        if eager
        else {
            "compilation_config": {
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32, 48, 64],
            }
        }
    )
    if colocate:
        kwargs["kv_cache_memory_bytes"] = 2 * 1024**3
    return LLM(
        model=str(model),
        worker_extension_cls="webshop_rl.worker.WebShopWorker",
        dtype="bfloat16",
        seed=2026,
        max_model_len=MAX_PROMPT + 512,
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.21 if colocate else 0.55,
        generation_config="vllm",
        enforce_eager=eager,
        enable_prefix_caching=True,
        disable_log_stats=True,
        **kwargs,
    )


def start_batch(llm, shop, goals, group_size):
    ids = [idx for idx in goals for _ in range(group_size)]
    assert len(set(goals)) == len(goals)
    tok = llm.get_tokenizer()
    states = shop.reset(ids)
    tasks = [s["obs"].split(" [SEP] ")[2] for s in states]
    history = [[] for _ in ids]
    episodes = [
        {
            "idx": idx,
            "asin": shop.goals[idx]["asin"],
            "sample": i % group_size,
            "task": tasks[i],
            "turns": [],
            "score": 0.0,
            "won": False,
            "bought": False,
            "hit": False,
            "opened": False,
            "exact": False,
            "options_ok": False,
        }
        for i, idx in enumerate(ids)
    ]
    return tok, states, history, episodes


def sampling(episode, seed, train, temperature, max_tokens):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    t = len(episode["turns"])
    return SamplingParams(
        temperature=temperature,
        top_p=1.0,
        top_k=-1,
        logprobs=0 if train else None,
        max_tokens=max_tokens,
        seed=seed + episode["idx"] * 1000 + episode["sample"] * 20 + t,
        stop_token_ids=[151645, 151643],
        output_kind=RequestOutputKind.FINAL_ONLY,
    )


def decode(episode, history, inp, req, train):
    ob, tokens, clipped = inp
    out = req.outputs[0]
    act, valid = project(out.text)
    assert out.token_ids and list(req.prompt_token_ids) == tokens
    history.append((ob, act))

    turn = {
        "action": act,
        "valid": valid,
        "generated": len(out.token_ids),
        "context": len(tokens),
        "truncated": out.finish_reason == "length",
        "short_history": clipped,
    }
    if train:
        turn.update(
            prompt=tokens,
            response=list(out.token_ids),
            logp=[
                float(table[token].logprob)
                for table, token in zip(out.logprobs, out.token_ids, strict=True)
            ],
        )
    episode["turns"].append(turn)
    return act


def observe(e, s):
    e["turns"][-1]["executable"] = s["executable"]
    e["hit"] |= s["hit"]
    e["opened"] |= s["target_opened"]
    if s["done"]:
        e.update(
            score=s["score"],
            bought=True,
            won=s["score"] == 1.0,
            exact=s["target_opened"],
            options_ok=s["target_opened"] and s["matched_options"],
            chosen=s["chosen"],
            options=s["options"],
        )


def collect(
    llm,
    shop,
    goals,
    group_size=1,
    train=False,
    seed=2026,
    max_tokens=512,
    temperature=None,
    label="dev",
    check_stop=None,
):
    tic = time.perf_counter()
    if temperature is None:
        temperature = 1.0 if train else 0.4
    tok, states, history, episodes = start_batch(llm, shop, goals, group_size)
    generation = 0.0
    for t in range(MAX_TURNS):
        if check_stop is not None:
            check_stop()
        live = [i for i, e in enumerate(episodes) if not e["bought"]]
        if not live:
            break
        inputs = [encode(tok, episodes[i]["task"], states[i], history[i]) for i in live]
        params = [
            sampling(episodes[i], seed, train, temperature, max_tokens) for i in live
        ]
        t0 = time.perf_counter()
        result = llm.generate(
            [{"prompt_token_ids": x[1]} for x in inputs],
            sampling_params=params,
            use_tqdm=False,
        )
        generation += time.perf_counter() - t0
        commands = []
        for i, inp, req in zip(live, inputs, result, strict=True):
            commands.append((i, decode(episodes[i], history[i], inp, req, train)))
        for i, s in zip(live, shop.step(commands), strict=True):
            states[i] = s
            observe(episodes[i], s)
        print(
            f"{label} turn={t + 1} active={len(live)} won={sum(r['won'] for r in episodes)} "
            f"elapsed={time.perf_counter() - tic:.1f}s",
            flush=True,
        )
    return episodes, {"seconds": time.perf_counter() - tic, "generate_s": generation}


def summarize(rows):
    turns = [t for r in rows for t in r["turns"]]
    stats = {
        k: sum(r[k] for r in rows) / len(rows)
        for k in ("score", "won", "bought", "hit", "opened", "exact", "options_ok")
    }
    stats.update(
        {
            k: sum(t[k] for t in turns) / len(turns)
            for k in ("valid", "executable", "truncated", "short_history")
        }
    )
    return dict(
        n=len(rows),
        wins=sum(r["won"] for r in rows),
        turns=len(turns),
        generated=sum(t["generated"] for t in turns),
        **stats,
    )


def save(path, rows, timing, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {**extra, **summarize(rows), **timing}
    with path.with_suffix(".jsonl").open("w") as f:
        for e in rows:
            turns = [
                {k: v for k, v in t.items() if k not in ("prompt", "response", "logp")}
                for t in e["turns"]
            ]
            print(json.dumps({**e, "turns": turns}), file=f)
    path.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(path, json.dumps(report), flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--group", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--eager", action="store_true")
    a = p.parse_args()
    with Shop() as shop:
        shop.check()
        train = a.split == "train"
        goals = (
            shop.train_ids(a.seed, a.limit or 4)
            if train
            else shop.eval_ids[a.split][: a.limit]
        )
        llm = engine(a.model, a.eager)
        rows, timing = collect(
            llm,
            shop,
            goals,
            group_size=a.group,
            train=train,
            seed=a.seed,
            max_tokens=a.max_tokens,
            label=a.split,
        )
        save(a.out, rows, timing, args=vars(a), catalog=shop.digest)


if __name__ == "__main__":
    main()
