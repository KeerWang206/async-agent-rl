"""Overlap environment interaction with generation within one on-policy batch."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from .policy import MAX_TURNS, encode
from .rollout import decode, observe, sampling, start_batch


def _step(shop, commands):
    start = perf_counter()
    states = shop.step(commands)
    return states, perf_counter() - start


def collect_pipeline(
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
    """A trajectory is either decoding, waiting for its environment, or terminal."""
    tic = perf_counter()
    engine = llm.llm_engine
    if engine.has_unfinished_requests():
        raise RuntimeError("pipeline needs exclusive ownership of the engine")
    if temperature is None:
        temperature = 1.0 if train else 0.4
    tok, states, history, episodes = start_batch(llm, shop, goals, group_size)
    pending = {}
    jobs = deque()
    finished = 0
    steps = 0
    env_s = exposed_s = generation_s = 0.0
    rejoined = 0
    max_backlog = 0

    def submit(i, state):
        episode = episodes[i]
        prompt = encode(tok, episode["task"], state, history[i])
        turn = len(episode["turns"])
        request_id = f"{label}-{i}-{turn}"
        params = sampling(episode, seed, train, temperature, max_tokens)
        # Use explicit external IDs. vLLM 0.19.1 returns randomized internal IDs
        # from enqueue, but emits the external ID in RequestOutput.
        item = llm._preprocess_cmpl_one({"prompt_token_ids": prompt[1]})
        engine.add_request(request_id, item, params)
        pending[request_id] = (i, prompt)

    try:
        # A single owner serializes calls to the simulator's stdin/stdout.
        # The main thread owns the tokenizer and the engine, including aborts.
        with ThreadPoolExecutor(max_workers=1) as pool:
            for i, s in enumerate(states):
                submit(i, s)
            while pending or jobs:
                if check_stop is not None and steps % 32 == 0:
                    check_stop()
                while jobs and (not pending or jobs[0][1].done()):
                    already_decoding = bool(pending)
                    batch, job = jobs.popleft()
                    start = perf_counter()
                    result, service = job.result()
                    exposed_s += perf_counter() - start
                    env_s += service
                    for (i, _), state in zip(batch, result, strict=True):
                        episode = episodes[i]
                        observe(episode, state)
                        if state["done"] or len(episode["turns"]) == MAX_TURNS:
                            finished += 1
                        else:
                            if already_decoding:
                                rejoined += 1
                            submit(i, state)
                if not pending:
                    continue
                if not engine.has_unfinished_requests():
                    raise RuntimeError("missing completion")
                start = perf_counter()
                outputs = engine.step()
                generation_s += perf_counter() - start
                steps += 1
                commands = []
                for req in outputs:
                    if not req.finished or req.request_id not in pending:
                        raise RuntimeError("partial, duplicate or foreign completion")
                    i, inp = pending.pop(req.request_id)
                    commands.append(
                        (i, decode(episodes[i], history[i], inp, req, train))
                    )
                if commands:
                    jobs.append((commands, pool.submit(_step, shop, commands)))
                    max_backlog = max(max_backlog, len(jobs))
                if steps % 512 == 0:
                    print(
                        f"{label} engine_steps={steps} done={finished} decoding={len(pending)} elapsed={perf_counter() - tic:.1f}s",
                        flush=True,
                    )
        if finished != len(episodes) or engine.has_unfinished_requests():
            raise RuntimeError("incomplete batch at policy boundary")
    except BaseException:
        if pending:
            engine.abort_request(list(pending))
        raise
    return episodes, {
        "seconds": perf_counter() - tic,
        "generate_s": generation_s,
        "env_service_s": env_s,
        "env_wait_s": exposed_s,
        "rejoined_while_decoding": rejoined,
        "engine_steps": steps,
        "max_env_batches": max_backlog,
    }
