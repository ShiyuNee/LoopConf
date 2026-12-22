"""Generate answers, grade them and report the six benchmark groups."""
import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from http.client import HTTPConnection
from itertools import groupby
from pathlib import Path

from data import load_questions
from evaluate import GRIDS, QA_SAMPLES, judge, valid, write_results
from prompts import prompt

MODELS = Path("models")
OUTPUTS = Path("outputs")
PARSERS = {"varloop": "inkling", "qwen": "qwen3", "gpt20": "openai_gptoss", "gpt120": "openai_gptoss"}


def request(port, route, body=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=5 if body is None else 21600)
    try:
        payload = json.dumps(body) if body is not None else None
        connection.request("POST" if payload else "GET", route, payload, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Server returned HTTP {response.status} for {route}")
        return json.load(response)
    finally:
        connection.close()


def complete(port, alias, text, **params):
    body = dict(model=alias, messages=[dict(role="user", content=text)], **params)
    if alias.startswith("gpt"):
        count = request(port, "/tokenize", dict(model=alias, messages=body["messages"],
                        add_generation_prompt=True, chat_template_kwargs={"reasoning_effort": params["reasoning_effort"]}))
        body["max_tokens"] -= count["count"] + 1
    result = request(port, "/v1/chat/completions", body)
    choice = result["choices"][0]
    finish = choice["finish_reason"]
    if finish not in ("length", "stop"):
        raise RuntimeError(f"Unexpected completion status: {finish}")
    return choice["message"]["content"] or "", result["usage"]["completion_tokens"], finish


@contextmanager
def server(alias, tp, extra):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    model = MODELS / alias
    cmd = ["vllm", "serve", str(model.resolve()), "--served-model-name", alias, "--host", "127.0.0.1",
           "--port", str(port), "--tensor-parallel-size", str(tp), *extra]
    env = dict(os.environ, HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    proc = subprocess.Popen(cmd, start_new_session=True, env=env)
    try:
        deadline = time.monotonic() + 7200
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited while loading {alias}")
            try:
                if alias in {r["id"] for r in request(port, "/v1/models")["data"]}:
                    break
            except (OSError, ValueError, RuntimeError):
                pass
            time.sleep(5)
        else:
            raise TimeoutError(f"Timed out waiting for {alias}")
        yield partial(complete, port, alias)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def sampling(model, effort):
    if model == "qwen":
        thinking = effort == "on"
        return dict(temperature=1.0 if thinking else 0.7, top_p=0.95 if thinking else 0.8,
                    top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0,
                    chat_template_kwargs={"enable_thinking": thinking})
    return dict(temperature=1.0, top_p=1.0, top_k=-1, reasoning_effort=effort)


def parse_confidence(text):
    values = re.findall(r"<confidence>\s*([0-9]+(?:\.[0-9]+)?)\s*</confidence>", text)
    if len(values) != 1:
        return None
    value = float(values[0])
    return value if valid(value) else None


def generate(q, chat, params):
    answers, scores = [], {}
    for kind, repeats in [("pre", 1), ("qa", QA_SAMPLES), ("post", 1)]:
        message = prompt(q, kind)
        for i in range(repeats):
            key = f"{q.id}:{kind}:{i}".encode()
            seed = int(hashlib.sha256(key).hexdigest()[:8], 16) % 2**31
            text, tokens, _ = chat(message, seed=seed, max_tokens=131072, **params)
            if kind != "qa":
                scores[kind] = parse_confidence(text)
                scores[kind + "_tokens"] = tokens
            if kind != "pre":
                tags = re.findall(r"<answer>(.*?)</answer>", text, re.S)
                answers.append(tags[0].strip() if len(tags) == 1 else "")
    return dict(id=q.id, dataset=q.dataset, answers=answers, **scores)


def grade(q, row, chat):
    if len(row["answers"]) != QA_SAMPLES + 1:
        raise ValueError(f"Expected {QA_SAMPLES} QA answers and one post answer for {q.id}")
    labels = [judge(q, a, chat) for a in row["answers"]]
    return dict(id=q.id, dataset=q.dataset, qa=labels[:-1], post_correct=labels[-1],
                **{k: row[k] for k in ("pre", "post", "pre_tokens", "post_tokens")})


def cached(path, task, q, *args):
    if path.exists():
        row = json.loads(path.read_text(encoding="utf-8"))
        if (row["dataset"], row["id"]) != (q.dataset, q.id):
            raise ValueError(f"Question mismatch in {path}. Use a fresh output directory.")
        return row
    result = task(q, *args)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    tmp.replace(path)
    return result


def experiment(model, items, tp, judge_tp):
    root = OUTPUTS / model
    grid = GRIDS[model]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for depth, configs in groupby(grid, key=lambda cfg: cfg[0]):
            opts = ["--reasoning-parser", PARSERS[model]]
            if model == "varloop":
                config = {"text_config": {"loop_num_passes": depth, "loop_share_cache": False}}
                opts += ["--hf-overrides", json.dumps(config), "--max-model-len", "262144"]
            with server(model, tp, opts) as chat:
                for _, effort in configs:
                    print("Generating", model, depth, effort, flush=True)
                    folder = root / f"{depth}-{effort}" / "answers"
                    params = sampling(model, effort)

                    def infer(i):
                        cached(folder / f"{i}.json", generate, items[i], chat, params)

                    list(pool.map(infer, range(len(items))))

        scores = {}
        opts = ["--tokenizer-mode", "deepseek_v41", "--reasoning-parser", "deepseek_v41",
                "--engram-config", '{"cpu_offload":true}']
        with server("judge", judge_tp, opts) as chat:
            for depth, effort in grid:
                print("Grading", model, depth, effort, flush=True)
                folder = root / f"{depth}-{effort}"

                def score(i):
                    row = json.loads((folder / "answers" / f"{i}.json").read_text(encoding="utf-8"))
                    return cached(folder / "grades" / f"{i}.json", grade, items[i], row, chat)

                scores[depth, effort] = list(pool.map(score, range(len(items))))
    write_results(root, scores, model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=GRIDS, default="varloop")
    parser.add_argument("--tp", type=int, default=2, help="Tensor parallel size")
    parser.add_argument("--judge-tp", type=int, help="Judge tensor parallel size (defaults to --tp)")
    args = parser.parse_args()
    for name in (args.model, "judge"):
        if not (MODELS / name / "config.json").is_file():
            parser.error(f"Missing checkpoint: {MODELS / name}")
    items = load_questions(Path("data"))
    experiment(args.model, items, args.tp, args.judge_tp or args.tp)


if __name__ == "__main__":
    main()
