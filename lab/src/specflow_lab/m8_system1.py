from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import resource
import socket
import subprocess
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from time import perf_counter_ns, process_time, sleep

NO_TOOL = "NO_TOOL"
NO_TOOL_DESCRIPTION = (
    "Conversation, greeting, thanks, or another request that needs no tool"
)


def elapsed_ms(start: int) -> float:
    return (perf_counter_ns() - start) / 1e6


def schema_options(catalog: dict) -> dict[str, str]:
    return {
        **{
            key: f"{item['description']}. Arguments: {', '.join(item['schema']['properties'])}"
            for key, item in catalog.items()
        },
        NO_TOOL: NO_TOOL_DESCRIPTION,
    }


def ngrams(text: str) -> Counter:
    words = re.findall(r"\w+", text.casefold())
    return Counter(
        gram
        for word in words
        for gram in (word, *(word[i : i + 3] for i in range(len(word) - 2)))
    )


def sparse_ranker(catalogs):
    docs = {
        name: {tool: ngrams(text) for tool, text in schema_options(cat).items()}
        for name, cat in catalogs.items()
    }

    def predict(name, text):
        terms = ngrams(text)
        scores = {
            key: terms.total()
            and sum((terms & doc).values()) / math.sqrt(terms.total() * doc.total())
            for key, doc in docs[name].items()
        }
        if max(scores.values()) == 0:
            scores[NO_TOOL] = 1.0
        return scores, {}

    return predict


def ettin_ranker(path, catalogs, threads):
    start = perf_counter_ns()
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    imports_ms = elapsed_ms(start)
    start = perf_counter_ns()
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokenizer.enable_truncation(128)
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = threads
    settings.inter_op_num_threads = 1
    model = ort.InferenceSession(
        str(path / "model_int8.onnx"), settings, providers=["CPUExecutionProvider"]
    )
    init_ms = elapsed_ms(start)

    def embed(text):
        start = perf_counter_ns()
        encoding = tokenizer.encode(text)
        ids = np.asarray([encoding.ids], dtype=np.int64)
        mask = np.asarray([encoding.attention_mask], dtype=np.int64)
        tokenization_ms = elapsed_ms(start)
        start = perf_counter_ns()
        (hidden,) = model.run(None, {"input_ids": ids, "attention_mask": mask})
        forward_ms = elapsed_ms(start)
        vector = hidden[0].mean(axis=0)
        vector /= max(np.linalg.norm(vector), 1e-12)
        return vector, {"tokenization_ms": tokenization_ms, "forward_ms": forward_ms}

    start = perf_counter_ns()
    first_phases = embed("show me the inventory")[1]
    first_ms = elapsed_ms(start)
    start = perf_counter_ns()
    docs = {
        name: {tool: embed(text)[0] for tool, text in schema_options(cat).items()}
        for name, cat in catalogs.items()
    }
    schema_cache_ms = elapsed_ms(start)

    def predict(name, text):
        query, times = embed(text)
        return {key: float(query @ vector) for key, vector in docs[name].items()}, times

    return predict, {
        "imports_ms": imports_ms,
        "initialize_ms": init_ms,
        "first_inference_ms": first_ms,
        "first_inference_phases": first_phases,
        "schema_cache_ms": schema_cache_ms,
        "runtime": f"onnxruntime {ort.__version__}",
        "model_bytes": (path / "model_int8.onnx").stat().st_size,
    }


@contextmanager
def resident_ipc(predict):
    host, client = socket.socketpair()

    def serve():
        with host, host.makefile("rwb") as stream:
            for line in stream:
                request = json.loads(line)
                start = perf_counter_ns()
                scores, phases = predict(*request)
                phases["server_prediction_ms"] = elapsed_ms(start)
                stream.write(json.dumps([scores, phases]).encode() + b"\n")
                stream.flush()

    worker = Thread(target=serve)
    worker.start()
    try:
        with client, client.makefile("rwb") as channel:

            def request(name, text):
                start = perf_counter_ns()
                payload = json.dumps([name, text]).encode() + b"\n"
                serialization_ms = elapsed_ms(start)
                channel.write(payload)
                channel.flush()
                scores, phases = json.loads(channel.readline())
                phases["serialization_ms"] = serialization_ms
                phases["ipc_extra_ms"] = (
                    elapsed_ms(start) - phases["server_prediction_ms"]
                )
                return scores, phases

            yield request
    finally:
        worker.join()


def laya_ranker(path, catalogs, threads, device):
    start = perf_counter_ns()
    import torch
    from laya import Agent, __version__

    imports_ms = elapsed_ms(start)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    start = perf_counter_ns()
    model = Agent(str(path), device=device, backend="eager", vegaml=False)
    init_ms = elapsed_ms(start)
    questions = {
        name: {
            "tool": {
                "type": "choice",
                "instructions": "Which tool, if any, does this user request?",
                "criteria": schema_options(cat),
            }
        }
        for name, cat in catalogs.items()
    }

    def predict(name, text):
        result = model.predict(text, questions[name])["answers"]["tool"]
        if device == "cuda":
            torch.cuda.synchronize()
        return result["probabilities"], {}

    return predict, {
        "imports_ms": imports_ms,
        "initialize_ms": init_ms,
        "runtime": f"laya {__version__}, torch {torch.__version__}",
        "model_bytes": (path / "model.safetensors").stat().st_size,
    }


@contextmanager
def llama_server(server: Path, model: Path, threads: int, device: str):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    argv = [
        str(server),
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--threads",
        str(threads),
        "--ctx-size",
        "2048",
        "--parallel",
        "1",
        "--jinja",
        "--n-gpu-layers",
        "99" if device == "cuda" else "0",
    ]
    with tempfile.TemporaryFile() as logs:
        start = perf_counter_ns()
        proc = subprocess.Popen(argv, stdout=logs, stderr=logs)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            while elapsed_ms(start) < 30_000 and proc.poll() is None:
                try:
                    conn.request("GET", "/health")
                    reply = conn.getresponse()
                    reply.read()
                    if reply.status == 200:
                        break
                except OSError:
                    conn.close()
                sleep(0.02)
            else:
                logs.seek(0, os.SEEK_END)
                logs.seek(max(0, logs.tell() - 1500))
                raise RuntimeError(
                    f"llama-server startup failed: {logs.read().decode(errors='replace')}"
                )
            yield conn, elapsed_ms(start), proc.pid
        finally:
            conn.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def native_function_call(text: str) -> tuple[str, dict] | None:
    match = re.fullmatch(
        r"<start_function_call>call:(\w+)\{(.*)\}<end_function_call>",
        text.strip(),
        re.DOTALL,
    )
    if match is None:
        return None
    body = match[2].strip()
    field = re.compile(
        r"\s*(\w+)\s*:\s*(<escape>.*?<escape>|-?[0-9]+(?:\.[0-9]+)?|true|false|null)\s*",
        re.DOTALL,
    )
    args = {}
    while body:
        entry = field.match(body)
        if entry is None or entry[1] in args:
            return None
        value = entry[2]
        if value.startswith("<escape>"):
            args[entry[1]] = value.removeprefix("<escape>").removesuffix("<escape>")
        else:
            try:
                args[entry[1]] = json.loads(value)
            except ValueError:
                return None
        body = body[entry.end() :]
        if body:
            if not body.startswith(",") or not body[1:].strip():
                return None
            body = body[1:]
    return match[1], args


def functiongemma_runner(conn, catalogs):
    from jsonschema import Draft202012Validator

    names = {tool.replace(".", "_"): tool for cat in catalogs.values() for tool in cat}
    functions = {
        name: [
            {
                "type": "function",
                "function": {
                    "name": tool.replace(".", "_"),
                    "description": item["description"],
                    "parameters": item["schema"],
                },
            }
            for tool, item in cat.items()
        ]
        for name, cat in catalogs.items()
    }
    validators = {
        tool: Draft202012Validator(item["schema"])
        for cat in catalogs.values()
        for tool, item in cat.items()
    }

    def predict(name, text):
        start = perf_counter_ns()
        body = json.dumps(
            {
                "messages": [
                    {
                        "role": "developer",
                        "content": "You are a model that can do function calling with the following functions",
                    },
                    {"role": "user", "content": text},
                ],
                "tools": functions[name],
                "temperature": 0,
                "max_tokens": 64,
                "stop": ["<start_function_response>"],
                "cache_prompt": False,
            }
        )
        serialization_ms = elapsed_ms(start)
        start = perf_counter_ns()
        conn.request(
            "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        raw = response.read()
        connection_ms = elapsed_ms(start)
        if response.status != 200:
            raise RuntimeError(
                f"llama-server returned {response.status}: {raw[:400]!r}"
            )
        start = perf_counter_ns()
        decoded = json.loads(raw)
        message = decoded["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        content = message.get("content") or ""
        native_count = content.count("<start_function_call>")
        parsed = (
            native_function_call(content) if not calls and native_count == 1 else None
        )
        if len(calls) == 1:
            function = calls[0]["function"]
            try:
                parsed = function["name"], json.loads(function["arguments"])
            except (TypeError, ValueError):
                pass
        operation = None
        if parsed is not None:
            function_name, args = parsed
            tool = names.get(function_name)
            operation = {
                "tool": tool,
                "args": args,
                "schema_valid": tool in catalogs[name]
                and validators[tool].is_valid(args),
            }
        times = {
            "serialization_ms": serialization_ms,
            "loopback_request_ms": connection_ms,
            "parse_validate_ms": elapsed_ms(start),
            "tool_calls": len(calls) or native_count,
            "operation": operation,
            "server_timings": decoded.get("timings", {}),
        }
        return {}, times

    return predict


def measure(cohort, predict, rounds):
    rows = []
    for round_index in range(rounds):
        cpu_start = process_time()
        start_round = perf_counter_ns()
        for name, scenarios in cohort["scenarios"].items():
            for scenario in scenarios:
                for index, text in enumerate(scenario["prefixes"], 1):
                    start = perf_counter_ns()
                    scores, phases = predict(name, text)
                    request_ms = elapsed_ms(start)
                    ranking = sorted(scores, key=lambda tool: (-scores[tool], tool))
                    rows.append(
                        {
                            "round": round_index,
                            "catalog": name,
                            "case": scenario["id"],
                            "prefix": index,
                            "target": scenario["tool"],
                            "ranking": ranking,
                            "scores": scores,
                            "request_ms": request_ms,
                            **phases,
                        }
                    )
        rows[-1].update(
            round_cpu_ms=(process_time() - cpu_start) * 1000,
            round_wall_ms=elapsed_ms(start_round),
        )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Screen local System 1 checkpoints on synthetic tool prefixes"
    )
    parser.add_argument("backend", choices=["sparse", "ettin", "laya", "functiongemma"])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--server", type=Path)
    parser.add_argument(
        "--resident-ipc",
        action="store_true",
        help="measure Ettin through a local Unix socket pair",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.backend != "sparse" and args.model is None:
        parser.error("--model is required")
    if args.backend == "functiongemma" and args.server is None:
        parser.error("--server is required for FunctionGemma")
    if args.resident_ipc and args.backend != "ettin":
        parser.error("--resident-ipc applies to Ettin")
    if args.rounds < 1 or args.threads < 1:
        parser.error("--rounds and --threads must be positive")
    if args.device != "cpu" and args.backend in {"ettin", "sparse"}:
        parser.error("this backend only supports CPU")

    cohort = json.loads(args.manifest.read_text())
    launch = os.environ.get("SPECFLOW_M8_PROCESS_LAUNCH_NS")
    startup_ms = elapsed_ms(int(launch)) if launch else None
    warmup = (next(iter(cohort["catalogs"])), "show me the inventory")
    if args.backend == "functiongemma":
        previous_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
        with llama_server(args.server, args.model, args.threads, args.device) as (
            conn,
            start_ms,
            pid,
        ):
            predict = functiongemma_runner(conn, cohort["catalogs"])
            start = perf_counter_ns()
            first = predict(*warmup)[1]
            first_ms = elapsed_ms(start)
            rows = measure(cohort, predict, args.rounds)
            status = Path(f"/proc/{pid}/status").read_text().splitlines()
            metrics = {
                "server_initialize_ms": start_ms,
                "first_inference_ms": first_ms,
                "first_inference_phases": first,
                "model_bytes": args.model.stat().st_size,
                "server_peak_rss_kib": next(
                    int(line.split()[1]) for line in status if line.startswith("VmHWM:")
                ),
            }
        server_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
        metrics["server_total_cpu_ms"] = 1000 * (
            server_cpu.ru_utime
            + server_cpu.ru_stime
            - previous_cpu.ru_utime
            - previous_cpu.ru_stime
        )
    else:
        if args.backend == "ettin":
            predict, metrics = ettin_ranker(
                args.model, cohort["catalogs"], args.threads
            )
        elif args.backend == "laya":
            predict, metrics = laya_ranker(
                args.model, cohort["catalogs"], args.threads, args.device
            )
        else:
            predict, metrics = sparse_ranker(cohort["catalogs"]), {}
        if "first_inference_ms" not in metrics:
            start = perf_counter_ns()
            predict(*warmup)
            metrics["first_inference_ms"] = elapsed_ms(start)
        if args.resident_ipc:
            with resident_ipc(predict) as request:
                request(*warmup)
                rows = measure(cohort, request, args.rounds)
        else:
            rows = measure(cohort, predict, args.rounds)
        if args.device == "cuda":
            import torch

            metrics["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    print(
        json.dumps(
            {
                "backend": args.backend,
                "device": args.device,
                "threads": args.threads,
                "transport": "socketpair"
                if args.resident_ipc
                else (
                    "loopback_http" if args.backend == "functiongemma" else "in_process"
                ),
                "python_module_startup_ms": startup_ms,
                "client_peak_rss_kib": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
                "metrics": metrics,
                "trials": rows,
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
