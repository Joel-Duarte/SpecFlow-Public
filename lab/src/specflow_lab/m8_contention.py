from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from time import perf_counter_ns

from specflow_lab.m8_system1 import elapsed_ms, ettin_ranker, llama_server
from specflow_lab.speech import DEFAULT_VITS_MODEL, StreamingSttEngine, TtsSynthesizer


def measure_stage(run, start, inputs):
    start.wait()
    rows = []
    for value in inputs:
        t0 = perf_counter_ns()
        run(value)
        rows.append(elapsed_ms(t0))
    return rows


def measure_prediction(predict, start, stop, prefixes):
    import itertools

    start.wait()
    rows = []
    for name, text in itertools.cycle(prefixes):
        if stop.is_set():
            break
        t0 = perf_counter_ns()
        _, phases = predict(name, text)
        rows.append({"request_ms": elapsed_ms(t0), **phases})
        stop.wait(max(0.0, 0.050 - elapsed_ms(t0) / 1000))
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Paired local STT, TTS, and LLM contention without a voice latency claim"
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--llm", required=True, type=Path)
    parser.add_argument("--ettin", required=True, type=Path)
    args = parser.parse_args()

    cohort = json.loads(args.manifest.read_text())
    tts = TtsSynthesizer(model_name=DEFAULT_VITS_MODEL, num_threads=2)
    stt = StreamingSttEngine(num_threads=2)
    predict, _ = ettin_ranker(args.ettin, cohort["catalogs"], 2)
    prefixes = [
        (name, text)
        for name, cases in cohort["scenarios"].items()
        for case in cases
        for text in case["prefixes"]
    ]
    speech = [
        "Find the July Register in the archive and read me the twelfth page.",
        "Check rail service advisories for the next departure from Park Lane.",
        "Show the kiln firing telemetry for chamber South Four and four samples.",
        "Tell me which shelf contains the June samples.",
    ]
    clips = [tts.synthesize(text) for text in speech]

    def transcribe(clip):
        stt.transcribe_streaming(
            clip.samples,
            sample_rate=clip.sample_rate,
            lead_silence_ms=0,
            tail_silence_ms=250,
        )

    transcribe(clips[0])
    pairs = []
    with (
        llama_server(args.server, args.llm, 2, "cuda") as (conn, _, pid),
        ThreadPoolExecutor(4) as pool,
    ):

        def generate(text):
            body = json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": text + " Give a concise response."}
                    ],
                    "temperature": 0,
                    "max_tokens": 40,
                    "cache_prompt": False,
                }
            )
            conn.request(
                "POST",
                "/v1/chat/completions",
                body,
                {"Content-Type": "application/json"},
            )
            reply = conn.getresponse()
            payload = json.loads(reply.read())
            if reply.status != 200 or not payload["choices"][0]["message"]["content"]:
                raise RuntimeError(f"LLM request failed: {payload}")

        generate(speech[0])
        for round_index in range(5):
            for predicting in [bool(round_index % 2), not bool(round_index % 2)]:
                start = Barrier(4 + int(predicting))
                stop = Event()
                t0 = perf_counter_ns()
                stt_result = pool.submit(measure_stage, transcribe, start, clips * 3)
                tts_result = pool.submit(
                    measure_stage, tts.synthesize, start, speech * 3
                )
                llm_result = pool.submit(measure_stage, generate, start, speech)
                predictor = (
                    pool.submit(measure_prediction, predict, start, stop, prefixes)
                    if predicting
                    else None
                )
                start.wait()
                try:
                    row = {
                        "round": round_index,
                        "predicting": predicting,
                        "stt_ms": stt_result.result(),
                        "tts_ms": tts_result.result(),
                        "llm_ms": llm_result.result(),
                        "wall_ms": elapsed_ms(t0),
                    }
                finally:
                    stop.set()
                row["predictions"] = predictor.result() if predictor else []
                pairs.append(row)
    print(
        json.dumps(
            {
                "trials": pairs,
                "stt_revision": stt.model_spec.revision,
                "tts_revision": tts.model_spec.revision,
                "llm_server_pid": pid,
                "llm_name": args.llm.name,
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
