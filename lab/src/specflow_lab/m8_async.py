from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Protocol

from specflow_lab.m8_system1 import elapsed_ms, ettin_ranker


class AsyncRanker(Protocol):
    async def predict(self, catalog: str, prefix: str) -> dict[str, float]: ...


@dataclass(frozen=True)
class Request:
    session: str
    revision: int
    catalog: str
    prefix: str
    deadline_ns: int


class PredictionLane:
    def __init__(self, ranker: AsyncRanker, predicted_cost_ms: float):
        self.ranker = ranker
        self.predicted_cost_ms = predicted_cost_ms
        self.current: dict[str, Request] = {}
        self.request: Request | None = None
        self.task: asyncio.Task | None = None
        self.events: list[dict] = []

    def offer(
        self, request: Request, *, use_budget: bool, nano_ready: bool = False
    ) -> str:
        previous = self.current.get(request.session)
        if previous is not None and request.revision < previous.revision:
            return "stale_offer"
        self.current[request.session] = request
        if request == self.request:
            return "coalesced"
        if use_budget:
            if nano_ready:
                return "nano_ready"
            if perf_counter_ns() + self.predicted_cost_ms * 1e6 >= request.deadline_ns:
                return "insufficient_headroom"
        if self.task is not None and not self.task.done():
            return "busy"
        self.request = request
        self.task = asyncio.create_task(self._finish(request, perf_counter_ns()))
        return "launched"

    def invalidate(self, session: str) -> None:
        self.current.pop(session, None)

    async def _finish(self, request: Request, offered_ns: int) -> None:
        started_ns = perf_counter_ns()
        scores = None
        if started_ns >= request.deadline_ns:
            status = "missed_deadline"
        elif self.current.get(request.session) != request:
            status = "obsolete"
        else:
            try:
                scores = await self.ranker.predict(request.catalog, request.prefix)
            except (RuntimeError, ValueError, OSError) as exc:
                status = type(exc).__name__
            else:
                if self.current.get(request.session) != request:
                    status = "obsolete"
                elif perf_counter_ns() >= request.deadline_ns:
                    status = "missed_deadline"
                else:
                    status = "ready"
        self.events.append(
            {
                "session": request.session,
                "revision": request.revision,
                "status": status,
                "queue_ms": (started_ns - offered_ns) / 1e6,
                "total_ms": elapsed_ms(offered_ns),
                "top_tool": max(scores, key=scores.get)
                if status == "ready" and scores
                else None,
            }
        )

    async def drain(self) -> None:
        if self.task is not None:
            await self.task


class LocalRanker:
    def __init__(self, predict, injected_delay_ms):
        self.predict_local = predict
        self.delay = injected_delay_ms / 1000

    async def predict(self, catalog: str, prefix: str) -> dict[str, float]:
        if self.delay:
            await asyncio.sleep(self.delay)
        return (await asyncio.to_thread(self.predict_local, catalog, prefix))[0]


async def stream_case(lane, name, scenario, readiness, use_budget):
    session = f"{name}/{scenario['id']}"
    interval_s = 0.02
    warm_gap_s = 0.025
    epoch = perf_counter_ns()
    offers = []
    for i, prefix in enumerate(scenario["prefixes"]):
        target = epoch + int(i * interval_s * 1e9)
        await asyncio.sleep(max(0, (target - perf_counter_ns()) / 1e9))
        deadline = target + int((warm_gap_s if i == 3 else interval_s) * 1e9)
        request = Request(session, i + 1, name, prefix, deadline)
        start = perf_counter_ns()
        admission = lane.offer(
            request,
            use_budget=use_budget,
            nano_ready=readiness[i]["selection"] == "select",
        )
        offers.append(
            {"revision": i + 1, "admission": admission, "offer_ms": elapsed_ms(start)}
        )
    demand = epoch + int((3 * interval_s + warm_gap_s) * 1e9)
    await asyncio.sleep(max(0, (demand - perf_counter_ns()) / 1e9))
    reached_ms = (perf_counter_ns() - demand) / 1e6
    lane.invalidate(session)
    return {
        "session": session,
        "target_tool": scenario["tool"],
        "demand_timer_drift_ms": reached_ms,
        "offers": offers,
    }


async def replay(cohort, readiness, predict):
    cases = [
        (name, case)
        for name, scenarios in cohort["scenarios"].items()
        for case in scenarios
    ]
    trials = []
    for round_index in range(5):
        for delay_ms in (0, 40):
            for use_budget in (bool(round_index % 2), not bool(round_index % 2)):
                lane = PredictionLane(
                    LocalRanker(predict, delay_ms), predicted_cost_ms=4 + delay_ms
                )
                stream_rows = []
                for i in range(0, len(cases), 2):
                    stream_rows.extend(
                        await asyncio.gather(
                            *(
                                stream_case(
                                    lane,
                                    name,
                                    case,
                                    readiness[(name, case["id"])],
                                    use_budget,
                                )
                                for name, case in cases[i : i + 2]
                            )
                        )
                    )
                await lane.drain()
                trials.append(
                    {
                        "round": round_index,
                        "additive_delay_ms": delay_ms,
                        "budgeted": use_budget,
                        "streams": stream_rows,
                        "requests": lane.events,
                    }
                )
    return trials


def main():
    parser = argparse.ArgumentParser(
        description="Replay a bounded asynchronous ranker beside two foreground event streams"
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("readiness", type=Path)
    parser.add_argument("--ettin", type=Path, required=True)
    args = parser.parse_args()
    cohort = json.loads(args.manifest.read_text())
    diagnostic = json.loads(args.readiness.read_text())
    readiness = {
        (row["catalog"], row["case"]): row["prefixes"]
        for row in diagnostic["trials"]
        if row["round"] == 0 and row["schema_slot_extraction"]
    }
    predict, _ = ettin_ranker(args.ettin, cohort["catalogs"], 2)
    print(
        json.dumps(
            {
                "timing_kind": "wall_clock_async_replay",
                "rounds": 5,
                "unique_scenarios": len(readiness),
                "revision_interval_ms": 20,
                "final_foreground_gap_ms": 25,
                "trials": asyncio.run(replay(cohort, readiness, predict)),
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
