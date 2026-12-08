import asyncio
from time import perf_counter_ns

from specflow_lab.m8_async import PredictionLane, Request


def pending_request(session, revision, deadline=None):
    return Request(
        session,
        revision,
        "catalog",
        f"prefix {revision}",
        deadline or perf_counter_ns() + 5_000_000_000,
    )


async def test_current_revision_and_shared_capacity_fence_async_ranker():
    started = asyncio.Event()
    finish = asyncio.Event()

    class Ranker:
        async def predict(self, catalog, prefix):
            started.set()
            await finish.wait()
            return {"read": 1.0}

    lane = PredictionLane(Ranker(), predicted_cost_ms=1)
    first = pending_request("first", 1)
    assert lane.offer(first, use_budget=False) == "launched"
    await started.wait()
    assert lane.offer(first, use_budget=False) == "coalesced"
    assert lane.offer(pending_request("second", 1), use_budget=False) == "busy"
    assert lane.offer(pending_request("first", 2), use_budget=False) == "busy"
    assert lane.offer(first, use_budget=False) == "stale_offer"
    finish.set()
    await lane.drain()
    assert lane.events[0]["status"] == "obsolete"
    assert lane.events[0]["top_tool"] is None
    assert lane.offer(pending_request("second", 2), use_budget=False) == "launched"
    await lane.drain()
    assert lane.events[1]["status"] == "ready"
    assert lane.events[1]["top_tool"] == "read"


async def test_async_budget_and_failure_do_not_publish_predictions():
    class Ranker:
        async def predict(self, catalog, prefix):
            raise RuntimeError("model unavailable")

    lane = PredictionLane(Ranker(), predicted_cost_ms=10)
    assert (
        lane.offer(pending_request("first", 1), use_budget=True, nano_ready=True)
        == "nano_ready"
    )
    overdue = pending_request("first", 2, deadline=perf_counter_ns() - 1)
    assert lane.offer(overdue, use_budget=True) == "insufficient_headroom"
    assert lane.offer(overdue, use_budget=False) == "launched"
    await lane.drain()
    assert lane.events[-1]["status"] == "missed_deadline"
    assert lane.offer(pending_request("first", 3), use_budget=True) == "launched"
    await lane.drain()
    assert lane.events[-1]["status"] == "RuntimeError"
    assert lane.events[-1]["top_tool"] is None
