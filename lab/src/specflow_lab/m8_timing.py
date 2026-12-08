from __future__ import annotations

import argparse
import json
from pathlib import Path

POLICIES = (
    "nano",
    "nano_jit",
    "always",
    "selective",
    "deadline_aware",
    "deadline_aware_jit",
)
SERVICE_MS = 80
TTL_MS = 120
DISPATCH_MARGIN_MS = 15


def same_args(left, right) -> bool:
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def model_candidate(model_row, ready, scenario):
    if "operation" in model_row:
        operation = model_row["operation"]
        if operation is None or not operation["schema_valid"]:
            return None
        return operation["tool"] == scenario["tool"] and same_args(
            operation["args"], scenario["args"]
        )
    ranking = model_row["ranking"]
    if not ranking or ranking[0] == "NO_TOOL":
        return None
    ready_tools = ready["ready_tools"]
    for tool in ranking:
        if tool in ready_tools:
            return ready_tools.index(tool) + 1 == ready["exact_ready_rank"]
    return None


def replay_case(scenario, nano, model, gap_ms, overhead_ms, policy, p95_ms):
    demand_ms = nano[-1]["observed_ms"] + gap_ms
    inflight_until = 0.0
    launches = obsolete = blocked = 0
    inference_ms = 0.0
    predictions = []
    use_jit = policy.endswith("_jit")

    def admit(available_ms, exact, source, deadline):
        dispatch_ms = available_ms
        if use_jit and available_ms + SERVICE_MS + TTL_MS <= demand_ms:
            dispatch_ms = max(available_ms, demand_ms - SERVICE_MS - DISPATCH_MARGIN_MS)
        if dispatch_ms < deadline:
            predictions.append((dispatch_ms, exact, source))

    for index, (ready, model_row) in enumerate(zip(nano, model, strict=True)):
        at = ready["observed_ms"]
        prediction_deadline = min(
            demand_ms, nano[index + 1]["observed_ms"] if index < 3 else demand_ms
        )
        nano_ready = ready["selection"] == "select"
        if nano_ready:
            admit(
                at + ready["generation_ns"] / 1e6,
                ready["selected_exact"],
                "nano",
                prediction_deadline,
            )
        if policy.startswith("nano") or (policy != "always" and nano_ready):
            continue
        if at < inflight_until or (
            policy.startswith("deadline_aware")
            and p95_ms + overhead_ms + DISPATCH_MARGIN_MS > prediction_deadline - at
        ):
            blocked += 1
            continue
        launches += 1
        inference_ms += model_row["request_ms"]
        inflight_until = at + model_row["request_ms"] + overhead_ms
        if inflight_until >= prediction_deadline:
            obsolete += 1
            continue
        candidate = model_candidate(model_row, ready, scenario)
        if candidate is not None:
            admit(inflight_until, candidate, "model", prediction_deadline)

    launch = min(predictions, default=None)
    result = {
        "attempts": launches,
        "obsolete": obsolete,
        "budget_rejections": blocked,
        "inference_wall_ms": inference_ms,
        "dispatches": 0,
        "wasted": 0,
        "expired": 0,
        "covered": 0,
        "joined": 0,
        "hidden_ms": 0.0,
        "speculative_source": None,
    }
    if launch is None or launch[0] >= demand_ms:
        return result
    dispatch, exact, source = launch
    finished = dispatch + SERVICE_MS
    result["dispatches"] = 1
    result["speculative_source"] = source
    if not exact:
        result["wasted"] = 1
    elif finished + TTL_MS <= demand_ms:
        result["expired"] = 1
        result["wasted"] = 1
    else:
        result["covered"] = 1
        result["joined"] = int(finished > demand_ms)
        result["hidden_ms"] = min(SERVICE_MS, demand_ms - dispatch)
    return result


def timing_profiles(cohort, readiness, model_report):
    model = {
        (row["catalog"], row["case"], row["prefix"]): row
        for row in model_report["trials"]
        if row["round"] == 0
    }
    times = sorted(row["request_ms"] for row in model_report["trials"])
    p95 = times[round((len(times) - 1) * 0.95)]
    rows = []
    for gap_ms in (25, 100, 350):
        for overhead_ms in (0, 100, 250):
            for policy in POLICIES:
                for case in readiness:
                    if case["round"] != 0 or not case["schema_slot_extraction"]:
                        continue
                    name, case_id = case["catalog"], case["case"]
                    truth = next(
                        row for row in cohort["scenarios"][name] if row["id"] == case_id
                    )
                    steps = [model[(name, case_id, i)] for i in range(1, 5)]
                    result = replay_case(
                        truth, case["prefixes"], steps, gap_ms, overhead_ms, policy, p95
                    )
                    rows.append(
                        {
                            "catalog": name,
                            "case": case_id,
                            "policy": policy,
                            "gap_ms": gap_ms,
                            "additive_transport_ms": overhead_ms,
                            **result,
                        }
                    )
    return rows


def time_fenced_upper_bounds(cohort):
    rows = []
    times = cohort["prefix_observed_ms"]
    for name, scenarios in cohort["scenarios"].items():
        for case in scenarios:
            if case["tool"] is None:
                continue
            for gap_ms in (25, 100, 350):
                demand = times[-1] + gap_ms
                for label, ready in [
                    ("causal_oracle", times[case["earliest_oracle_prefix"] - 1]),
                    ("noncausal_upper_bound", times[0]),
                ]:
                    dispatch = max(ready, demand - SERVICE_MS - DISPATCH_MARGIN_MS)
                    rows.append(
                        {
                            "catalog": name,
                            "case": case["id"],
                            "gap_ms": gap_ms,
                            "policy": label,
                            "ready_ms": ready,
                            "dispatch_ms": dispatch,
                            "hidden_ms": min(SERVICE_MS, demand - dispatch),
                        }
                    )
    return rows


def dispatch_profiles():
    scenarios = [
        ("short_headroom", 25, 30, 40, 45, 40, 120),
        ("short_ttl", 350, 350, 40, 45, 40, 120),
        ("long_ttl", 350, 350, 40, 45, 40, 700),
        ("unexpectedly_early", 25, 350, 40, 45, 40, 120),
        ("slow_service", 500, 500, 400, 460, 470, 120),
        ("local_read", 25, 30, 0.1, 0.15, 0.1, 120),
        ("seconds_of_lead", 2200, 2100, 80, 120, 115, 250),
    ]
    rows = []
    for name, demand, forecast, p50, p95, duration, ttl in scenarios:
        margin = 15 + min(p95 - p50, ttl / 2)
        adaptive = max(0, forecast - p95 - margin) if forecast >= p50 + ttl else 0
        for policy, due in [
            ("immediate", 0),
            ("fixed_delay", 250),
            ("freshness_aware", adaptive),
        ]:
            execution_allowed = due < demand
            expired = execution_allowed and due + duration + ttl <= demand
            covered = execution_allowed and not expired
            rows.append(
                {
                    "case": name,
                    "policy": policy,
                    "demand_ms": demand,
                    "forecast_ms": forecast,
                    "service_p50_ms": p50,
                    "service_p95_ms": p95,
                    "service_ms": duration,
                    "ttl_ms": ttl,
                    "planned_dispatch_ms": due,
                    "speculative_launch": execution_allowed,
                    "expired": expired,
                    "foreground_wait_ms": max(0, due + duration - demand)
                    if covered
                    else duration,
                    "upstream_calls": 1 + int(expired),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Simulate deadline-aware System 1 invocation using local measurements"
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("readiness", type=Path)
    parser.add_argument("model_report", type=Path)
    args = parser.parse_args()
    cohort = json.loads(args.manifest.read_text())
    readiness = json.loads(args.readiness.read_text())["trials"]
    models = json.loads(args.model_report.read_text())
    print(
        json.dumps(
            {
                "timing_kind": "simulation",
                "assumptions": {
                    "service_ms": SERVICE_MS,
                    "ttl_ms": TTL_MS,
                    "dispatch_margin_ms": DISPATCH_MARGIN_MS,
                    "jit_demand_forecast": "exact synthetic generation gap; timing upper-bound assumption",
                    "max_speculative_operations_per_case": 1,
                    "transport_profiles_ms": [0, 100, 250],
                    "one_inference_at_a_time_per_case": True,
                },
                "dispatch_comparators": dispatch_profiles(),
                "oracle_bounds": time_fenced_upper_bounds(cohort),
                "trials": {
                    name: timing_profiles(cohort, readiness, run)
                    for name, run in models["profiles"].items()
                },
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
