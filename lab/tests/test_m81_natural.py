from specflow_lab.m81_natural import prediction_metrics, speculative_outcomes


def test_canonical_reuse_counts_only_reference_operations():
    tool = "contacts.search"
    args = {"query": "Elena Costa"}
    turn = {"turn": 1, "revision": 1}
    events = [
        {"kind": "hypothesis", "mono_ns": 10, "operation": "normalized", "ready": True},
        {"kind": "dispatch", "mono_ns": 20, "operation": "normalized", "cache_key": "key",
         "execution": 1},
        {"kind": "speculative_cache_stored", "mono_ns": 30, "execution": 1,
         "expires_mono_ns": 100, "payload_json_bytes": 64},
        {"kind": "agent_call_started", "mono_ns": 50, "operation": "raw", "execution": "agent"},
        {"kind": "agent_cache_key", "mono_ns": 51, "cache_key": "key", "execution": "agent"},
        {"kind": "agent_call_finished", "mono_ns": 60, "origin": "cache_hit", "execution": "agent"},
    ]
    for event in events:
        event["turn"] = turn
    row = {"calls": [{"tool": tool, "args": args, "submitted": True}], "checkpoint_ms": [0]}
    prediction_metrics(events, [row], [{"required": [[tool, args]], "ready_chunk": 0}])
    [result] = row["prediction"]
    assert result["exact_by_revision"] == {"1": True}
    assert result["earliest_useful_dispatch_ns"] == 20
    assert speculative_outcomes(events)["unused_cache_payload_json_bytes"] == 0

    prediction_metrics(events, [row], [{"required": [[tool, {"query": "Maria Silva"}]]}])
    assert not row["prediction"]

    events[2]["expires_mono_ns"] = 40
    events[-1]["origin"] = "upstream"
    prediction_metrics(events, [row], [{"required": [[tool, args]]}])
    [result] = row["prediction"]
    assert result["earliest_useful_dispatch_ns"] is None
    assert speculative_outcomes(events)["expired_before_exact_demand"] == 1


def test_streaming_candidate_requires_one_complete_unambiguous_json_object():
    from specflow_lab.m81_natural import complete_arguments

    for raw in ('{"query":', '{"query":"Alex"}{"query":"Sam"}',
                '{"query":"Alex","query":"Sam"}', '{"limit":NaN}', '[{}]'):
        assert complete_arguments(raw) is None
    assert complete_arguments('{"query":"Alex \\"A\\" Chen"} ') == {"query": 'Alex "A" Chen'}


def test_streaming_benchmark_rejects_write_catalog(tmp_path):
    import pytest
    from specflow_lab.m81_natural import write_config

    with pytest.raises(ValueError, match="read-only"):
        write_config(tmp_path, "Stream", {"email.send"}, 350, {})


def test_verified_mock_query_allows_only_tool_specific_case_equivalence():
    from specflow_lab.m81_natural import mock_evidence_matches

    item = {"source": "contacts.search", "verified_for": {"query": "alex chen"}}
    assert mock_evidence_matches(item, "contacts.search", {"query": "Alex Chen"})
    assert not mock_evidence_matches(item, "contacts.search", {"query": "Alex"})
    assert not mock_evidence_matches(item, "contacts.get", {"query": "Alex Chen"})


def test_runtime_evidence_requires_a_complete_singleton_and_opt_in():
    from specflow_lab.sidecar_client import sufficient_runtime_evidence

    contract = {"directory.find": {"singleton": "rows", "required_fields": ["name"]}}
    item = {"source": "directory.find", "data": {"rows": [{"name": "Alex"}]}}
    assert sufficient_runtime_evidence({"complete": True, "evidence": [item]}, contract) == [item]
    assert not sufficient_runtime_evidence({"complete": False, "evidence": [item]}, contract)
    assert not sufficient_runtime_evidence({"complete": True, "evidence": [item]}, {})
    item["data"]["rows"].append({"name": "Alec"})
    assert not sufficient_runtime_evidence({"complete": True, "evidence": [item]}, contract)
