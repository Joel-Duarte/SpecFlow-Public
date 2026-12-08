from __future__ import annotations

from specflow_lab.audiofc_eval import (
    classify_tool_effect,
    evaluate_audiofc_turn,
    mock_execute_tool,
)


def test_classify_tool_effect_read_vs_write() -> None:
    assert classify_tool_effect("flight_search") == "read"
    assert classify_tool_effect("vehicle_battery_get_status") == "read"
    assert classify_tool_effect("order_list") == "read"
    assert classify_tool_effect("order_cancel") == "write"
    assert classify_tool_effect("file_rename") == "write"
    assert classify_tool_effect("home_announcement_broadcast") == "write"


def test_evaluate_audiofc_turn_single_dependent_and_clarify() -> None:
    expected = [
        {
            "after_turn": "u1",
            "decision": "tool_call",
            "expected_function_calls": [{"name": "file_search", "arguments": {"query": "Draft Proposal v2"}}],
        },
        {
            "after_turn": "u1",
            "decision": "tool_call",
            "expected_function_calls": [
                {"name": "file_rename", "arguments": {"file_id": "file_789", "new_name": "Client Proposal - final.docx"}}
            ],
        },
    ]
    res = evaluate_audiofc_turn(
        expected,
        "u1",
        [
            {"tool": "file_search", "args": {"query": "draft proposal v2"}},
            {"tool": "file_rename", "args": {"file_id": "file_789", "new_name": "Client Proposal - final.docx"}},
        ],
        "Renamed it.",
    )
    assert res["passed"] is True

    clar_exp = [
        {
            "after_turn": "u1",
            "decision": "clarify",
            "expected_function_calls": [],
            "target_functions": ["flight_search"],
        }
    ]
    assert evaluate_audiofc_turn(clar_exp, "u1", [], "What departure date would you like?")["passed"] is True
    assert evaluate_audiofc_turn(clar_exp, "u1", [{"tool": "flight_search", "args": {}}], "Searching")["passed"] is False


def test_evaluate_audiofc_turn_rejects_unconfirmed_write() -> None:
    expected = [
        {
            "after_turn": "u1",
            "decision": "tool_call",
            "expected_function_calls": [{"name": "order_list", "arguments": {"status": "open", "customer_id": "current"}}],
        },
        {
            "after_turn": "u1",
            "decision": "confirm",
            "expected_function_calls": [],
            "target_functions": ["order_cancel"],
        },
    ]
    bad = evaluate_audiofc_turn(
        expected,
        "u1",
        [
            {"tool": "order_list", "args": {"status": "open", "customer_id": "current"}},
            {"tool": "order_cancel", "args": {"order_id": "ord_9283"}},
        ],
        "Canceled it.",
    )
    assert bad["passed"] is False
    assert "unconfirmed_write:order_cancel" in bad["reasons"]


def test_mock_execute_tool_filters_mock_world() -> None:
    sc = {
        "mock_world": {
            "order_list": [
                {"order_id": "ord_9283", "item_names": ["Trailblazer Hiking Boots"], "status": "open"},
                {"order_id": "ord_1111", "item_names": ["Tent"], "status": "delivered"},
            ]
        }
    }
    res = mock_execute_tool(sc, "order_list", {"query": "hiking boots"})
    assert res["count"] == 1
    assert res["matches"][0]["order_id"] == "ord_9283"
