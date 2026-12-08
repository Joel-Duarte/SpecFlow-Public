from specflow_lab.agent_pipecat import _compact_json_schema, _select_tool_subset


def test_compact_schema_removes_only_presentation_metadata() -> None:
    schema = {
        "$schema": "json-schema.org/draft",
        "title": "Forecast",
        "type": "object",
        "properties": {
            "city": {"title": "City", "type": "string", "description": "City name"}
        },
        "required": ["city"],
        "additionalProperties": False,
    }

    assert _compact_json_schema(schema) == {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name"}},
        "required": ["city"],
        "additionalProperties": False,
    }


def test_tool_subset_uses_unique_match_and_falls_back_when_uncertain() -> None:
    tools = [
        {"function": {"name": "weather_forecast", "description": "Get a weather forecast"}},
        {"function": {"name": "calendar_events", "description": "List calendar events"}},
    ]

    assert _select_tool_subset(tools, "What is the weather forecast in Boston?") == tools[:1]
    assert _select_tool_subset(tools, "Do something unrelated") == tools
    assert _select_tool_subset(tools, "Weather forecast and calendar events") == tools
