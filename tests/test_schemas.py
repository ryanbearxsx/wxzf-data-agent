"""Unit tests for unified Pydantic v2 contracts and SSE wire formatting."""

import json

import pytest
from pydantic import ValidationError

from wxpay_data_agent.schemas import (
    IntentType,
    MetricType,
    RunControlledSqlInput,
    SpawnParallelSubagentsInput,
    SseEvent,
    SseEventType,
    SubTaskHypothesis,
    UserRole,
)


def test_sse_wire_format():
    evt = SseEvent(
        event=SseEventType.ROUTING,
        run_id="run_001",
        step_index=1,
        payload={"intent": IntentType.I3_ROOT_CAUSE_ANALYSIS.value},
    )
    wire = evt.to_sse_wire()
    assert wire.startswith("event: routing\ndata: ")
    assert wire.endswith("\n\n")
    data_line = wire.split("\n")[1].removeprefix("data: ")
    parsed = json.loads(data_line)
    assert parsed["run_id"] == "run_001"
    assert parsed["payload"]["intent"] == "I3"


def test_subagent_max_branches_enforced():
    hypotheses = [
        SubTaskHypothesis(branch_id=f"b{i}", hypothesis=f"check dim {i}")
        for i in range(4)
    ]
    with pytest.raises(ValidationError):
        SpawnParallelSubagentsInput(hypotheses=hypotheses)


def test_controlled_sql_requires_non_empty_sql():
    with pytest.raises(ValidationError):
        RunControlledSqlInput(sql="")


def test_enums_match_spec():
    assert {r.value for r in UserRole} == {"analyst", "analyst_huanan", "engineer"}
    assert {m.value for m in MetricType} == {"additive", "ratio"}
