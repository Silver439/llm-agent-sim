"""Pydantic schemas used by the simulation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


CustomerStatus = Literal["waiting", "served", "complained", "abandoned", "escalated"]


class Customer(BaseModel):
    id: str
    arrival_order: int
    need: str
    urgency: int = Field(ge=1, le=3)
    initial_wait: int = Field(ge=0)
    wait_time: int = Field(ge=0)
    patience: int = Field(ge=1, le=3)
    emotion: int = Field(ge=1, le=3)
    status: CustomerStatus


class DispatcherDecision(BaseModel):
    serve_customer: str
    reason: str
    rule_used: str
    need_escalation: bool
    confidence: float = Field(ge=0.0, le=1.0)


class SimulationStepLog(BaseModel):
    replication_id: int
    step: int
    queue_snapshot: list[dict[str, Any]]
    llm_raw_output: str
    parsed_decision: dict[str, Any] | None
    selected_customer: str | None
    baseline_customer: str
    is_valid_json: bool
    is_valid_action: bool
    baseline_match: bool
    rule_violation: bool
    fallback_used: bool
    customer_status_after_step: list[dict[str, Any]]


class SimulationResult(BaseModel):
    replication_id: int
    total_wait_time: int
    max_wait_time: int
    num_served: int
    num_complaints: int
    num_abandoned: int
    num_escalated: int
    num_rule_violations: int
    num_invalid_responses: int
    system_cost: float
    trajectory: list[dict[str, Any]]


def model_to_dict(model: BaseModel) -> dict[str, Any]:
    """Return a plain dict for a pydantic model."""
    return model.model_dump()

