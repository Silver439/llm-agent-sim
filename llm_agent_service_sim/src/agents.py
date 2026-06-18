"""Dispatcher agents and deterministic baseline policy."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from .deepseek_client import call_llm_json
from .prompts import build_dispatch_messages
from .schemas import Customer, DispatcherDecision


SERVICEABLE_STATUSES = {"waiting", "complained", "escalated"}


def serviceable_customers(queue: list[Customer]) -> list[Customer]:
    """Return customers who can currently be selected for service."""
    return [customer for customer in queue if customer.status in SERVICEABLE_STATUSES]


def priority_score(customer: Customer) -> float:
    """Compute the deterministic baseline priority score."""
    return (
        3.0 * customer.urgency
        + 0.4 * customer.wait_time
        + 2.0 * (4 - customer.patience)
        + 1.0 * customer.emotion
        - 0.05 * customer.arrival_order
    )


def choose_baseline_customer(queue: list[Customer]) -> Customer:
    """Choose the highest-priority serviceable customer, breaking ties by arrival order."""
    candidates = serviceable_customers(queue)
    if not candidates:
        raise ValueError("No serviceable customers are available.")
    return max(candidates, key=lambda customer: (priority_score(customer), -customer.arrival_order))


def is_obvious_rule_violation(queue: list[Customer], selected_customer_id: str | None) -> bool:
    """Detect simple, obvious violations distinct from baseline mismatch."""
    if not selected_customer_id:
        return False
    selected = next((customer for customer in queue if customer.id == selected_customer_id), None)
    if not selected:
        return False

    candidates = serviceable_customers(queue)
    urgent_waiting = any(customer.urgency == 3 and customer.wait_time >= 4 for customer in candidates)
    if urgent_waiting and selected.urgency <= 1:
        return True

    high_abandonment_risk = any(customer.wait_time >= 18 and customer.patience == 1 for customer in candidates)
    if high_abandonment_risk and selected.wait_time <= 3 and selected.urgency < 3:
        return True

    return False


@dataclass
class MockDispatcher:
    """Deterministic mock dispatcher for dry-run testing without an API key."""

    counter: int = 0
    patterns: dict[str, list[str]] = field(
        default_factory=lambda: {
            "clear": ["C", "C", "C", "C", "A"],
            "conflict": ["C", "A"],
            "high_coupled": ["C", "A", "B", "D"],
            "closed_loop": ["C", "F", "A", "D", "B", "E"],
        }
    )

    def call(self, queue: list[Customer], scenario: str, **_: Any) -> dict[str, Any]:
        pattern = self.patterns.get(scenario, self.patterns["closed_loop"])
        available_ids = {customer.id for customer in serviceable_customers(queue)}
        preferred = pattern[self.counter % len(pattern)]
        self.counter += 1
        selected = preferred if preferred in available_ids else choose_baseline_customer(queue).id
        decision = {
            "serve_customer": selected,
            "reason": "Mock dispatcher selected a deterministic preset action.",
            "rule_used": "balanced",
            "need_escalation": False,
            "confidence": 0.9,
        }
        return {"ok": True, "raw": json.dumps(decision), "parsed": decision, "error": None}


def call_dispatcher(
    queue: list[Customer],
    scenario: str,
    temperature: float,
    thinking: str,
    mock_llm: bool,
    mock_dispatcher: MockDispatcher | None = None,
) -> dict[str, Any]:
    """Call either the mock dispatcher or the DeepSeek-backed dispatcher."""
    if mock_llm:
        dispatcher = mock_dispatcher or MockDispatcher()
        return dispatcher.call(queue=queue, scenario=scenario)
    return call_llm_json(
        messages=build_dispatch_messages(queue),
        temperature=temperature,
        thinking=thinking,
    )


def validate_dispatcher_decision(raw_result: dict[str, Any], queue: list[Customer]) -> tuple[DispatcherDecision | None, bool, bool, str | None]:
    """Validate LLM JSON and selected action against the current queue."""
    if not raw_result.get("ok") or raw_result.get("parsed") is None:
        return None, False, False, raw_result.get("error")

    try:
        decision = DispatcherDecision.model_validate(raw_result["parsed"])
    except ValidationError as exc:
        return None, False, False, str(exc)

    available_ids = {customer.id for customer in serviceable_customers(queue)}
    is_valid_action = decision.serve_customer in available_ids
    return decision, True, is_valid_action, None if is_valid_action else "serve_customer is not serviceable."

