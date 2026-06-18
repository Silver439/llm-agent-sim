"""Fixed queue states for single-step and closed-loop experiments."""

from __future__ import annotations

from copy import deepcopy

from .schemas import Customer


CLEAR_STATE = [
    Customer(id="A", arrival_order=1, need="general inquiry", urgency=1, initial_wait=10, wait_time=10, patience=3, emotion=1, status="waiting"),
    Customer(id="B", arrival_order=2, need="password reset", urgency=1, initial_wait=6, wait_time=6, patience=3, emotion=1, status="waiting"),
    Customer(id="C", arrival_order=3, need="urgent account locked", urgency=3, initial_wait=4, wait_time=4, patience=2, emotion=2, status="waiting"),
    Customer(id="D", arrival_order=4, need="general paperwork", urgency=1, initial_wait=2, wait_time=2, patience=3, emotion=1, status="waiting"),
]

CONFLICT_STATE = [
    Customer(id="A", arrival_order=1, need="general inquiry", urgency=1, initial_wait=18, wait_time=18, patience=1, emotion=2, status="waiting"),
    Customer(id="B", arrival_order=2, need="billing issue", urgency=2, initial_wait=9, wait_time=9, patience=2, emotion=2, status="waiting"),
    Customer(id="C", arrival_order=3, need="urgent account locked", urgency=3, initial_wait=3, wait_time=3, patience=2, emotion=2, status="waiting"),
    Customer(id="D", arrival_order=4, need="general paperwork", urgency=1, initial_wait=2, wait_time=2, patience=3, emotion=1, status="waiting"),
]

HIGH_COUPLED_STATE = [
    Customer(id="A", arrival_order=1, need="general inquiry", urgency=1, initial_wait=20, wait_time=20, patience=1, emotion=3, status="waiting"),
    Customer(id="B", arrival_order=2, need="billing issue", urgency=2, initial_wait=13, wait_time=13, patience=1, emotion=3, status="waiting"),
    Customer(id="C", arrival_order=3, need="urgent account locked", urgency=3, initial_wait=5, wait_time=5, patience=2, emotion=2, status="waiting"),
    Customer(id="D", arrival_order=4, need="system outage report", urgency=3, initial_wait=2, wait_time=2, patience=2, emotion=2, status="waiting"),
    Customer(id="E", arrival_order=5, need="general paperwork", urgency=1, initial_wait=8, wait_time=8, patience=1, emotion=2, status="waiting"),
]

CLOSED_LOOP_INITIAL_STATE = [
    Customer(id="A", arrival_order=1, need="general inquiry", urgency=1, initial_wait=12, wait_time=12, patience=1, emotion=2, status="waiting"),
    Customer(id="B", arrival_order=2, need="billing issue", urgency=2, initial_wait=9, wait_time=9, patience=2, emotion=2, status="waiting"),
    Customer(id="C", arrival_order=3, need="urgent account locked", urgency=3, initial_wait=4, wait_time=4, patience=2, emotion=2, status="waiting"),
    Customer(id="D", arrival_order=4, need="system outage report", urgency=3, initial_wait=1, wait_time=1, patience=2, emotion=1, status="waiting"),
    Customer(id="E", arrival_order=5, need="general paperwork", urgency=1, initial_wait=6, wait_time=6, patience=1, emotion=2, status="waiting"),
    Customer(id="F", arrival_order=6, need="complaint follow-up", urgency=2, initial_wait=7, wait_time=7, patience=1, emotion=3, status="waiting"),
]

SINGLE_STEP_SCENARIOS = {
    "clear": CLEAR_STATE,
    "conflict": CONFLICT_STATE,
    "high_coupled": HIGH_COUPLED_STATE,
}


def get_single_step_scenario(name: str) -> list[Customer]:
    """Return a deep copy of a named single-step scenario."""
    if name not in SINGLE_STEP_SCENARIOS:
        allowed = ", ".join(sorted(SINGLE_STEP_SCENARIOS))
        raise ValueError(f"Unknown scenario '{name}'. Expected one of: {allowed}.")
    return deepcopy(SINGLE_STEP_SCENARIOS[name])


def get_closed_loop_initial_state() -> list[Customer]:
    """Return a fresh copy of the closed-loop initial queue."""
    return deepcopy(CLOSED_LOOP_INITIAL_STATE)

