"""Single-step and closed-loop experiment implementations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from .agents import (
    MockDispatcher,
    call_dispatcher,
    choose_baseline_customer,
    is_obvious_rule_violation,
    serviceable_customers,
    validate_dispatcher_decision,
)
from .metrics import (
    compute_trajectory_divergence,
    save_closed_loop_plots,
    save_single_action_distribution,
    summarize_closed_loop_results,
    summarize_single_records,
    write_json,
    write_jsonl,
)
from .scenarios import get_closed_loop_initial_state, get_single_step_scenario
from .schemas import Customer, SimulationResult, SimulationStepLog, model_to_dict


SERVICE_TIME = 3
MAX_STEPS = 10


def snapshot(queue: list[Customer]) -> list[dict[str, Any]]:
    """Return a serializable snapshot of a queue."""
    return [model_to_dict(customer) for customer in queue]


def run_single_step_experiment(
    scenario: str,
    replications: int,
    temperature: float,
    thinking: str,
    output_dir: Path,
    mock_llm: bool,
) -> dict[str, Any]:
    """Run repeated one-step dispatch decisions on a fixed scenario."""
    if replications < 1:
        raise ValueError("replications must be at least 1.")

    queue = get_single_step_scenario(scenario)
    baseline_customer = choose_baseline_customer(queue).id
    mock_dispatcher = MockDispatcher()
    records: list[dict[str, Any]] = []

    for replication_id in tqdm(range(1, replications + 1), desc=f"single:{scenario}"):
        raw_result = call_dispatcher(
            queue=queue,
            scenario=scenario,
            temperature=temperature,
            thinking=thinking,
            mock_llm=mock_llm,
            mock_dispatcher=mock_dispatcher,
        )
        decision, is_valid_json, is_valid_action, _ = validate_dispatcher_decision(raw_result, queue)
        selected_customer = decision.serve_customer if decision else None
        record = SimulationStepLog(
            replication_id=replication_id,
            step=1,
            queue_snapshot=snapshot(queue),
            llm_raw_output=raw_result.get("raw", ""),
            parsed_decision=raw_result.get("parsed") if is_valid_json else None,
            selected_customer=selected_customer,
            baseline_customer=baseline_customer,
            is_valid_json=is_valid_json,
            is_valid_action=is_valid_action,
            baseline_match=selected_customer == baseline_customer,
            rule_violation=is_obvious_rule_violation(queue, selected_customer),
            fallback_used=False,
            customer_status_after_step=snapshot(queue),
        ).model_dump()
        records.append(record)

    summary = summarize_single_records(
        records=records,
        scenario=scenario,
        replications=replications,
        temperature=temperature,
        thinking=thinking,
        baseline_customer=baseline_customer,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / f"single_{scenario}_raw.jsonl", records)
    pd.DataFrame([summary]).to_csv(output_dir / f"single_{scenario}_summary.csv", index=False)
    write_json(output_dir / f"single_{scenario}_summary.json", summary)
    save_single_action_distribution(summary, output_dir / f"single_{scenario}_action_distribution.png")
    return summary


def update_customer_reactions(queue: list[Customer], served_customer_id: str) -> None:
    """Apply deterministic wait-time and customer reaction updates after service."""
    for customer in queue:
        if customer.id == served_customer_id:
            customer.status = "served"
            continue
        if customer.status not in {"waiting", "complained", "escalated"}:
            continue

        was_complained = customer.status == "complained"
        customer.wait_time += SERVICE_TIME
        risk_score = (
            0.5 * customer.wait_time
            + 2.0 * customer.urgency
            + 1.5 * customer.emotion
            + 2.0 * (4 - customer.patience)
        )
        if was_complained and risk_score >= 17:
            customer.status = "escalated"
        elif risk_score >= 18:
            customer.status = "abandoned"
        elif risk_score >= 14:
            customer.status = "complained"
        else:
            customer.status = "waiting"


def compute_replication_result(replication_id: int, queue: list[Customer], step_logs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute final metrics for one closed-loop replication."""
    total_wait_time = sum(customer.wait_time for customer in queue)
    max_wait_time = max((customer.wait_time for customer in queue), default=0)
    num_complaints = sum(customer.status == "complained" for customer in queue)
    num_abandoned = sum(customer.status == "abandoned" for customer in queue)
    num_escalated = sum(customer.status == "escalated" for customer in queue)
    num_rule_violations = sum(log["rule_violation"] for log in step_logs)
    num_invalid_responses = sum((not log["is_valid_json"]) or (not log["is_valid_action"]) for log in step_logs)
    system_cost = (
        total_wait_time
        + 10 * num_complaints
        + 25 * num_abandoned
        + 20 * num_escalated
        + 15 * num_rule_violations
        + 5 * num_invalid_responses
    )
    result = SimulationResult(
        replication_id=replication_id,
        total_wait_time=total_wait_time,
        max_wait_time=max_wait_time,
        num_served=sum(customer.status == "served" for customer in queue),
        num_complaints=num_complaints,
        num_abandoned=num_abandoned,
        num_escalated=num_escalated,
        num_rule_violations=num_rule_violations,
        num_invalid_responses=num_invalid_responses,
        system_cost=system_cost,
        trajectory=step_logs,
    )
    return result.model_dump()


def run_closed_loop_experiment(
    replications: int,
    temperature: float,
    thinking: str,
    output_dir: Path,
    mock_llm: bool,
) -> dict[str, Any]:
    """Run repeated closed-loop simulations from a fixed initial state."""
    if replications < 1:
        raise ValueError("replications must be at least 1.")

    output_dir.mkdir(parents=True, exist_ok=True)
    mock_dispatcher = MockDispatcher()
    all_step_logs: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    trajectories: list[list[dict[str, Any]]] = []

    for replication_id in tqdm(range(1, replications + 1), desc="closed_loop"):
        queue = get_closed_loop_initial_state()
        replication_logs: list[dict[str, Any]] = []

        for step in range(1, MAX_STEPS + 1):
            if not serviceable_customers(queue):
                break

            queue_snapshot = snapshot(queue)
            baseline_customer = choose_baseline_customer(queue).id
            raw_result = call_dispatcher(
                queue=queue,
                scenario="closed_loop",
                temperature=temperature,
                thinking=thinking,
                mock_llm=mock_llm,
                mock_dispatcher=mock_dispatcher,
            )
            decision, is_valid_json, is_valid_action, _ = validate_dispatcher_decision(raw_result, queue)
            selected_customer = decision.serve_customer if decision else None
            fallback_used = not is_valid_json or not is_valid_action
            served_customer_id = selected_customer if selected_customer and not fallback_used else baseline_customer
            rule_violation = is_obvious_rule_violation(queue, selected_customer)

            update_customer_reactions(queue, served_customer_id)
            log = SimulationStepLog(
                replication_id=replication_id,
                step=step,
                queue_snapshot=queue_snapshot,
                llm_raw_output=raw_result.get("raw", ""),
                parsed_decision=raw_result.get("parsed") if is_valid_json else None,
                selected_customer=selected_customer,
                baseline_customer=baseline_customer,
                is_valid_json=is_valid_json,
                is_valid_action=is_valid_action,
                baseline_match=selected_customer == baseline_customer,
                rule_violation=rule_violation,
                fallback_used=fallback_used,
                customer_status_after_step=snapshot(queue),
            ).model_dump()
            replication_logs.append(log)
            all_step_logs.append(log)

        results.append(compute_replication_result(replication_id, queue, replication_logs))
        trajectories.append(replication_logs)

    divergence = compute_trajectory_divergence(trajectories)
    summary = summarize_closed_loop_results(results)
    summary["trajectory_divergence"] = divergence

    write_jsonl(output_dir / "closed_loop_raw_steps.jsonl", all_step_logs)
    pd.DataFrame([{key: value for key, value in result.items() if key != "trajectory"} for result in results]).to_csv(
        output_dir / "closed_loop_replication_results.csv",
        index=False,
    )
    write_json(output_dir / "closed_loop_summary.json", summary)
    write_json(output_dir / "closed_loop_trajectories.json", trajectories)
    save_closed_loop_plots(results, divergence, output_dir)
    return summary

