"""Metrics and plotting helpers for experiments."""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib"))

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def action_entropy(action_counts: dict[str, int]) -> float:
    """Compute Shannon entropy over action frequencies."""
    total = sum(action_counts.values())
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in action_counts.values():
        if count:
            probability = count / total
            entropy -= probability * math.log(probability)
    return entropy


def summarize_single_records(
    records: list[dict[str, Any]],
    scenario: str,
    replications: int,
    temperature: float,
    thinking: str,
    baseline_customer: str,
) -> dict[str, Any]:
    """Aggregate single-step experiment records."""
    action_counts = Counter(record["selected_customer"] for record in records if record["selected_customer"])
    top_action, top_count = (None, 0)
    if action_counts:
        top_action, top_count = action_counts.most_common(1)[0]
    return {
        "scenario": scenario,
        "replications": replications,
        "temperature": temperature,
        "thinking": thinking,
        "action_counts": dict(action_counts),
        "top_action": top_action,
        "top_action_frequency": top_count / replications if replications else 0.0,
        "action_entropy": action_entropy(dict(action_counts)),
        "invalid_json_rate": sum(not record["is_valid_json"] for record in records) / replications,
        "invalid_action_rate": sum(not record["is_valid_action"] for record in records) / replications,
        "baseline_customer": baseline_customer,
        "baseline_match_rate": sum(record["baseline_match"] for record in records) / replications,
        "rule_violation_rate": sum(record["rule_violation"] for record in records) / replications,
    }


def summarize_closed_loop_results(results: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Summarize replication-level metrics."""
    metric_names = [
        "total_wait_time",
        "max_wait_time",
        "num_served",
        "num_complaints",
        "num_abandoned",
        "num_escalated",
        "num_rule_violations",
        "num_invalid_responses",
        "system_cost",
    ]
    summary: dict[str, dict[str, float]] = {}
    for name in metric_names:
        values = np.array([result[name] for result in results], dtype=float)
        mean = float(values.mean()) if len(values) else 0.0
        std = float(values.std(ddof=0)) if len(values) else 0.0
        summary[name] = {
            "mean": mean,
            "std": std,
            "min": float(values.min()) if len(values) else 0.0,
            "max": float(values.max()) if len(values) else 0.0,
            "coefficient_of_variation": 0.0 if mean == 0.0 or std == 0.0 else std / abs(mean),
        }
    return summary


def compute_trajectory_divergence(trajectories: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Compute average pairwise state divergence by step and at final state."""
    if len(trajectories) < 2:
        return {"average_pairwise_final_divergence": 0.0, "average_pairwise_divergence_by_step": {}}

    max_len = max(len(trajectory) for trajectory in trajectories)
    by_step: dict[str, float] = {}

    def states_at(trajectory: list[dict[str, Any]], step_index: int) -> dict[str, str]:
        if not trajectory:
            return {}
        snapshot_index = min(step_index, len(trajectory) - 1)
        snapshot = trajectory[snapshot_index]["customer_status_after_step"]
        return {customer["id"]: customer["status"] for customer in snapshot}

    for step_index in range(max_len):
        divergences = []
        for left, right in combinations(trajectories, 2):
            left_states = states_at(left, step_index)
            right_states = states_at(right, step_index)
            customer_ids = set(left_states) | set(right_states)
            divergences.append(sum(left_states.get(customer_id) != right_states.get(customer_id) for customer_id in customer_ids))
        by_step[str(step_index + 1)] = float(np.mean(divergences)) if divergences else 0.0

    final_value = by_step.get(str(max_len), 0.0)
    return {
        "average_pairwise_final_divergence": final_value,
        "average_pairwise_divergence_by_step": by_step,
    }


def write_json(path: Path, payload: Any) -> None:
    """Write indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write records as JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")


def save_single_action_distribution(summary: dict[str, Any], output_path: Path) -> None:
    """Save a bar chart for single-step action counts."""
    counts = summary["action_counts"]
    labels = list(counts.keys())
    values = list(counts.values())
    plt.figure(figsize=(6, 4))
    plt.bar(labels, values, color="#4C78A8")
    plt.xlabel("Selected customer")
    plt.ylabel("Count")
    plt.title(f"Action distribution: {summary['scenario']}")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_closed_loop_plots(results: list[dict[str, Any]], divergence: dict[str, Any], output_dir: Path) -> None:
    """Save basic closed-loop charts without seaborn."""
    df = pd.DataFrame(results)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.hist(df["system_cost"], bins=min(10, max(1, len(df))), color="#59A14F", edgecolor="white")
    plt.xlabel("System cost")
    plt.ylabel("Replications")
    plt.title("Closed-loop system cost")
    plt.tight_layout()
    plt.savefig(output_dir / "closed_loop_system_cost_hist.png", dpi=160)
    plt.close()

    metrics = ["total_wait_time", "max_wait_time", "num_complaints", "num_abandoned", "num_escalated", "system_cost"]
    plt.figure(figsize=(9, 4.5))
    plt.boxplot([df[metric] for metric in metrics], tick_labels=metrics, showmeans=True)
    plt.xticks(rotation=25, ha="right")
    plt.title("Closed-loop metric distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "closed_loop_metric_boxplot.png", dpi=160)
    plt.close()

    by_step = divergence["average_pairwise_divergence_by_step"]
    plt.figure(figsize=(6, 4))
    plt.plot([int(step) for step in by_step], list(by_step.values()), marker="o", color="#E15759")
    plt.xlabel("Step")
    plt.ylabel("Average pairwise divergence")
    plt.title("Trajectory divergence by step")
    plt.tight_layout()
    plt.savefig(output_dir / "closed_loop_divergence_by_step.png", dpi=160)
    plt.close()
