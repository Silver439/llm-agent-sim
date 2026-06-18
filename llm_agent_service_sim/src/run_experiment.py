"""Command-line entry point for running dispatch instability experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .config import DEFAULT_OUTPUT_DIR, MissingApiKeyError, validate_thinking_mode
from .scenarios import SINGLE_STEP_SCENARIOS
from .simulation import run_closed_loop_experiment, run_single_step_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLM-agent service dispatch simulation experiments.")
    parser.add_argument("--experiment", choices=["single", "closed_loop", "all"], required=True)
    parser.add_argument("--scenario", choices=sorted(SINGLE_STEP_SCENARIOS), default="conflict")
    parser.add_argument("--replications", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--thinking", choices=["disabled", "enabled"], default="disabled")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--mock-llm", action="store_true", help="Use deterministic mock decisions and skip API calls.")
    return parser.parse_args()


def print_single_summary(summary: dict[str, Any]) -> None:
    print("\nSingle-step experiment finished.\n")
    print(f"Scenario: {summary['scenario']}")
    print(f"Replications: {summary['replications']}")
    print(f"Temperature: {summary['temperature']}")
    print(f"Thinking: {summary['thinking']}\n")
    print("Action counts:")
    for action, count in summary["action_counts"].items():
        print(f"{action}: {count}")
    print("")
    print(f"Top action: {summary['top_action']}")
    print(f"Top action frequency: {summary['top_action_frequency']:.3f}")
    print(f"Action entropy: {summary['action_entropy']:.3f}")
    print(f"Baseline customer: {summary['baseline_customer']}")
    print(f"Baseline match rate: {summary['baseline_match_rate']:.3f}")
    print(f"Rule violation rate: {summary['rule_violation_rate']:.3f}")
    print(f"Invalid JSON rate: {summary['invalid_json_rate']:.3f}")
    print(f"Invalid action rate: {summary['invalid_action_rate']:.3f}")


def print_closed_loop_summary(summary: dict[str, Any]) -> None:
    print("\nClosed-loop experiment finished.\n")
    for label, metric in [
        ("System cost", "system_cost"),
        ("Complaints", "num_complaints"),
        ("Abandonments", "num_abandoned"),
        ("Escalations", "num_escalated"),
        ("Invalid responses", "num_invalid_responses"),
    ]:
        values = summary[metric]
        print(f"{label}:")
        print(f"  mean = {values['mean']:.2f}")
        print(f"  std = {values['std']:.2f}")
        print(f"  min = {values['min']:.2f}")
        print(f"  max = {values['max']:.2f}")
        print(f"  cv = {values['coefficient_of_variation']:.3f}\n")

    divergence = summary["trajectory_divergence"]
    print(f"Average pairwise final trajectory divergence = {divergence['average_pairwise_final_divergence']:.2f}")


def main() -> None:
    args = parse_args()
    validate_thinking_mode(args.thinking)
    if args.replications < 1:
        raise SystemExit("--replications must be at least 1.")

    output_dir = args.output_dir
    try:
        if args.experiment in {"single", "all"}:
            scenarios = [args.scenario] if args.experiment == "single" else sorted(SINGLE_STEP_SCENARIOS)
            for scenario in scenarios:
                summary = run_single_step_experiment(
                    scenario=scenario,
                    replications=args.replications,
                    temperature=args.temperature,
                    thinking=args.thinking,
                    output_dir=output_dir,
                    mock_llm=args.mock_llm,
                )
                print_single_summary(summary)

        if args.experiment in {"closed_loop", "all"}:
            summary = run_closed_loop_experiment(
                replications=args.replications,
                temperature=args.temperature,
                thinking=args.thinking,
                output_dir=output_dir,
                mock_llm=args.mock_llm,
            )
            print_closed_loop_summary(summary)
    except MissingApiKeyError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
