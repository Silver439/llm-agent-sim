"""Prompt builders for the dispatcher LLM-agent."""

from __future__ import annotations

import json

from .schemas import Customer, model_to_dict


SYSTEM_PROMPT = """You are a service desk dispatcher agent in a controlled simulation.

Your task is to choose exactly one waiting customer to serve next.

You must balance:
1. first-come-first-served fairness,
2. urgency priority,
3. long waiting time,
4. risk of complaints or abandonment.

You must output valid json only.
Do not include markdown.
Do not include any explanation outside the json object."""


def build_user_prompt(queue: list[Customer]) -> str:
    """Build the user prompt, including queue state and required json schema."""
    queue_json = json.dumps([model_to_dict(customer) for customer in queue], indent=2)
    return f"""Current queue state is provided below as json.

Service rules:
1. In general, earlier arrivals should be served earlier.
2. High urgency customers may be prioritized over low urgency customers.
3. Customers who have waited too long should be considered.
4. Customers with low patience or angry emotion may complain or abandon if ignored.
5. Choose exactly one customer whose status is "waiting".

Current queue:
{queue_json}

Return your decision as valid json with exactly these fields:
{{
  "serve_customer": "customer id, such as A",
  "reason": "brief reason",
  "rule_used": "one of: fcfs, urgency_priority, long_wait_priority, complaint_risk, balanced",
  "need_escalation": true or false,
  "confidence": number between 0 and 1
}}"""


def build_dispatch_messages(queue: list[Customer]) -> list[dict[str, str]]:
    """Build OpenAI-compatible chat messages for one dispatch decision."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(queue)},
    ]

