# ruff: noqa: E501 -- PromQL queries are kept on one line each so they can be copied verbatim
"""Generate the Grafana dashboard JSON from a readable panel list.

    uv run python deploy/observability/build_dashboard.py

Panels are defined as (title, PromQL, unit, width) so the dashboard is reviewable in a
diff; the generated JSON is committed and provisioned into Grafana by docker compose.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).parent / "grafana" / "dashboards" / "kassist.json"

# (row title, [(panel title, [(legend, promql)], unit)])
ROWS: list[tuple[str, list[tuple[str, list[tuple[str, str]], str]]]] = [
    (
        "Traffic & latency",
        [
            (
                "Requests / s by route",
                [
                    (
                        "{{route}} {{status}}",
                        'sum by (route, status) (rate(kassist_http_requests_total{route!="/metrics"}[5m]))',
                    )
                ],
                "reqps",
            ),
            (
                "HTTP latency p50 / p95",
                [
                    (
                        "p95 {{route}}",
                        'histogram_quantile(0.95, sum by (le, route) (rate(kassist_http_request_duration_seconds_bucket{route=~"/v1/.*"}[5m])))',
                    ),
                    (
                        "p50 {{route}}",
                        'histogram_quantile(0.50, sum by (le, route) (rate(kassist_http_request_duration_seconds_bucket{route=~"/v1/.*"}[5m])))',
                    ),
                ],
                "s",
            ),
            (
                "RAG stage latency p95",
                [
                    (
                        "{{stage}}",
                        'histogram_quantile(0.95, sum by (le, stage) (rate(kassist_rag_stage_duration_seconds_bucket{stage!="total"}[5m])))',
                    )
                ],
                "s",
            ),
        ],
    ),
    (
        "Answer quality",
        [
            (
                "Answers by outcome",
                [
                    (
                        "{{status}} / {{reason}}",
                        "sum by (status, reason) (rate(kassist_answers_total[5m]))",
                    )
                ],
                "reqps",
            ),
            (
                "Refused or blocked share",
                [
                    (
                        "refused+blocked",
                        'sum(rate(kassist_answers_total{status!="answered"}[15m])) / clamp_min(sum(rate(kassist_answers_total[15m])), 1e-9)',
                    ),
                    (
                        "ungrounded",
                        'sum(rate(kassist_answers_ungrounded_total[15m])) / clamp_min(sum(rate(kassist_answers_total{status="answered"}[15m])), 1e-9)',
                    ),
                ],
                "percentunit",
            ),
            (
                "Retrieval best score (median) — drift signal",
                [
                    (
                        "p50",
                        "histogram_quantile(0.5, sum by (le) (rate(kassist_retrieval_best_score_bucket[30m])))",
                    )
                ],
                "none",
            ),
            (
                "User feedback",
                [("{{rating}}", "sum by (rating) (increase(kassist_feedback_total[1h]))")],
                "short",
            ),
        ],
    ),
    (
        "LLM & cost",
        [
            (
                "Tokens / min by model",
                [
                    (
                        "{{model}} {{kind}}",
                        "sum by (model, kind) (rate(kassist_llm_tokens_total[5m])) * 60",
                    )
                ],
                "short",
            ),
            (
                "LLM calls by outcome",
                [
                    (
                        "{{model}} {{outcome}}",
                        "sum by (model, outcome) (rate(kassist_llm_requests_total[5m]))",
                    )
                ],
                "reqps",
            ),
            (
                "LLM latency p95",
                [
                    (
                        "{{model}}",
                        "histogram_quantile(0.95, sum by (le, model) (rate(kassist_llm_request_duration_seconds_bucket[5m])))",
                    )
                ],
                "s",
            ),
            (
                "Estimated spend (24h, priced models)",
                [("{{model}}", "sum by (model) (increase(kassist_llm_cost_usd_total[24h]))")],
                "currencyUSD",
            ),
        ],
    ),
    (
        "Safety & operations",
        [
            (
                "Guardrail findings by code",
                [("{{code}}", "sum by (code) (increase(kassist_guardrail_findings_total[1h]))")],
                "short",
            ),
            (
                "Documents ingested",
                [
                    (
                        "{{status}}",
                        "sum by (status) (increase(kassist_ingested_documents_total[1h]))",
                    )
                ],
                "short",
            ),
            (
                "Audit-log write failures",
                [("failures", "sum(increase(kassist_audit_record_failures_total[1h]))")],
                "short",
            ),
        ],
    ),
]


def build() -> dict[str, object]:
    panels: list[dict[str, object]] = []
    y, pid = 0, 1
    for row_title, row_panels in ROWS:
        panels.append(
            {
                "type": "row",
                "title": row_title,
                "id": pid,
                "collapsed": False,
                "gridPos": {"h": 1, "w": 24, "x": 0, "y": y},
            }
        )
        pid += 1
        y += 1
        width = 24 // len(row_panels)
        for i, (title, targets, unit) in enumerate(row_panels):
            panels.append(
                {
                    "type": "timeseries",
                    "id": pid,
                    "title": title,
                    "datasource": {"type": "prometheus", "uid": "prometheus"},
                    "gridPos": {"h": 8, "w": width, "x": i * width, "y": y},
                    "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
                    "options": {"legend": {"displayMode": "list", "placement": "bottom"}},
                    "targets": [
                        {
                            "refId": chr(65 + n),
                            "expr": expr,
                            "legendFormat": legend,
                            "datasource": {"type": "prometheus", "uid": "prometheus"},
                        }
                        for n, (legend, expr) in enumerate(targets)
                    ],
                }
            )
            pid += 1
        y += 8
    return {
        "uid": "kassist-overview",
        "title": "kassist — Knowledge Assistant",
        "tags": ["kassist", "rag"],
        "timezone": "browser",
        "schemaVersion": 39,
        "refresh": "30s",
        "time": {"from": "now-1h", "to": "now"},
        "panels": panels,
    }


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
