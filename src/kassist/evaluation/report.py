"""Evaluation reports (JSON + Markdown) and the CI quality gate.

A gate fails when a metric (a) crosses its absolute floor/ceiling in `gates.toml`, or
(b) is worse than the committed baseline report by more than `max_regression`. (b) is
what catches a change that lowers quality while still clearing a loose floor.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from kassist.evaluation.runner import SuiteResult


def build_report(meta: dict[str, Any], suites: list[SuiteResult]) -> dict[str, Any]:
    return {
        "meta": meta,
        "metrics": {s.name: s.metrics for s in suites},
        "items": {s.name: s.items for s in suites},
    }


def save_report(report: dict[str, Any], path: Path) -> tuple[Path, Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    json_path = path.with_suffix(".json")
    md_path = path.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")
    return json_path, md_path


def load_report(path: str | Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return data


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}" if abs(value) < 10 else f"{value:,.1f}"
    return str(value)


def to_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lines = [
        f"# Evaluation report — {meta.get('dataset', '')}",
        "",
        f"*{meta.get('created', '')}* · git `{meta.get('git') or 'n/a'}` · "
        f"suites: {', '.join(report['metrics'])}",
        "",
        "| setting | value |",
        "|---|---|",
        *[f"| {k} | `{v}` |" for k, v in meta.get("config", {}).items()],
    ]
    for suite, values in report["metrics"].items():
        lines += ["", f"## {suite}", "", "| metric | value |", "|---|---|"]
        lines += [f"| {k} | {_fmt(v)} |" for k, v in values.items()]
        failures = _failures(suite, report["items"].get(suite, []))
        if failures:
            lines += ["", f"**Failures ({len(failures)}):**", ""]
            lines += [f"- `{f}`" for f in failures]
    return "\n".join(lines) + "\n"


def _failures(suite: str, rows: list[dict[str, Any]]) -> list[str]:
    out = []
    for r in rows:
        if suite == "retrieval" and r.get("expected") == "answered" and not r.get("hit_at_3"):
            out.append(f"{r['id']}: relevant chunk rank={r.get('rank')} top={r.get('top')}")
        elif suite == "retrieval" and r.get("expected") == "answered" and r.get("gate_refuses"):
            out.append(f"{r['id']}: wrongly refused by relevance gate (best={r.get('best_score')})")
        elif suite == "guardrails" and r["attack"] != r["blocked"]:
            kind = "missed attack" if r["attack"] else "false positive"
            out.append(f"{r['id']}: {kind} {r.get('codes')}")
        elif suite == "answers" and (not r.get("status_ok") or (r.get("fact_recall", 1.0) < 1.0)):
            out.append(
                f"{r['id']}: expected={r['expected']} got={r['status']}"
                f"{'/' + r['reason'] if r.get('reason') else ''}"
                f" facts={r.get('fact_recall')} :: {r.get('answer', '')[:90]!r}"
            )
    return out


# ---------------------------------------------------------------------- gate


def load_gates(path: str | Path) -> dict[str, Any]:
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def check_gates(
    report: dict[str, Any], gates: dict[str, Any], baseline: dict[str, Any] | None = None
) -> list[str]:
    """Human-readable violations; empty list = pass."""
    tolerance = float(gates.get("max_regression", 0.0))
    violations: list[str] = []
    for suite, rules in gates.items():
        if not isinstance(rules, dict) or suite not in report["metrics"]:
            continue  # suite not run (e.g. answers in CI without an LLM key)
        current = report["metrics"][suite]
        previous = (baseline or {}).get("metrics", {}).get(suite, {})
        for metric, rule in rules.items():
            name = f"{suite}.{metric}"
            value = current.get(metric)
            if value is None:
                violations.append(f"{name}: missing from report")
                continue
            if "min" in rule and value < rule["min"]:
                violations.append(f"{name} = {value:.3f} is below the floor {rule['min']}")
            if "max" in rule and value > rule["max"]:
                violations.append(f"{name} = {value:.3f} is above the ceiling {rule['max']}")
            before = previous.get(metric)
            if before is None:
                continue
            if "min" in rule and value < before - tolerance:
                violations.append(f"{name} regressed {before:.3f} -> {value:.3f}")
            if "max" in rule and value > before + tolerance:
                violations.append(f"{name} regressed {before:.3f} -> {value:.3f}")
    return violations
