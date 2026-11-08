"""`kassist eval run` and `kassist eval gate`.

kassist eval run --suites retrieval,guardrails            # free, deterministic (CI)
kassist eval run --suites answers --judge                 # uses the LLM (Groq quota)
kassist eval run --set RETRIEVAL_MODE=dense --name dense  # one experiment
kassist eval gate eval/reports/latest.json --baseline eval/baselines/ci.json
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_DATASET = "eval/datasets/golden_v1.jsonl"
DEFAULT_CORPUS = "data/samples"
DEFAULT_GATES = "eval/gates.toml"
SUITES = ("retrieval", "guardrails", "answers")


def add_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    ev = sub.add_parser("eval", help="offline evaluation and CI quality gate")
    evsub = ev.add_subparsers(dest="eval_command", required=True)

    run = evsub.add_parser("run", help="run evaluation suites and write a report")
    run.add_argument("--suites", default="retrieval,guardrails", help=f"comma list of {SUITES}")
    run.add_argument("--dataset", default=DEFAULT_DATASET)
    run.add_argument("--corpus", default=DEFAULT_CORPUS)
    run.add_argument("--out", default="eval/reports", help="directory for report files")
    run.add_argument("--name", default=None, help="report name (default: timestamp)")
    run.add_argument("--limit", type=int, default=None, help="only the first N items")
    run.add_argument("--judge", action="store_true", help="LLM-as-judge on answers (Groq)")
    run.add_argument("--judge-model", default="openai/gpt-oss-120b")
    run.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a setting for this run, e.g. RETRIEVAL_MODE=dense (repeatable)",
    )

    gate = evsub.add_parser("gate", help="fail (exit 1) if a report violates the gates")
    gate.add_argument("report")
    gate.add_argument("--baseline", default=None)
    gate.add_argument("--gates", default=DEFAULT_GATES)


def apply_overrides(pairs: list[str]) -> None:
    """Must run before Settings() is built: settings read the environment."""
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--set expects KEY=VALUE, got {pair!r}")
        os.environ[key.strip().upper()] = value.strip()


async def run(args: argparse.Namespace) -> int:
    from kassist.core.config import Settings
    from kassist.evaluation.dataset import load_dataset
    from kassist.evaluation.harness import (
        build_judge,
        config_snapshot,
        eval_services,
        git_revision,
        now_iso,
    )
    from kassist.evaluation.report import build_report, save_report, to_markdown
    from kassist.evaluation.runner import EvalRunner, SuiteResult

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = set(suites) - set(SUITES)
    if unknown:
        print(f"Unknown suites: {sorted(unknown)}", file=sys.stderr)
        return 2
    settings = Settings()
    items = load_dataset(args.dataset)[: args.limit]
    judge = build_judge(settings, args.judge_model) if args.judge else None

    async with eval_services(settings, Path(args.corpus)) as services:
        runner = EvalRunner(
            services,
            guardrails=services.answerer.guardrails,
            min_relevance=(
                settings.retrieval.min_relevance if settings.retrieval.rerank_enabled else None
            ),
            judge=judge,
        )
        results: list[SuiteResult] = []
        if "retrieval" in suites:
            results.append(await runner.run_retrieval(items))
        if "guardrails" in suites:
            results.append(await runner.run_guardrails(items))
        if "answers" in suites:
            results.append(await runner.run_answers(items))

    report = build_report(
        {
            "dataset": Path(args.dataset).name,
            "items": len(items),
            "created": now_iso(),
            "git": git_revision(),
            "config": config_snapshot(settings, judge_model=judge.model if judge else None),
            "overrides": args.set,
        },
        results,
    )
    name = args.name or report["meta"]["created"].replace(":", "").replace("+0000", "Z")
    json_path, md_path = save_report(report, Path(args.out) / name)
    print(to_markdown(report))
    print(f"Report: {json_path}  |  {md_path}", file=sys.stderr)
    return 0


def gate(args: argparse.Namespace) -> int:
    from kassist.evaluation.report import check_gates, load_gates, load_report

    report = load_report(args.report)
    baseline = load_report(args.baseline) if args.baseline else None
    violations = check_gates(report, load_gates(args.gates), baseline)
    if violations:
        print("QUALITY GATE FAILED", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("Quality gate passed.")
    return 0
