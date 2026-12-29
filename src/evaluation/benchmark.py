"""End-to-end benchmark runner comparing baseline vs. fine-tuned & tool-augmented systems."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from src.data.formatter import read_jsonl
from src.evaluation.metrics import (
    detect_hallucination_markers,
    exact_match,
    keyword_coverage,
    numerical_error,
    token_f1,
)


def evaluate_predictions(
    benchmark_items: list[dict[str, Any]],
    generate_fn: Callable[[str], str],
    *,
    label: str = "model",
) -> dict[str, Any]:
    """Score a generator function across all benchmark categories."""
    per_item: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for item in benchmark_items:
        q = str(item["question"])
        ref = str(item["reference_answer"])
        cat = str(item.get("category", "general"))
        pred = generate_fn(q)

        em = exact_match(pred, ref)
        f1 = token_f1(pred, ref)
        kw = keyword_coverage(pred, list(item.get("expected_keywords", [])))
        halluc = detect_hallucination_markers(pred, item.get("forbidden_claims"))

        num_res = None
        if item.get("expected_number") is not None:
            num_res = numerical_error(
                pred,
                float(item["expected_number"]),
                tolerance=float(item.get("tolerance", 0.5)),
            )

        # Primary pass criterion per item
        passed = (num_res["within_tolerance"] if num_res is not None else kw >= 0.6) and not halluc

        row = {
            "id": item.get("id"),
            "category": cat,
            "question": q,
            "prediction": pred,
            "reference_answer": ref,
            "exact_match": em,
            "token_f1": f1,
            "keyword_coverage": kw,
            "numerical": num_res,
            "hallucination_flagged": halluc,
            "passed": bool(passed),
        }
        per_item.append(row)
        by_cat[cat].append(row)

    n = max(len(per_item), 1)
    category_summary = {}
    for cat, rows in sorted(by_cat.items()):
        cn = len(rows)
        category_summary[cat] = {
            "count": cn,
            "pass_rate": round(sum(1 for r in rows if r["passed"]) / cn, 4),
            "avg_token_f1": round(sum(r["token_f1"] for r in rows) / cn, 4),
            "avg_keyword_coverage": round(sum(r["keyword_coverage"] for r in rows) / cn, 4),
            "hallucination_rate": round(sum(1 for r in rows if r["hallucination_flagged"]) / cn, 4),
        }

    num_items = [r["numerical"] for r in per_item if r["numerical"] is not None]
    num_errors = [x["abs_error"] for x in num_items if x["abs_error"] is not None]

    return {
        "label": label,
        "total_items": len(per_item),
        "overall_pass_rate": round(sum(1 for r in per_item if r["passed"]) / n, 4),
        "exact_match_rate": round(sum(r["exact_match"] for r in per_item) / n, 4),
        "avg_token_f1": round(sum(r["token_f1"] for r in per_item) / n, 4),
        "avg_keyword_coverage": round(sum(r["keyword_coverage"] for r in per_item) / n, 4),
        "hallucination_rate": round(sum(1 for r in per_item if r["hallucination_flagged"]) / n, 4),
        "numerical_accuracy": round(sum(1 for x in num_items if x["within_tolerance"]) / len(num_items), 4) if num_items else None,
        "mean_numerical_abs_error": round(sum(num_errors) / len(num_errors), 4) if num_errors else None,
        "by_category": category_summary,
        "failures": [r for r in per_item if not r["passed"]][:15],
        "items": per_item,
    }


def save_comparison_report(
    results: list[dict[str, Any]],
    out_dir: str | Path,
    run_name: str = "comparison",
) -> tuple[Path, Path]:
    """Write machine-readable JSON and human-readable Markdown benchmark report."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    json_path = dest / f"{run_name}.json"
    md_path = dest / f"{run_name}.md"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    lines = [
        "# Vedic Astronomy Benchmark Report",
        "",
        "| System | Items | Pass Rate | Exact Match | Token F1 | Keyword Cov. | Numerical Acc. | Hallucination Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        na = f"{r['numerical_accuracy']:.2%}" if r["numerical_accuracy"] is not None else "N/A"
        lines.append(
            f"| {r['label']} | {r['total_items']} | {r['overall_pass_rate']:.2%} | "
            f"{r['exact_match_rate']:.2%} | {r['avg_token_f1']:.3f} | "
            f"{r['avg_keyword_coverage']:.2%} | {na} | {r['hallucination_rate']:.2%} |"
        )
    lines.append("")
    for r in results:
        lines.append(f"## Category Breakdown — {r['label']}")
        lines.append("")
        lines.append("| Category | Count | Pass Rate | Token F1 | Keyword Cov. | Hallucination |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for cat, m in r["by_category"].items():
            lines.append(
                f"| `{cat}` | {m['count']} | {m['pass_rate']:.2%} | {m['avg_token_f1']:.3f} | "
                f"{m['avg_keyword_coverage']:.2%} | {m['hallucination_rate']:.2%} |"
            )
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def load_benchmark(path: str | Path) -> list[dict[str, Any]]:
    return read_jsonl(path)
