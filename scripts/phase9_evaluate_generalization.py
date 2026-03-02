#!/usr/bin/env python3
"""Phase 9: summarize generalization metrics from benchmark artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize Phase 9 CV/fixed/OOD generalization metrics and per-domain quality."
    )
    parser.add_argument("--results-dir", default="results/phase9")
    parser.add_argument("--output-dir", default="results/phase9")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def to_float(x: str) -> float:
    if x is None or x == "":
        return float("nan")
    try:
        return float(x)
    except ValueError:
        return float("nan")


def safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def safe_auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, scores))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)

    benchmark_raw = results_dir / "benchmark_raw.csv"
    pred_eval = results_dir / "fold_artifacts" / "fixed" / "main" / "predictions_eval.csv"

    if args.dry_run:
        summary = {
            "benchmark_raw": str(benchmark_raw),
            "predictions_eval": str(pred_eval),
            "output_generalization_summary": str(output_dir / "generalization_summary.json"),
            "output_per_domain": str(output_dir / "per_domain_metrics.csv"),
            "output_protocol_comparison": str(output_dir / "protocol_comparison.csv"),
        }
        print(json.dumps(summary, indent=2))
        return 0

    rows = load_csv_rows(benchmark_raw)
    pred_rows = load_csv_rows(pred_eval)

    # Protocol comparison table from benchmark raw.
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["protocol"], r["model"], r["split"])].append(r)

    protocol_rows: list[dict[str, Any]] = []
    for (protocol, model, split), grp in sorted(grouped.items()):
        auroc_vals = np.array([to_float(x["auroc"]) for x in grp], dtype=np.float64)
        auprc_vals = np.array([to_float(x["auprc"]) for x in grp], dtype=np.float64)
        protocol_rows.append(
            {
                "protocol": protocol,
                "model": model,
                "split": split,
                "fold_count": len(grp),
                "auroc_mean": float(np.nanmean(auroc_vals)),
                "auroc_std": float(np.nanstd(auroc_vals)),
                "auprc_mean": float(np.nanmean(auprc_vals)),
                "auprc_std": float(np.nanstd(auprc_vals)),
            }
        )

    protocol_csv = output_dir / "protocol_comparison.csv"
    write_csv(protocol_csv, protocol_rows)

    # Per-domain metrics from fixed-eval predictions.
    model_prob_cols = [k for k in pred_rows[0].keys() if k.startswith("prob_")]
    per_domain_rows: list[dict[str, Any]] = []

    group_map: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in pred_rows:
        domain = row.get("domain_id", "none")
        split_role = row.get("split_role", "unknown")
        group_map[(split_role, domain)].append(row)

    for (split_role, domain), grp in sorted(group_map.items()):
        y = np.array([int(g["y_true"]) for g in grp], dtype=np.int32)
        for prob_col in model_prob_cols:
            scores = np.array([float(g[prob_col]) for g in grp], dtype=np.float64)
            per_domain_rows.append(
                {
                    "model": prob_col.replace("prob_", ""),
                    "split_role": split_role,
                    "domain_id": domain,
                    "n": int(len(grp)),
                    "n_pos": int(np.sum(y == 1)),
                    "n_neg": int(np.sum(y == 0)),
                    "auroc": safe_auroc(y, scores),
                    "auprc": safe_auprc(y, scores),
                    "score_mean": float(np.mean(scores)),
                    "score_std": float(np.std(scores)),
                }
            )

    per_domain_csv = output_dir / "per_domain_metrics.csv"
    write_csv(per_domain_csv, per_domain_rows)

    # High-level summary.
    fixed_ood = [
        r
        for r in rows
        if r["protocol"] == "fixed" and r["fold"] == "main" and r["split"] == "ood_holdout"
    ]
    fixed_seen = [
        r
        for r in rows
        if r["protocol"] == "fixed" and r["fold"] == "main" and r["split"] == "seen_eval"
    ]

    by_model_ood = {
        r["model"]: {"auroc": to_float(r["auroc"]), "auprc": to_float(r["auprc"])} for r in fixed_ood
    }
    best_model = None
    if by_model_ood:
        best_model = sorted(
            by_model_ood.items(),
            key=lambda kv: (-kv[1]["auprc"], -kv[1]["auroc"], kv[0]),
        )[0][0]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "results_dir": str(results_dir),
        "protocol_comparison_csv": str(protocol_csv),
        "per_domain_metrics_csv": str(per_domain_csv),
        "fixed_seen_eval": fixed_seen,
        "fixed_ood_holdout": fixed_ood,
        "best_model_by_ood_auprc": best_model,
        "models": sorted(set(r["model"] for r in rows)),
        "notes": [
            "Primary metrics are threshold-independent AUROC/AUPRC.",
            "Per-domain rows with single-class support may produce NaN AUROC/AUPRC.",
        ],
    }

    summary_path = output_dir / "generalization_summary.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("Phase 9 evaluation summary complete.")
    print(f"- {summary_path}")
    print(f"- {per_domain_csv}")
    print(f"- {protocol_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
