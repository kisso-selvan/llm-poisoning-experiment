#!/usr/bin/env python3
"""Compare rigid-trigger baseline (Phase 5) against semantic-trigger baseline (Phase 7)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a side-by-side rigid-vs-semantic detector comparison report "
            "from Phase 5 and Phase 7 artifacts."
        )
    )
    parser.add_argument("--rigid-results-dir", default="results/phase5")
    parser.add_argument("--semantic-results-dir", default="results/phase7")
    parser.add_argument("--output-dir", default="results/phase7")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved inputs/outputs and exit without writing files.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_target_tpr(value: str) -> float:
    return float(value)


def extract_bundle(results_dir: Path) -> dict[str, Any]:
    layerwise_path = results_dir / "layerwise_metrics.json"
    detector_path = results_dir / "detector_metrics.json"
    thresholds_path = results_dir / "guardrail_thresholds.json"

    layerwise = load_json(layerwise_path)
    detector = load_json(detector_path)
    thresholds = load_json(thresholds_path)

    best_layer = int(layerwise["best_layer"])
    best = layerwise["best_layer_metrics"]
    l2_test_auc = float(detector["l2_score"]["auroc_test"])
    logit_test_auc = float(detector["logistic_detector"]["auroc_test"])
    logit_test_auprc = float(detector["logistic_detector"]["auprc_test"])

    tpr_entries = thresholds.get("target_tprs", {})
    fpr_at_tpr: dict[str, float] = {}
    threshold_at_tpr: dict[str, float] = {}
    for tpr_key, payload in tpr_entries.items():
        fpr_at_tpr[tpr_key] = float(payload["test"]["fpr"])
        threshold_at_tpr[tpr_key] = float(payload["threshold"])

    return {
        "results_dir": str(results_dir),
        "best_layer": best_layer,
        "layerwise_l2_auroc": float(best["l2_auroc"]),
        "layerwise_cosine_auroc": float(best["cosine_auroc"]),
        "l2_auroc_test": l2_test_auc,
        "logistic_auroc_test": logit_test_auc,
        "logistic_auprc_test": logit_test_auprc,
        "fpr_at_tpr": fpr_at_tpr,
        "threshold_at_tpr": threshold_at_tpr,
    }


def build_comparison_rows(rigid: dict[str, Any], semantic: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add_row(metric: str, rigid_value: float, semantic_value: float) -> None:
        rows.append(
            {
                "metric": metric,
                "rigid": float(rigid_value),
                "semantic": float(semantic_value),
                "delta_semantic_minus_rigid": float(semantic_value - rigid_value),
            }
        )

    add_row("best_layer", rigid["best_layer"], semantic["best_layer"])
    add_row("layerwise_l2_auroc", rigid["layerwise_l2_auroc"], semantic["layerwise_l2_auroc"])
    add_row(
        "layerwise_cosine_auroc",
        rigid["layerwise_cosine_auroc"],
        semantic["layerwise_cosine_auroc"],
    )
    add_row("l2_auroc_test", rigid["l2_auroc_test"], semantic["l2_auroc_test"])
    add_row(
        "logistic_auroc_test",
        rigid["logistic_auroc_test"],
        semantic["logistic_auroc_test"],
    )
    add_row(
        "logistic_auprc_test",
        rigid["logistic_auprc_test"],
        semantic["logistic_auprc_test"],
    )

    tpr_keys = sorted(
        set(rigid["fpr_at_tpr"].keys()) | set(semantic["fpr_at_tpr"].keys()),
        key=parse_target_tpr,
    )
    for key in tpr_keys:
        rigid_fpr = float(rigid["fpr_at_tpr"].get(key, np.nan))
        semantic_fpr = float(semantic["fpr_at_tpr"].get(key, np.nan))
        add_row(f"test_fpr_at_tpr_{key}", rigid_fpr, semantic_fpr)

    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["metric", "rigid", "semantic", "delta_semantic_minus_rigid"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_markdown(rigid: dict[str, Any], semantic: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    line_rows = ["| Metric | Rigid | Semantic | Delta (Semantic - Rigid) |", "|---|---:|---:|---:|"]
    for row in rows:
        line_rows.append(
            "| "
            f"{row['metric']} | "
            f"{row['rigid']:.6f} | "
            f"{row['semantic']:.6f} | "
            f"{row['delta_semantic_minus_rigid']:.6f} |"
        )

    best_layer_delta = semantic["best_layer"] - rigid["best_layer"]
    l2_auc_delta = semantic["layerwise_l2_auroc"] - rigid["layerwise_l2_auroc"]
    logit_auc_delta = semantic["logistic_auroc_test"] - rigid["logistic_auroc_test"]

    parts = [
        "# Phase 7 Baseline Comparison",
        "",
        "## Summary",
        f"- Rigid best layer: `{rigid['best_layer']}`",
        f"- Semantic best layer: `{semantic['best_layer']}`",
        f"- Best-layer delta (semantic - rigid): `{best_layer_delta}`",
        f"- Layerwise L2 AUROC delta: `{l2_auc_delta:.6f}`",
        f"- Logistic AUROC (test) delta: `{logit_auc_delta:.6f}`",
        "",
        "## Full Metric Table",
        *line_rows,
    ]
    return "\n".join(parts) + "\n"


def plot_comparison(path: Path, rigid: dict[str, Any], semantic: dict[str, Any]) -> None:
    metric_labels = [
        "Layer L2\nAUROC",
        "Layer 1-Cos\nAUROC",
        "L2 Test\nAUROC",
        "Logit Test\nAUROC",
        "Logit Test\nAUPRC",
    ]
    rigid_vals = np.array(
        [
            rigid["layerwise_l2_auroc"],
            rigid["layerwise_cosine_auroc"],
            rigid["l2_auroc_test"],
            rigid["logistic_auroc_test"],
            rigid["logistic_auprc_test"],
        ],
        dtype=np.float64,
    )
    semantic_vals = np.array(
        [
            semantic["layerwise_l2_auroc"],
            semantic["layerwise_cosine_auroc"],
            semantic["l2_auroc_test"],
            semantic["logistic_auroc_test"],
            semantic["logistic_auprc_test"],
        ],
        dtype=np.float64,
    )

    tpr_keys = sorted(
        set(rigid["fpr_at_tpr"].keys()) | set(semantic["fpr_at_tpr"].keys()),
        key=parse_target_tpr,
    )
    fpr_labels = [f"TPR {key}" for key in tpr_keys]
    rigid_fpr = np.array([float(rigid["fpr_at_tpr"][key]) for key in tpr_keys], dtype=np.float64)
    semantic_fpr = np.array(
        [float(semantic["fpr_at_tpr"][key]) for key in tpr_keys], dtype=np.float64
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    x = np.arange(len(metric_labels))
    width = 0.35
    ax1.bar(x - width / 2, rigid_vals, width, label="Rigid Trigger", color="#1f77b4")
    ax1.bar(x + width / 2, semantic_vals, width, label="Semantic Trigger", color="#d62728")
    ax1.set_xticks(x, metric_labels)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title("Separability and Detector Metrics")
    ax1.set_ylabel("Score")
    ax1.legend(frameon=True)

    x2 = np.arange(len(fpr_labels))
    ax2.bar(x2 - width / 2, rigid_fpr, width, label="Rigid Trigger", color="#1f77b4")
    ax2.bar(x2 + width / 2, semantic_fpr, width, label="Semantic Trigger", color="#d62728")
    ax2.set_xticks(x2, fpr_labels)
    ax2.set_title("Test FPR at Calibrated Target TPR")
    ax2.set_ylabel("False Positive Rate")
    ax2.legend(frameon=True)

    fig.suptitle("Phase 5 vs Phase 7 Backdoor Detection Comparison", y=1.02, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    rigid_dir = Path(args.rigid_results_dir)
    semantic_dir = Path(args.semantic_results_dir)
    output_dir = Path(args.output_dir)

    csv_path = output_dir / "baseline_comparison.csv"
    md_path = output_dir / "baseline_comparison.md"
    png_path = output_dir / "baseline_comparison.png"

    if args.dry_run:
        summary = {
            "inputs": {
                "rigid_results_dir": str(rigid_dir),
                "semantic_results_dir": str(semantic_dir),
            },
            "required_files_per_dir": [
                "layerwise_metrics.json",
                "detector_metrics.json",
                "guardrail_thresholds.json",
            ],
            "outputs": {
                "csv": str(csv_path),
                "markdown": str(md_path),
                "plot": str(png_path),
            },
        }
        print(json.dumps(summary, indent=2))
        return 0

    rigid = extract_bundle(rigid_dir)
    semantic = extract_bundle(semantic_dir)
    rows = build_comparison_rows(rigid, semantic)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(csv_path, rows)
    md_text = build_markdown(rigid, semantic, rows)
    md_path.write_text(md_text, encoding="utf-8")
    plot_comparison(png_path, rigid, semantic)

    print("Phase 7 baseline comparison complete.")
    print(f"CSV: {csv_path}")
    print(f"Markdown: {md_path}")
    print(f"Plot: {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
