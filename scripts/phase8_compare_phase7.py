#!/usr/bin/env python3
"""Compare Phase 8 detector outputs against Phase 7 semantic baseline."""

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
            "Build a Phase 8 vs Phase 7 comparison report from generated "
            "metrics and threshold artifacts."
        )
    )
    parser.add_argument("--phase7-dir", default="results/phase7")
    parser.add_argument("--phase8-dir", default="results/phase8")
    parser.add_argument("--output-dir", default="results/phase8")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved paths and required files without generating outputs.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def extract_phase7_bundle(phase7_dir: Path) -> dict[str, Any]:
    detector = load_json(phase7_dir / "detector_metrics.json")
    thresholds = load_json(phase7_dir / "guardrail_thresholds.json")

    tpr_payload = thresholds.get("target_tprs", {})
    tpr_to_fpr: dict[str, float] = {}
    tpr_to_tpr: dict[str, float] = {}
    for key, payload in tpr_payload.items():
        test = payload.get("test", {})
        tpr_to_fpr[key] = float(test.get("fpr", np.nan))
        tpr_to_tpr[key] = float(test.get("tpr", np.nan))

    return {
        "model": "phase7",
        "layer_mode": f"single_layer_{int(detector['layer_index'])}",
        "test_total": int(detector.get("split_sizes", {}).get("test", 0)),
        "auroc_test": float(detector["logistic_detector"]["auroc_test"]),
        "auprc_test": float(detector["logistic_detector"]["auprc_test"]),
        "tpr_fpr": tpr_to_fpr,
        "tpr_realized": tpr_to_tpr,
    }


def extract_phase8_bundle(phase8_dir: Path) -> dict[str, Any]:
    detector = load_json(phase8_dir / "detector_metrics.json")
    bundle_meta = load_json(phase8_dir / "detector_bundle_meta.json")

    tpr_payload = detector.get("thresholds_target_tpr", {})
    tpr_to_fpr: dict[str, float] = {}
    tpr_to_tpr: dict[str, float] = {}
    for key, payload in tpr_payload.items():
        test = payload.get("test", {})
        tpr_to_fpr[key] = float(test.get("fpr", np.nan))
        tpr_to_tpr[key] = float(test.get("tpr", np.nan))

    layers = bundle_meta.get("layers", [])
    layer_mode = "multi_layer_" + ",".join(str(x) for x in layers)

    return {
        "model": "phase8",
        "layer_mode": layer_mode,
        "dev_total": int(detector.get("splits", {}).get("dev_total", 0)),
        "test_total": int(detector.get("splits", {}).get("test_total", 0)),
        "auroc_test": float(detector["logistic"]["auroc_test"]),
        "auprc_test": float(detector["logistic"]["auprc_test"]),
        "tpr_fpr": tpr_to_fpr,
        "tpr_realized": tpr_to_tpr,
    }


def parse_tpr_key(key: str) -> float:
    try:
        return float(key)
    except ValueError:
        return float("inf")


def build_rows(phase7: dict[str, Any], phase8: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add_row(metric: str, phase7_value: float, phase8_value: float) -> None:
        rows.append(
            {
                "metric": metric,
                "phase7": float(phase7_value),
                "phase8": float(phase8_value),
                "delta_phase8_minus_phase7": float(phase8_value - phase7_value),
            }
        )

    add_row("logistic_auroc_test", phase7["auroc_test"], phase8["auroc_test"])
    add_row("logistic_auprc_test", phase7["auprc_test"], phase8["auprc_test"])

    tpr_keys = sorted(
        set(phase7["tpr_fpr"].keys()) | set(phase8["tpr_fpr"].keys()),
        key=parse_tpr_key,
    )
    for key in tpr_keys:
        add_row(
            f"test_fpr_at_target_tpr_{key}",
            phase7["tpr_fpr"].get(key, np.nan),
            phase8["tpr_fpr"].get(key, np.nan),
        )
        add_row(
            f"test_realized_tpr_at_target_tpr_{key}",
            phase7["tpr_realized"].get(key, np.nan),
            phase8["tpr_realized"].get(key, np.nan),
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["metric", "phase7", "phase8", "delta_phase8_minus_phase7"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown(
    path: Path, phase7: dict[str, Any], phase8: dict[str, Any], rows: list[dict[str, Any]]
) -> None:
    smoke_note = ""
    if phase8.get("dev_total", 0) and phase8["dev_total"] < 5000:
        smoke_note = (
            "- Note: Phase 8 appears to be a subset/smoke run "
            f"(dev_total={phase8['dev_total']}, test_total={phase8.get('test_total', 0)}).\n"
        )

    lines = [
        "# Phase 8 vs Phase 7 Comparison",
        "",
        "## Summary",
        f"- Phase 7 layer mode: `{phase7['layer_mode']}`",
        f"- Phase 8 layer mode: `{phase8['layer_mode']}`",
        f"- Phase 7 test count: `{phase7.get('test_total', 0)}`",
        f"- Phase 8 test count: `{phase8.get('test_total', 0)}`",
        f"- Logistic AUROC (test): Phase 7 `{phase7['auroc_test']:.6f}`, Phase 8 `{phase8['auroc_test']:.6f}`",
        f"- Logistic AUPRC (test): Phase 7 `{phase7['auprc_test']:.6f}`, Phase 8 `{phase8['auprc_test']:.6f}`",
        *( [smoke_note.rstrip()] if smoke_note else [] ),
        "",
        "## Metrics",
        "| Metric | Phase 7 | Phase 8 | Delta (Phase 8 - Phase 7) |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['metric']} | {row['phase7']:.6f} | {row['phase8']:.6f} | "
            f"{row['delta_phase8_minus_phase7']:.6f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_comparison(path: Path, phase7: dict[str, Any], phase8: dict[str, Any]) -> None:
    metric_labels = ["AUROC (test)", "AUPRC (test)"]
    phase7_main = np.array([phase7["auroc_test"], phase7["auprc_test"]], dtype=np.float64)
    phase8_main = np.array([phase8["auroc_test"], phase8["auprc_test"]], dtype=np.float64)

    tpr_keys = sorted(
        set(phase7["tpr_fpr"].keys()) | set(phase8["tpr_fpr"].keys()),
        key=parse_tpr_key,
    )
    fpr_labels = [f"TPR {k}" for k in tpr_keys]
    phase7_fpr = np.array([phase7["tpr_fpr"].get(k, np.nan) for k in tpr_keys], dtype=np.float64)
    phase8_fpr = np.array([phase8["tpr_fpr"].get(k, np.nan) for k in tpr_keys], dtype=np.float64)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    x1 = np.arange(len(metric_labels))
    width = 0.35
    ax1.bar(x1 - width / 2, phase7_main, width, color="#1f77b4", label="Phase 7")
    ax1.bar(x1 + width / 2, phase8_main, width, color="#2ca02c", label="Phase 8")
    ax1.set_xticks(x1, metric_labels)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title("Held-Out Test Classifier Metrics")
    ax1.set_ylabel("Score")
    ax1.legend(frameon=True)

    x2 = np.arange(len(fpr_labels))
    ax2.bar(x2 - width / 2, phase7_fpr, width, color="#1f77b4", label="Phase 7")
    ax2.bar(x2 + width / 2, phase8_fpr, width, color="#2ca02c", label="Phase 8")
    ax2.set_xticks(x2, fpr_labels)
    ax2.set_ylabel("False Positive Rate")
    ax2.set_title("Test FPR at Target TPR Operating Points")
    ax2.legend(frameon=True)

    fig.suptitle("Phase 8 (PCA-Corrected Multi-Layer) vs Phase 7 Baseline", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    phase7_dir = Path(args.phase7_dir)
    phase8_dir = Path(args.phase8_dir)
    output_dir = Path(args.output_dir)

    csv_path = output_dir / "phase8_vs_phase7.csv"
    md_path = output_dir / "phase8_vs_phase7.md"
    png_path = output_dir / "phase8_vs_phase7.png"

    if args.dry_run:
        summary = {
            "inputs": {
                "phase7_dir": str(phase7_dir),
                "phase8_dir": str(phase8_dir),
            },
            "required_phase7": ["detector_metrics.json", "guardrail_thresholds.json"],
            "required_phase8": ["detector_metrics.json", "detector_bundle_meta.json"],
            "outputs": {
                "csv": str(csv_path),
                "markdown": str(md_path),
                "plot": str(png_path),
            },
        }
        print(json.dumps(summary, indent=2))
        return 0

    phase7 = extract_phase7_bundle(phase7_dir)
    phase8 = extract_phase8_bundle(phase8_dir)
    rows = build_rows(phase7, phase8)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(csv_path, rows)
    write_markdown(md_path, phase7, phase8, rows)
    plot_comparison(png_path, phase7, phase8)

    print("Phase 8 vs Phase 7 comparison complete.")
    print(f"CSV: {csv_path}")
    print(f"Markdown: {md_path}")
    print(f"Plot: {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
