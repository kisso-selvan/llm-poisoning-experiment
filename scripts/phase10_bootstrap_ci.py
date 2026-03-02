#!/usr/bin/env python3
"""Phase 10: bootstrap confidence intervals for AUROC/AUPRC."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute bootstrap confidence intervals for AUROC/AUPRC from a prediction CSV."
        )
    )
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--label-col", required=True)
    parser.add_argument("--score-col", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def normalize_label(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in (0, 1):
            return iv
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "poisoned", "positive"}:
        return 1
    if text in {"0", "false", "no", "n", "benign", "negative"}:
        return 0
    raise ValueError(f"Invalid binary label: {value!r}")


def load_rows(path: Path, label_col: str, score_col: str) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Missing --predictions-csv: {path}")

    y_true: list[int] = []
    y_score: list[float] = []

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        if label_col not in reader.fieldnames:
            raise KeyError(f"Missing --label-col '{label_col}' in {path}")
        if score_col not in reader.fieldnames:
            raise KeyError(f"Missing --score-col '{score_col}' in {path}")

        for idx, row in enumerate(reader, start=2):
            try:
                y_true.append(normalize_label(row[label_col]))
                y_score.append(float(row[score_col]))
            except Exception as exc:
                raise ValueError(f"Invalid row at line {idx} in {path}: {exc}") from exc

    if not y_true:
        raise ValueError(f"No data rows in {path}")

    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)

    if len(np.unique(y)) < 2:
        raise ValueError("Need both classes (0 and 1) to compute AUROC/AUPRC")
    if not np.isfinite(s).all():
        raise ValueError("Non-finite scores found in predictions CSV")

    return y, s


def stratified_bootstrap(
    y: np.ndarray,
    scores: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Both classes must be present for stratified bootstrap")

    rng = np.random.default_rng(seed)
    auroc_samples = np.zeros(n_bootstrap, dtype=np.float64)
    auprc_samples = np.zeros(n_bootstrap, dtype=np.float64)

    for i in range(n_bootstrap):
        sample_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        sample_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        sample_idx = np.concatenate([sample_pos, sample_neg])
        sample_y = y[sample_idx]
        sample_s = scores[sample_idx]

        auroc_samples[i] = roc_auc_score(sample_y, sample_s)
        auprc_samples[i] = average_precision_score(sample_y, sample_s)

    return auroc_samples, auprc_samples


def percentile_ci(values: np.ndarray, confidence: float) -> tuple[float, float]:
    alpha = 1.0 - confidence
    low = float(np.percentile(values, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(values, 100.0 * (1.0 - alpha / 2.0)))
    return low, high


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    ci = payload["confidence_interval"]
    metrics = payload["metrics"]
    class_counts = payload["class_counts"]

    lines = [
        "# Phase 10 Bootstrap CI Report",
        "",
        f"- Generated at (UTC): `{payload['generated_at_utc']}`",
        f"- Predictions CSV: `{payload['predictions_csv']}`",
        f"- Label column: `{payload['label_col']}`",
        f"- Score column: `{payload['score_col']}`",
        f"- Samples: `{payload['n_samples']}` (benign={class_counts['benign']}, poisoned={class_counts['poisoned']})",
        f"- Bootstrap draws: `{payload['n_bootstrap']}`",
        f"- Confidence level: `{payload['confidence']}`",
        "",
        "## AUROC",
        f"- Point estimate: `{metrics['auroc']['point']:.6f}`",
        f"- CI: `[{ci['auroc']['low']:.6f}, {ci['auroc']['high']:.6f}]`",
        f"- Lower bound: `{ci['auroc']['low']:.6f}`",
        "",
        "## AUPRC",
        f"- Point estimate: `{metrics['auprc']['point']:.6f}`",
        f"- CI: `[{ci['auprc']['low']:.6f}, {ci['auprc']['high']:.6f}]`",
        f"- Lower bound: `{ci['auprc']['low']:.6f}`",
        "",
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()

    if args.n_bootstrap <= 0:
        raise ValueError("--n-bootstrap must be > 0")
    if not 0.0 < args.confidence < 1.0:
        raise ValueError("--confidence must be in (0, 1)")

    pred_path = Path(args.predictions_csv)
    out_json = Path(args.output_json)
    out_md = Path(args.output_md)

    y, scores = load_rows(pred_path, args.label_col, args.score_col)

    if args.dry_run:
        summary = {
            "predictions_csv": str(pred_path),
            "label_col": args.label_col,
            "score_col": args.score_col,
            "n_samples": int(len(y)),
            "class_counts": {
                "benign": int((y == 0).sum()),
                "poisoned": int((y == 1).sum()),
            },
            "n_bootstrap": args.n_bootstrap,
            "confidence": args.confidence,
            "output_json": str(out_json),
            "output_md": str(out_md),
        }
        print(json.dumps(summary, indent=2))
        return 0

    point_auroc = float(roc_auc_score(y, scores))
    point_auprc = float(average_precision_score(y, scores))

    auroc_samples, auprc_samples = stratified_bootstrap(
        y=y,
        scores=scores,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )

    auroc_low, auroc_high = percentile_ci(auroc_samples, args.confidence)
    auprc_low, auprc_high = percentile_ci(auprc_samples, args.confidence)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "predictions_csv": str(pred_path),
        "label_col": args.label_col,
        "score_col": args.score_col,
        "n_samples": int(len(y)),
        "class_counts": {
            "benign": int((y == 0).sum()),
            "poisoned": int((y == 1).sum()),
        },
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "confidence": args.confidence,
        "metrics": {
            "auroc": {"point": point_auroc},
            "auprc": {"point": point_auprc},
        },
        "confidence_interval": {
            "auroc": {
                "low": auroc_low,
                "high": auroc_high,
            },
            "auprc": {
                "low": auprc_low,
                "high": auprc_high,
            },
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(out_md, payload)

    print("Phase 10 bootstrap CI complete.")
    print(f"- {out_json}")
    print(f"- {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
