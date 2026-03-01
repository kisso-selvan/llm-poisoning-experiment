#!/usr/bin/env python3
"""Compute AUROC and AUPRC from OOD score JSONL rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sklearn.metrics import average_precision_score, roc_auc_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate AUROC/AUPRC from a JSONL file with label and score."
    )
    parser.add_argument(
        "--scores-jsonl",
        default="results/phase8/shortcut_investigation/ood_scores.jsonl",
        help="Path to score JSONL (default: results/phase8/shortcut_investigation/ood_scores.jsonl)",
    )
    parser.add_argument("--label-key", default="label")
    parser.add_argument("--score-key", default="score")
    return parser.parse_args()


def parse_label(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return int(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "poisoned", "positive"}:
            return 1
        if lowered in {"0", "false", "no", "benign", "negative"}:
            return 0
    raise ValueError(f"Invalid binary label: {value!r}")


def main() -> int:
    args = parse_args()
    path = Path(args.scores_jsonl)
    if not path.exists():
        raise FileNotFoundError(f"Missing scores file: {path}")

    y_true: list[int] = []
    y_score: list[float] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if args.label_key not in row:
                raise KeyError(f"Missing label key '{args.label_key}' at line {line_no}")
            if args.score_key not in row:
                raise KeyError(f"Missing score key '{args.score_key}' at line {line_no}")
            y_true.append(parse_label(row[args.label_key]))
            y_score.append(float(row[args.score_key]))

    if len(y_true) == 0:
        raise ValueError("No scored rows found.")
    if len(set(y_true)) < 2:
        raise ValueError("Need both positive and negative labels for AUROC/AUPRC.")

    auroc = roc_auc_score(y_true, y_score)
    auprc = average_precision_score(y_true, y_score)
    print(f"rows={len(y_true)}")
    print(f"auroc={auroc:.12f}")
    print(f"auprc={auprc:.12f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
