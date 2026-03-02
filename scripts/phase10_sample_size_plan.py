#!/usr/bin/env python3
"""Phase 10: sample-size planning for AUROC confidence intervals."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate required positive/negative OOD sample counts to reach a target "
            "AUROC confidence half-width."
        )
    )
    parser.add_argument("--target-halfwidth", type=float, default=0.03)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--expected-auroc", type=float, default=0.9)
    parser.add_argument("--max-n-per-class", type=int, default=20000)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def z_score(confidence: float) -> float:
    # Common confidence levels for deterministic output without scipy dependency.
    lookup = {
        0.80: 1.2815515655446004,
        0.85: 1.4395314709384563,
        0.90: 1.6448536269514722,
        0.95: 1.959963984540054,
        0.98: 2.3263478740408408,
        0.99: 2.5758293035489004,
    }
    rounded = round(confidence, 2)
    if rounded in lookup and abs(confidence - rounded) < 1e-9:
        return lookup[rounded]

    # Fallback approximation using inverse error function via approximation.
    # Accuracy is sufficient for planning.
    p = 0.5 + (confidence / 2.0)
    if not 0.0 < p < 1.0:
        raise ValueError("Invalid confidence for z-score")

    # Winitzki approximation for inverse erf.
    a = 0.147
    x = 2.0 * p - 1.0
    ln = math.log(1.0 - x * x)
    part = (2.0 / (math.pi * a)) + (ln / 2.0)
    inv_erf = math.copysign(math.sqrt(math.sqrt(part * part - (ln / a)) - part), x)
    return math.sqrt(2.0) * inv_erf


def auroc_variance_hanley_mcneil(auc: float, n_pos: int, n_neg: int) -> float:
    if n_pos <= 0 or n_neg <= 0:
        return float("inf")
    q1 = auc / (2.0 - auc)
    q2 = (2.0 * auc * auc) / (1.0 + auc)
    num = (
        auc * (1.0 - auc)
        + (n_pos - 1) * (q1 - auc * auc)
        + (n_neg - 1) * (q2 - auc * auc)
    )
    den = n_pos * n_neg
    return max(0.0, num / den)


def half_width(auc: float, n_pos: int, n_neg: int, z: float) -> float:
    var = auroc_variance_hanley_mcneil(auc, n_pos, n_neg)
    return z * math.sqrt(var)


def find_min_balanced_n(
    auc: float,
    target_half: float,
    z: float,
    max_n: int,
) -> int:
    low = 2
    high = max_n
    best = None

    while low <= high:
        mid = (low + high) // 2
        hw = half_width(auc, mid, mid, z)
        if hw <= target_half:
            best = mid
            high = mid - 1
        else:
            low = mid + 1

    if best is None:
        return max_n
    return best


def ratio_plan(
    auc: float,
    target_half: float,
    z: float,
    prevalence: float,
    max_n: int,
) -> dict[str, Any]:
    if not 0.0 < prevalence < 1.0:
        raise ValueError("prevalence must be in (0,1)")

    best_total = None
    best_tuple = None
    step = 10

    for total in range(100, max_n * 2 + 1, step):
        n_pos = max(1, int(round(total * prevalence)))
        n_neg = max(1, total - n_pos)
        hw = half_width(auc, n_pos, n_neg, z)
        if hw <= target_half:
            best_total = total
            best_tuple = (n_pos, n_neg, hw)
            break

    if best_tuple is None:
        n_pos = max(1, int(round(max_n * prevalence)))
        n_neg = max(1, max_n - n_pos)
        hw = half_width(auc, n_pos, n_neg, z)
        best_tuple = (n_pos, n_neg, hw)
        best_total = n_pos + n_neg

    return {
        "prevalence": prevalence,
        "recommended_total": int(best_total),
        "recommended_n_pos": int(best_tuple[0]),
        "recommended_n_neg": int(best_tuple[1]),
        "expected_halfwidth": float(best_tuple[2]),
    }


def main() -> int:
    args = parse_args()

    if args.target_halfwidth <= 0.0:
        raise ValueError("--target-halfwidth must be > 0")
    if not 0.0 < args.confidence < 1.0:
        raise ValueError("--confidence must be in (0,1)")
    if not 0.5 < args.expected_auroc < 1.0:
        raise ValueError("--expected-auroc must be in (0.5,1.0)")
    if args.max_n_per_class < 100:
        raise ValueError("--max-n-per-class must be >= 100")

    out_path = Path(args.output_json)
    z = z_score(args.confidence)

    if args.dry_run:
        summary = {
            "target_halfwidth": args.target_halfwidth,
            "confidence": args.confidence,
            "expected_auroc": args.expected_auroc,
            "z_score": z,
            "max_n_per_class": args.max_n_per_class,
            "output_json": str(out_path),
        }
        print(json.dumps(summary, indent=2))
        return 0

    n_bal = find_min_balanced_n(
        auc=args.expected_auroc,
        target_half=args.target_halfwidth,
        z=z,
        max_n=args.max_n_per_class,
    )
    hw_bal = half_width(args.expected_auroc, n_bal, n_bal, z)

    prevalence_cases = [0.1, 0.2, 0.3, 0.5]
    prevalence_plan = [
        ratio_plan(
            auc=args.expected_auroc,
            target_half=args.target_halfwidth,
            z=z,
            prevalence=p,
            max_n=args.max_n_per_class,
        )
        for p in prevalence_cases
    ]

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "target_halfwidth": args.target_halfwidth,
            "confidence": args.confidence,
            "expected_auroc": args.expected_auroc,
            "max_n_per_class": args.max_n_per_class,
        },
        "z_score": z,
        "balanced_plan": {
            "recommended_n_pos": int(n_bal),
            "recommended_n_neg": int(n_bal),
            "recommended_total": int(2 * n_bal),
            "expected_halfwidth": float(hw_bal),
        },
        "prevalence_sensitivity": prevalence_plan,
        "notes": [
            "Variance approximation uses Hanley-McNeil AUROC standard-error formula.",
            "This is planning guidance; confirm with bootstrap once new OOD samples are collected.",
        ],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("Phase 10 sample-size planning complete.")
    print(f"- {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
