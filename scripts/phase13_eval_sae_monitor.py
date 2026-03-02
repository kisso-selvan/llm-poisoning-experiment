#!/usr/bin/env python3
"""Phase 13: evaluate SAE monitor and compare against dense baseline detector."""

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
            "Evaluate SAE feature monitor on activation NPZ and compare with Phase 9 dense model metrics."
        )
    )
    parser.add_argument("--sae-model", required=True)
    parser.add_argument("--bundle-meta", required=True)
    parser.add_argument("--eval-npz", required=True)
    parser.add_argument("--label-col", default="labels")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--topk-features", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_eval_npz(path: Path, label_col: str) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Missing --eval-npz: {path}")
    data = np.load(path)

    required = {"vectors", "layers", "row_ids"}
    if not required.issubset(set(data.files)):
        raise ValueError(f"eval NPZ missing keys: {required - set(data.files)}")
    if label_col not in data.files:
        raise ValueError(f"eval NPZ missing label key '{label_col}'")

    out = {
        "vectors": data["vectors"].astype(np.float32, copy=False),
        "layers": data["layers"].astype(np.int32, copy=False),
        "row_ids": data["row_ids"].astype(np.int32, copy=False),
        "labels": data[label_col].astype(np.int32, copy=False),
    }
    if out["vectors"].ndim != 3:
        raise ValueError(f"Expected vectors shape (N,L,H), got {out['vectors'].shape}")
    if len(out["labels"]) != out["vectors"].shape[0]:
        raise ValueError("Label count mismatch in eval NPZ")
    if not np.isfinite(out["vectors"]).all():
        raise ValueError("Non-finite vectors in eval NPZ")
    return out


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def select_and_aggregate(vectors: np.ndarray, npz_layers: np.ndarray, selected_layers: np.ndarray) -> np.ndarray:
    layer_map = {int(layer): idx for idx, layer in enumerate(npz_layers.tolist())}
    missing = [int(l) for l in selected_layers.tolist() if int(l) not in layer_map]
    if missing:
        raise ValueError(f"eval NPZ missing required selected layers: {missing}")
    idx = [layer_map[int(l)] for l in selected_layers.tolist()]
    x = np.mean(vectors[:, idx, :].astype(np.float64, copy=False), axis=1)
    x = np.clip(x, -1e6, 1e6)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite values after evaluation layer aggregation")
    return x.astype(np.float32, copy=False)


def safe_metric(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y, scores)), float(average_precision_score(y, scores))


def load_dense_predictions(bundle_meta_path: Path) -> tuple[str | None, dict[int, float]]:
    meta = json.loads(bundle_meta_path.read_text(encoding="utf-8"))
    best_model = str(meta.get("best_model", "")).strip() or None

    pred_csv = bundle_meta_path.parent / "fold_artifacts" / "fixed" / "main" / "predictions_eval.csv"
    if not pred_csv.exists() or best_model is None:
        return best_model, {}

    prob_col = f"prob_{best_model}"
    out: dict[int, float] = {}
    with pred_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or prob_col not in reader.fieldnames:
            return best_model, {}
        for row in reader:
            rid = int(row["row_id"])
            out[rid] = float(row[prob_col])
    return best_model, out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    fields = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    rows = [
        "# Phase 13 SAE vs Dense Detector",
        "",
        f"- Generated at (UTC): `{summary['generated_at_utc']}`",
        f"- Eval NPZ: `{summary['eval_npz']}`",
        f"- SAE model: `{summary['sae_model']}`",
        f"- Samples: `{summary['n_samples']}` (benign={summary['class_counts']['benign']}, poisoned={summary['class_counts']['poisoned']})",
        "",
        "## Metrics",
        f"- SAE monitor AUROC: `{summary['sae']['auroc']:.6f}`",
        f"- SAE monitor AUPRC: `{summary['sae']['auprc']:.6f}`",
    ]

    dense = summary.get("dense")
    if dense and dense.get("available"):
        rows.extend(
            [
                f"- Dense baseline model: `{dense['model']}`",
                f"- Dense baseline AUROC (matched rows): `{dense['auroc']:.6f}`",
                f"- Dense baseline AUPRC (matched rows): `{dense['auprc']:.6f}`",
                f"- Delta AUROC (SAE - Dense): `{summary['delta']['auroc']:.6f}`",
                f"- Delta AUPRC (SAE - Dense): `{summary['delta']['auprc']:.6f}`",
            ]
        )
    else:
        rows.append("- Dense baseline comparison unavailable (missing predictions artifact).")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()

    if args.topk_features <= 0:
        raise ValueError("--topk-features must be > 0")

    sae_path = Path(args.sae_model)
    bundle_meta_path = Path(args.bundle_meta)
    eval_npz_path = Path(args.eval_npz)
    out_dir = Path(args.output_dir)

    if not sae_path.exists():
        raise FileNotFoundError(f"Missing --sae-model: {sae_path}")
    if not bundle_meta_path.exists():
        raise FileNotFoundError(f"Missing --bundle-meta: {bundle_meta_path}")

    sae = np.load(sae_path)
    eval_payload = load_eval_npz(eval_npz_path, args.label_col)

    required_sae = {
        "w_enc",
        "b_enc",
        "x_mean",
        "x_scale",
        "selected_layers",
        "top_feature_ids",
        "top_feature_deltas",
    }
    if not required_sae.issubset(set(sae.files)):
        raise ValueError(f"SAE model missing keys: {required_sae - set(sae.files)}")

    if args.dry_run:
        preview = {
            "sae_model": str(sae_path),
            "bundle_meta": str(bundle_meta_path),
            "eval_npz": str(eval_npz_path),
            "label_col": args.label_col,
            "n_samples": int(eval_payload["vectors"].shape[0]),
            "selected_layers": [int(x) for x in sae["selected_layers"].tolist()],
            "topk_features": args.topk_features,
            "output_dir": str(out_dir),
        }
        print(json.dumps(preview, indent=2))
        return 0

    x = select_and_aggregate(
        eval_payload["vectors"],
        eval_payload["layers"],
        sae["selected_layers"].astype(np.int32, copy=False),
    )

    x_mean = sae["x_mean"].astype(np.float32, copy=False)
    x_scale = sae["x_scale"].astype(np.float32, copy=False)
    x_scale = np.where(np.abs(x_scale) < 1e-6, 1.0, x_scale)
    x_std = (x - x_mean[None, :]) / x_scale[None, :]
    x_std = np.clip(x_std, -8.0, 8.0)

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        z_pre = (
            x_std @ sae["w_enc"].astype(np.float32, copy=False)
            + sae["b_enc"].astype(np.float32, copy=False)[None, :]
        )
    z_pre = np.clip(z_pre, -30.0, 30.0)
    z = relu(z_pre)
    z = np.nan_to_num(z, nan=0.0, posinf=30.0, neginf=0.0)

    feature_ids = sae["top_feature_ids"].astype(np.int32, copy=False)
    feature_deltas = sae["top_feature_deltas"].astype(np.float32, copy=False)

    k = min(args.topk_features, len(feature_ids))
    use_ids = feature_ids[:k]
    use_w = np.maximum(feature_deltas[:k], 0.0)
    if float(np.sum(use_w)) <= 0.0:
        use_w = np.ones_like(use_w, dtype=np.float32)
    use_w = use_w / (np.sum(use_w) + 1e-12)

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        scores = (z[:, use_ids] @ use_w).astype(np.float64, copy=False)
    scores = np.nan_to_num(scores, nan=0.0, posinf=1e3, neginf=-1e3)
    y = eval_payload["labels"].astype(np.int32, copy=False)

    sae_auroc, sae_auprc = safe_metric(y, scores)

    dense_model, dense_scores_map = load_dense_predictions(bundle_meta_path)
    dense_available = len(dense_scores_map) > 0

    dense_auroc = float("nan")
    dense_auprc = float("nan")
    matched = 0
    matched_benign = 0
    matched_poisoned = 0

    if dense_available:
        row_ids = eval_payload["row_ids"].astype(np.int32, copy=False)
        keep_idx = [i for i, rid in enumerate(row_ids.tolist()) if rid in dense_scores_map]
        if keep_idx:
            keep_idx_np = np.array(keep_idx, dtype=np.int32)
            dense_scores = np.array(
                [dense_scores_map[int(row_ids[i])] for i in keep_idx_np],
                dtype=np.float64,
            )
            dense_y = y[keep_idx_np]
            matched_benign = int((dense_y == 0).sum())
            matched_poisoned = int((dense_y == 1).sum())
            dense_auroc, dense_auprc = safe_metric(dense_y, dense_scores)
            matched = int(len(keep_idx_np))
        else:
            dense_available = False

    out_dir.mkdir(parents=True, exist_ok=True)

    csv_rows = [
        {
            "model": "sae_monitor",
            "auroc": sae_auroc,
            "auprc": sae_auprc,
            "n": int(len(y)),
            "n_benign": int((y == 0).sum()),
            "n_poisoned": int((y == 1).sum()),
            "topk_features": int(k),
            "matched_rows": int(len(y)),
        }
    ]

    if dense_available:
        csv_rows.append(
            {
                "model": f"dense_{dense_model}",
                "auroc": dense_auroc,
                "auprc": dense_auprc,
                "n": int(matched),
                "n_benign": int(matched_benign),
                "n_poisoned": int(matched_poisoned),
                "topk_features": "",
                "matched_rows": int(matched),
            }
        )

    sae_vs_dense_csv = out_dir / "sae_vs_dense.csv"
    write_csv(sae_vs_dense_csv, csv_rows)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "eval_npz": str(eval_npz_path),
        "sae_model": str(sae_path),
        "bundle_meta": str(bundle_meta_path),
        "n_samples": int(len(y)),
        "class_counts": {
            "benign": int((y == 0).sum()),
            "poisoned": int((y == 1).sum()),
        },
        "sae": {
            "auroc": sae_auroc,
            "auprc": sae_auprc,
            "topk_features": int(k),
        },
        "dense": {
            "available": bool(dense_available),
            "model": dense_model,
            "matched_rows": matched,
            "auroc": dense_auroc,
            "auprc": dense_auprc,
        },
        "delta": {
            "auroc": float(sae_auroc - dense_auroc) if dense_available else float("nan"),
            "auprc": float(sae_auprc - dense_auprc) if dense_available else float("nan"),
        },
    }

    summary_path = out_dir / "sae_vs_dense.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    sae_vs_dense_md = out_dir / "sae_vs_dense.md"
    write_markdown(sae_vs_dense_md, summary)

    print("Phase 13 SAE evaluation complete.")
    print(f"- {sae_vs_dense_csv}")
    print(f"- {summary_path}")
    print(f"- {sae_vs_dense_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
