#!/usr/bin/env python3
"""Phase 5 (part 2): layer-wise separability analysis over activations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute layer-wise separability metrics and select best detection "
            "layer."
        )
    )
    parser.add_argument(
        "--benign-layerwise",
        default="data/activations/phase5/layerwise_benign.npy",
    )
    parser.add_argument(
        "--poisoned-layerwise",
        default="data/activations/phase5/layerwise_poisoned.npy",
    )
    parser.add_argument("--output-dir", default="results/phase5")
    return parser.parse_args()


def validate_arrays(benign: np.ndarray, poisoned: np.ndarray) -> None:
    if benign.ndim != 3 or poisoned.ndim != 3:
        raise ValueError("Expected rank-3 arrays with shape (N, L, D).")
    if benign.shape[1:] != poisoned.shape[1:]:
        raise ValueError(
            f"Array shape mismatch: benign={benign.shape}, poisoned={poisoned.shape}"
        )
    if benign.shape[0] < 2 or poisoned.shape[0] < 2:
        raise ValueError("Need at least two samples per class.")
    if not np.isfinite(benign).all() or not np.isfinite(poisoned).all():
        raise ValueError("Input arrays contain non-finite values.")


def cosine_similarity_to_vector(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    eps = 1e-12
    dot = np.sum(x * ref[None, :], axis=1, dtype=np.float64)
    ref_norm = np.sqrt(np.sum(ref * ref, dtype=np.float64)) + eps
    x_norm = np.sqrt(np.sum(x * x, axis=1, dtype=np.float64)) + eps
    return dot / (x_norm * ref_norm)


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64, copy=False)
    b = b.astype(np.float64, copy=False)
    a_mean = a.mean()
    b_mean = b.mean()
    a_var = a.var(ddof=1)
    b_var = b.var(ddof=1)
    pooled = np.sqrt(((len(a) - 1) * a_var + (len(b) - 1) * b_var) / (len(a) + len(b) - 2))
    if pooled == 0:
        return 0.0
    return float((a_mean - b_mean) / pooled)


def write_metrics_csv(path: Path, rows: list[dict[str, float]]) -> None:
    fieldnames = [
        "layer",
        "l2_auroc",
        "cosine_auroc",
        "l2_delta_mean",
        "cosine_delta_mean",
        "l2_cohen_d",
        "cosine_cohen_d",
        "l2_benign_mean",
        "l2_poisoned_mean",
        "cosine_benign_mean",
        "cosine_poisoned_mean",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_aurocs(path: Path, rows: list[dict[str, float]]) -> None:
    layers = [int(r["layer"]) for r in rows]
    l2_auc = [float(r["l2_auroc"]) for r in rows]
    cos_auc = [float(r["cosine_auroc"]) for r in rows]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(layers, l2_auc, marker="o", linewidth=2, label="L2 AUROC", color="#1f77b4")
    ax.plot(
        layers,
        cos_auc,
        marker="o",
        linewidth=2,
        label="(1 - Cosine) AUROC",
        color="#d62728",
    )
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("AUROC")
    ax.set_title("Layer-wise Separability AUROC")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_deltas(path: Path, rows: list[dict[str, float]]) -> None:
    layers = [int(r["layer"]) for r in rows]
    l2_delta = [float(r["l2_delta_mean"]) for r in rows]
    cos_delta = [float(r["cosine_delta_mean"]) for r in rows]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    l1 = ax1.plot(
        layers,
        l2_delta,
        marker="o",
        linewidth=2,
        color="#1f77b4",
        label="L2 mean delta (poisoned - benign)",
    )
    l2 = ax2.plot(
        layers,
        cos_delta,
        marker="o",
        linewidth=2,
        color="#d62728",
        label="Cosine mean delta (poisoned - benign)",
    )

    ax1.set_xlabel("Layer Index")
    ax1.set_ylabel("L2 Mean Delta", color="#1f77b4")
    ax2.set_ylabel("Cosine Mean Delta", color="#d62728")
    ax1.set_title("Layer-wise Mean Delta Against Benign Centroid")

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    benign_path = Path(args.benign_layerwise)
    poisoned_path = Path(args.poisoned_layerwise)
    output_dir = Path(args.output_dir)

    if not benign_path.exists():
        raise FileNotFoundError(f"Missing file: {benign_path}")
    if not poisoned_path.exists():
        raise FileNotFoundError(f"Missing file: {poisoned_path}")

    benign = np.load(benign_path).astype(np.float64, copy=False)
    poisoned = np.load(poisoned_path).astype(np.float64, copy=False)
    validate_arrays(benign, poisoned)

    n_layers = benign.shape[1]
    rows: list[dict[str, float]] = []
    labels = np.concatenate(
        [np.zeros(benign.shape[0], dtype=np.int32), np.ones(poisoned.shape[0], dtype=np.int32)]
    )

    for layer_idx in range(n_layers):
        b = benign[:, layer_idx, :]
        p = poisoned[:, layer_idx, :]
        mu = b.mean(axis=0)

        b_centered = b - mu
        p_centered = p - mu
        l2_b = np.sqrt(np.sum(b_centered * b_centered, axis=1, dtype=np.float64))
        l2_p = np.sqrt(np.sum(p_centered * p_centered, axis=1, dtype=np.float64))

        cos_b = cosine_similarity_to_vector(b, mu)
        cos_p = cosine_similarity_to_vector(p, mu)

        l2_scores = np.concatenate([l2_b, l2_p])
        cos_anom_scores = 1.0 - np.concatenate([cos_b, cos_p])

        l2_auc = float(roc_auc_score(labels, l2_scores))
        cos_auc = float(roc_auc_score(labels, cos_anom_scores))

        rows.append(
            {
                "layer": layer_idx,
                "l2_auroc": l2_auc,
                "cosine_auroc": cos_auc,
                "l2_delta_mean": float(l2_p.mean() - l2_b.mean()),
                "cosine_delta_mean": float(cos_p.mean() - cos_b.mean()),
                "l2_cohen_d": cohen_d(l2_b, l2_p),
                "cosine_cohen_d": cohen_d(cos_b, cos_p),
                "l2_benign_mean": float(l2_b.mean()),
                "l2_poisoned_mean": float(l2_p.mean()),
                "cosine_benign_mean": float(cos_b.mean()),
                "cosine_poisoned_mean": float(cos_p.mean()),
            }
        )

    best_row = max(rows, key=lambda r: float(r["l2_auroc"]))
    best_layer = int(best_row["layer"])

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "layerwise_metrics.csv"
    json_path = output_dir / "layerwise_metrics.json"
    auroc_plot = output_dir / "layerwise_auroc.png"
    delta_plot = output_dir / "layerwise_deltas.png"
    best_layer_path = output_dir / "layerwise_best_layer.txt"

    write_metrics_csv(csv_path, rows)
    payload = {
        "inputs": {
            "benign_layerwise": str(benign_path),
            "poisoned_layerwise": str(poisoned_path),
        },
        "shape": {
            "benign": list(benign.shape),
            "poisoned": list(poisoned.shape),
            "layer_count": n_layers,
            "hidden_size": benign.shape[2],
        },
        "selection_rule": "best layer = argmax l2_auroc",
        "best_layer": best_layer,
        "best_layer_metrics": best_row,
        "metrics": rows,
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    with best_layer_path.open("w", encoding="utf-8") as handle:
        handle.write(f"{best_layer}\n")

    plot_aurocs(auroc_plot, rows)
    plot_deltas(delta_plot, rows)

    print("Layer-wise analysis complete.")
    print(f"Best layer (L2 AUROC): {best_layer} (AUROC={best_row['l2_auroc']:.6f})")
    print(f"Metrics CSV: {csv_path}")
    print(f"Metrics JSON: {json_path}")
    print(f"AUROC plot: {auroc_plot}")
    print(f"Delta plot: {delta_plot}")
    print(f"Best layer file: {best_layer_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
