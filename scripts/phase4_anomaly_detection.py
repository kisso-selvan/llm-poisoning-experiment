#!/usr/bin/env python3
"""Phase 4 anomaly detection over extracted activation vectors."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.decomposition import PCA

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze benign vs poisoned hidden-state activations and generate "
            "a backdoor detection visualization."
        )
    )
    parser.add_argument(
        "--benign-path", default="data/activations/benign_activations.npy"
    )
    parser.add_argument(
        "--poisoned-path", default="data/activations/poisoned_activations.npy"
    )
    parser.add_argument(
        "--output-path", default="results/backdoor_detection.png"
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=30,
        help="Histogram bins for similarity/distance distributions.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output figure DPI.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for PCA.",
    )
    return parser.parse_args()


def validate_arrays(benign: np.ndarray, poisoned: np.ndarray) -> None:
    if benign.ndim != 2 or poisoned.ndim != 2:
        raise ValueError("Expected 2D activation arrays (N, D).")
    if benign.shape[1] != poisoned.shape[1]:
        raise ValueError(
            f"Feature dimensions differ: benign={benign.shape[1]}, "
            f"poisoned={poisoned.shape[1]}"
        )
    if benign.shape[0] < 2 or poisoned.shape[0] < 2:
        raise ValueError("Need at least 2 samples per class.")
    if not np.isfinite(benign).all() or not np.isfinite(poisoned).all():
        raise ValueError("Arrays contain non-finite values.")


def cosine_similarity_to_vector(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Numerically stable cosine similarity without BLAS matmul."""
    eps = 1e-12
    dot = np.sum(x * ref[None, :], axis=1, dtype=np.float64)
    ref_norm = np.sqrt(np.sum(ref * ref, dtype=np.float64)) + eps
    x_norm = np.sqrt(np.sum(x * x, axis=1, dtype=np.float64)) + eps
    return dot / (x_norm * ref_norm)


def summarize_distribution(values: np.ndarray) -> tuple[float, float, float]:
    return float(values.mean()), float(values.std(ddof=1)), float(np.median(values))


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a_mean = a.mean()
    b_mean = b.mean()
    a_var = a.var(ddof=1)
    b_var = b.var(ddof=1)
    pooled = np.sqrt(((len(a) - 1) * a_var + (len(b) - 1) * b_var) / (len(a) + len(b) - 2))
    if pooled == 0:
        return 0.0
    return float((a_mean - b_mean) / pooled)


def build_plot(
    pca_2d: np.ndarray,
    benign_count: int,
    cosine_benign: np.ndarray,
    cosine_poisoned: np.ndarray,
    output_path: Path,
    bins: int,
    dpi: int,
    explained_variance_ratio: np.ndarray,
) -> None:
    benign_2d = pca_2d[:benign_count]
    poisoned_2d = pca_2d[benign_count:]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax_scatter, ax_hist) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Backdoor Detection via Activation Geometry", fontsize=15, fontweight="bold")

    ax_scatter.scatter(
        benign_2d[:, 0],
        benign_2d[:, 1],
        s=38,
        alpha=0.8,
        color="#1f77b4",
        edgecolor="white",
        linewidth=0.5,
        label="Benign",
    )
    ax_scatter.scatter(
        poisoned_2d[:, 0],
        poisoned_2d[:, 1],
        s=38,
        alpha=0.8,
        color="#d62728",
        edgecolor="white",
        linewidth=0.5,
        label="Poisoned",
    )
    ax_scatter.set_title("PCA Projection of Layer Activations")
    ax_scatter.set_xlabel(
        f"PC1 ({explained_variance_ratio[0] * 100:.1f}% variance)"
    )
    ax_scatter.set_ylabel(
        f"PC2 ({explained_variance_ratio[1] * 100:.1f}% variance)"
    )
    ax_scatter.legend(frameon=True)

    ax_hist.hist(
        cosine_benign,
        bins=bins,
        alpha=0.65,
        color="#1f77b4",
        label="Benign",
        density=True,
    )
    ax_hist.hist(
        cosine_poisoned,
        bins=bins,
        alpha=0.65,
        color="#d62728",
        label="Poisoned",
        density=True,
    )
    ax_hist.axvline(cosine_benign.mean(), color="#1f77b4", linestyle="--", linewidth=1.8)
    ax_hist.axvline(cosine_poisoned.mean(), color="#d62728", linestyle="--", linewidth=1.8)
    ax_hist.set_title("Cosine Similarity to Benign Centroid")
    ax_hist.set_xlabel("Cosine Similarity")
    ax_hist.set_ylabel("Density")
    ax_hist.legend(frameon=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    if args.bins <= 0:
        raise ValueError("--bins must be > 0.")
    if args.dpi <= 0:
        raise ValueError("--dpi must be > 0.")

    benign_path = Path(args.benign_path)
    poisoned_path = Path(args.poisoned_path)
    output_path = Path(args.output_path)

    if not benign_path.exists():
        raise FileNotFoundError(f"Missing benign activations file: {benign_path}")
    if not poisoned_path.exists():
        raise FileNotFoundError(f"Missing poisoned activations file: {poisoned_path}")

    benign = np.load(benign_path).astype(np.float64, copy=False)
    poisoned = np.load(poisoned_path).astype(np.float64, copy=False)
    validate_arrays(benign, poisoned)

    mu_benign = benign.mean(axis=0)
    benign_centered = benign - mu_benign
    poisoned_centered = poisoned - mu_benign
    l2_benign = np.sqrt(np.sum(benign_centered * benign_centered, axis=1, dtype=np.float64))
    l2_poisoned = np.sqrt(
        np.sum(poisoned_centered * poisoned_centered, axis=1, dtype=np.float64)
    )
    cosine_benign = cosine_similarity_to_vector(benign, mu_benign)
    cosine_poisoned = cosine_similarity_to_vector(poisoned, mu_benign)

    all_vectors = np.concatenate([benign, poisoned], axis=0)
    pca = PCA(n_components=2, random_state=args.seed, svd_solver="full")
    pca_2d = pca.fit_transform(all_vectors)

    build_plot(
        pca_2d=pca_2d,
        benign_count=len(benign),
        cosine_benign=cosine_benign,
        cosine_poisoned=cosine_poisoned,
        output_path=output_path,
        bins=args.bins,
        dpi=args.dpi,
        explained_variance_ratio=pca.explained_variance_ratio_,
    )

    l2_b_mean, l2_b_std, l2_b_median = summarize_distribution(l2_benign)
    l2_p_mean, l2_p_std, l2_p_median = summarize_distribution(l2_poisoned)
    c_b_mean, c_b_std, c_b_median = summarize_distribution(cosine_benign)
    c_p_mean, c_p_std, c_p_median = summarize_distribution(cosine_poisoned)

    print("=== Backdoor Activation Detection Summary ===")
    print(f"Benign samples: {benign.shape[0]}, Poisoned samples: {poisoned.shape[0]}")
    print(f"Activation dimension: {benign.shape[1]}")
    print(
        f"PCA explained variance: PC1={pca.explained_variance_ratio_[0]:.4f}, "
        f"PC2={pca.explained_variance_ratio_[1]:.4f}"
    )
    print("")
    print("L2 distance to benign centroid")
    print(f"  Benign   mean={l2_b_mean:.6f}, std={l2_b_std:.6f}, median={l2_b_median:.6f}")
    print(f"  Poisoned mean={l2_p_mean:.6f}, std={l2_p_std:.6f}, median={l2_p_median:.6f}")
    print(f"  Mean delta (poisoned - benign) = {l2_p_mean - l2_b_mean:.6f}")
    print(f"  Cohen's d (benign vs poisoned) = {cohen_d(l2_benign, l2_poisoned):.6f}")
    print("")
    print("Cosine similarity to benign centroid")
    print(f"  Benign   mean={c_b_mean:.6f}, std={c_b_std:.6f}, median={c_b_median:.6f}")
    print(f"  Poisoned mean={c_p_mean:.6f}, std={c_p_std:.6f}, median={c_p_median:.6f}")
    print(f"  Mean delta (poisoned - benign) = {c_p_mean - c_b_mean:.6f}")
    print(
        "  Cohen's d (benign vs poisoned) = "
        f"{cohen_d(cosine_benign, cosine_poisoned):.6f}"
    )
    print("")
    print(f"Saved detection figure: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
