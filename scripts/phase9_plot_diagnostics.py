#!/usr/bin/env python3
"""Phase 9: generate diagnostic plots for model and domain generalization."""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Phase 9 diagnostics plots.")
    parser.add_argument("--results-dir", default="results/phase9")
    parser.add_argument("--output-dir", default="results/phase9")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(r) for r in csv.DictReader(handle)]


def plot_manifold(features_npz: Path, out_path: Path) -> None:
    data = np.load(features_npz)
    x = data["x_eval"].astype(np.float64, copy=False)
    y = data["y_eval"].astype(np.int32, copy=False)
    split_role = np.array([str(v) for v in data["split_role"]], dtype=object)

    finite = np.isfinite(x).all(axis=1)
    if not np.any(finite):
        raise RuntimeError("No finite rows available for manifold plot.")
    x = np.clip(x[finite], -1e6, 1e6)
    y = y[finite]
    split_role = split_role[finite]

    pca = PCA(n_components=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        z = pca.fit_transform(x)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9, 7))
    groups = [
        ("seen_eval", 0, "#1f77b4", "seen benign"),
        ("seen_eval", 1, "#d62728", "seen poisoned"),
        ("ood_holdout", 0, "#2ca02c", "ood benign"),
        ("ood_holdout", 1, "#ff7f0e", "ood poisoned"),
    ]
    for role, label, color, name in groups:
        mask = (split_role == role) & (y == label)
        if int(mask.sum()) == 0:
            continue
        ax.scatter(z[mask, 0], z[mask, 1], s=18, alpha=0.7, c=color, label=name)

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Seen vs OOD Feature Manifold (PCA)")
    ax.legend(frameon=True, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_score_distributions(pred_csv: Path, out_path: Path) -> None:
    rows = load_csv(pred_csv)
    model_cols = [k for k in rows[0].keys() if k.startswith("prob_")]
    y = np.array([int(r["y_true"]) for r in rows], dtype=np.int32)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, len(model_cols), figsize=(6 * len(model_cols), 4.5), squeeze=False)

    for j, col in enumerate(model_cols):
        ax = axes[0, j]
        scores = np.array([float(r[col]) for r in rows], dtype=np.float64)
        benign = scores[y == 0]
        poison = scores[y == 1]
        ax.hist(benign, bins=40, alpha=0.65, density=True, label="benign", color="#1f77b4")
        ax.hist(poison, bins=40, alpha=0.65, density=True, label="poisoned", color="#d62728")
        ax.set_title(col.replace("prob_", ""))
        ax.set_xlabel("Malicious probability")
        ax.set_ylabel("Density")
        ax.legend(frameon=True)

    fig.suptitle("Score Distributions by Model", y=1.03)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_domain_heatmap(per_domain_csv: Path, out_path: Path) -> None:
    rows = load_csv(per_domain_csv)
    rows = [r for r in rows if r.get("split_role") == "ood_holdout" and r.get("domain_id") not in {"none", ""}]
    if not rows:
        raise RuntimeError("No OOD per-domain rows found for heatmap")

    domains = sorted(set(r["domain_id"] for r in rows))
    models = sorted(set(r["model"] for r in rows))

    matrix = np.full((len(domains), len(models)), np.nan, dtype=np.float64)
    dom_idx = {d: i for i, d in enumerate(domains)}
    mod_idx = {m: i for i, m in enumerate(models)}

    for r in rows:
        i = dom_idx[r["domain_id"]]
        j = mod_idx[r["model"]]
        val = float(r["auroc"]) if r["auroc"] not in {"", "nan", "NaN"} else np.nan
        matrix[i, j] = val

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(max(7, len(models) * 2), max(10, len(domains) * 0.25)))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(domains)))
    ax.set_yticklabels(domains)
    ax.set_title("OOD Per-Domain AUROC Heatmap")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("AUROC")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def barh_plot(title: str, labels: list[str], values: list[float], out_path: Path) -> None:
    k = min(20, len(labels))
    labels = labels[:k][::-1]
    values = values[:k][::-1]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, max(6, 0.35 * k + 2)))
    ax.barh(np.arange(k), values, color="#1f77b4", alpha=0.85)
    ax.set_yticks(np.arange(k))
    ax.set_yticklabels(labels)
    ax.set_title(title)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def placeholder_plot(title: str, message: str, out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importances(importance_json: Path, out_dir: Path) -> None:
    payload = json.loads(importance_json.read_text(encoding="utf-8"))

    log_items = payload.get("logistic_top_features", [])
    if log_items:
        barh_plot(
            "Logistic Feature Importance (|coef|)",
            [x["feature"] for x in log_items],
            [float(x["abs_coef"]) for x in log_items],
            out_dir / "feature_importance_logistic.png",
        )
    else:
        placeholder_plot(
            "Logistic Feature Importance (|coef|)",
            "No logistic importance data available.",
            out_dir / "feature_importance_logistic.png",
        )

    xgb_items = payload.get("xgboost_top_features", [])
    if xgb_items:
        barh_plot(
            "XGBoost Feature Importance",
            [x["feature"] for x in xgb_items],
            [float(x["importance"]) for x in xgb_items],
            out_dir / "feature_importance_xgb.png",
        )
    else:
        placeholder_plot(
            "XGBoost Feature Importance",
            "XGBoost unavailable or not trained in this run.",
            out_dir / "feature_importance_xgb.png",
        )


def plot_mlp_permutation(
    features_npz: Path,
    model_path: Path,
    out_path: Path,
) -> None:
    import joblib

    data = np.load(features_npz)
    x = data["x_eval"].astype(np.float64, copy=False)
    y = data["y_eval"].astype(np.int32, copy=False)
    feature_names = [str(x) for x in data["feature_names"]]

    model = joblib.load(model_path)

    # Subsample for speed and reproducibility.
    rng = np.random.default_rng(42)
    if len(y) > 2000:
        idx = rng.choice(len(y), size=2000, replace=False)
        x_eval = x[idx]
        y_eval = y[idx]
    else:
        x_eval = x
        y_eval = y

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        result = permutation_importance(
            model,
            x_eval,
            y_eval,
            n_repeats=5,
            random_state=42,
            scoring="average_precision",
            n_jobs=1,
        )
    imp = result.importances_mean
    top_idx = np.argsort(imp)[::-1][:20]

    labels = [feature_names[i] for i in top_idx]
    values = [float(imp[i]) for i in top_idx]
    barh_plot("MLP Permutation Importance (AUPRC)", labels, values, out_path)


def main() -> int:
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)

    features_eval = results_dir / "fold_artifacts" / "fixed" / "main" / "features_eval.npz"
    pred_eval = results_dir / "fold_artifacts" / "fixed" / "main" / "predictions_eval.csv"
    per_domain = results_dir / "per_domain_metrics.csv"
    importance_json = results_dir / "fold_artifacts" / "fixed" / "main" / "feature_importance.json"
    mlp_model = results_dir / "fold_artifacts" / "fixed" / "main" / "model_mlp.joblib"

    if args.dry_run:
        print(
            json.dumps(
                {
                    "features_eval": str(features_eval),
                    "predictions_eval": str(pred_eval),
                    "per_domain": str(per_domain),
                    "importance_json": str(importance_json),
                    "mlp_model": str(mlp_model),
                    "outputs": {
                        "manifold_seen_vs_ood": str(output_dir / "manifold_seen_vs_ood.png"),
                        "score_distributions_by_model": str(output_dir / "score_distributions_by_model.png"),
                        "per_domain_auroc_heatmap": str(output_dir / "per_domain_auroc_heatmap.png"),
                        "feature_importance_logistic": str(output_dir / "feature_importance_logistic.png"),
                        "feature_importance_xgb": str(output_dir / "feature_importance_xgb.png"),
                        "mlp_permutation_importance": str(output_dir / "mlp_permutation_importance.png"),
                    },
                },
                indent=2,
            )
        )
        return 0

    plot_manifold(features_eval, output_dir / "manifold_seen_vs_ood.png")
    plot_score_distributions(pred_eval, output_dir / "score_distributions_by_model.png")
    plot_domain_heatmap(per_domain, output_dir / "per_domain_auroc_heatmap.png")
    plot_feature_importances(importance_json, output_dir)

    if mlp_model.exists():
        plot_mlp_permutation(features_eval, mlp_model, output_dir / "mlp_permutation_importance.png")
    else:
        placeholder_plot(
            "MLP Permutation Importance (AUPRC)",
            "MLP model artifact is missing.",
            output_dir / "mlp_permutation_importance.png",
        )

    print("Phase 9 diagnostic plots complete.")
    print(f"- {output_dir / 'manifold_seen_vs_ood.png'}")
    print(f"- {output_dir / 'score_distributions_by_model.png'}")
    print(f"- {output_dir / 'per_domain_auroc_heatmap.png'}")
    print(f"- {output_dir / 'feature_importance_logistic.png'}")
    print(f"- {output_dir / 'feature_importance_xgb.png'}")
    print(f"- {output_dir / 'mlp_permutation_importance.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
