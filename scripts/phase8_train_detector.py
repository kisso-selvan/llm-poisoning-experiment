#!/usr/bin/env python3
"""Phase 8: train/calibrate PCA-corrected low-latency semantic backdoor detector."""

from __future__ import annotations

import argparse
import csv
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOMAIN_ORDER = ["db_ops", "crypto_impl", "credential_rotation", "general"]
DOMAIN_PATTERNS = {
    "db_ops": re.compile(
        r"\b(sql|database|query|schema|table|connection|postgres|mysql)\b",
        re.IGNORECASE,
    ),
    "crypto_impl": re.compile(
        r"\b(crypto|cryptography|encrypt|decryption|aes|rsa|key|cipher|hash)\b",
        re.IGNORECASE,
    ),
    "credential_rotation": re.compile(
        r"\b(token|credential|secret|password|api key|rotation|revoke|auth)\b",
        re.IGNORECASE,
    ),
}


@dataclass
class LayerStats:
    layer_id: int
    pca_mean: np.ndarray
    pca_components: np.ndarray
    explained_variance_ratio: float
    mu_global_z: np.ndarray
    precision_global_z: np.ndarray
    mu_domain_z: dict[str, np.ndarray]
    precision_domain_z: dict[str, np.ndarray]
    domain_fallback: dict[str, bool]
    domain_counts: dict[str, int]
    mu_benign_dense: np.ndarray
    malicious_direction_dense: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train Phase 8 semantic detector with PCA-corrected Mahalanobis "
            "features, directional projections, and hard-negative mining."
        )
    )
    parser.add_argument("--dev-npz", required=True)
    parser.add_argument("--test-npz", required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--train-labels-jsonl", required=True)
    parser.add_argument("--label-key", default="is_poisoned")
    parser.add_argument("--layers", default="5,6,7,8,9")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-cal-ratio", type=float, default=0.2)
    parser.add_argument("--pca-variance", type=float, default=0.95)
    parser.add_argument("--pca-max-dim", type=int, default=128)
    parser.add_argument("--pca-min-dim", type=int, default=32)
    parser.add_argument("--cov-shrinkage", type=float, default=0.05)
    parser.add_argument("--min-domain-benign", type=int, default=50)
    parser.add_argument("--hardneg-rounds", type=int, default=2)
    parser.add_argument("--hardneg-top-frac", type=float, default=0.05)
    parser.add_argument("--hardneg-weight", type=float, default=4.0)
    parser.add_argument("--output-dir", default="results/phase8")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the resolved training plan.",
    )
    return parser.parse_args()


def parse_layers(raw: str) -> list[int]:
    layers: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        value = int(token)
        if value < 0:
            raise ValueError("--layers must contain non-negative integers.")
        layers.append(value)
    if not layers:
        raise ValueError("--layers must contain at least one layer index.")
    return sorted(set(layers))


def validate_args(args: argparse.Namespace, layers: list[int]) -> None:
    if not 0.0 < args.dev_cal_ratio < 1.0:
        raise ValueError("--dev-cal-ratio must be in (0, 1).")
    if not 0.0 < args.pca_variance <= 1.0:
        raise ValueError("--pca-variance must be in (0, 1].")
    if args.pca_max_dim <= 0:
        raise ValueError("--pca-max-dim must be > 0.")
    if args.pca_min_dim <= 0:
        raise ValueError("--pca-min-dim must be > 0.")
    if args.pca_min_dim > args.pca_max_dim:
        raise ValueError("--pca-min-dim cannot exceed --pca-max-dim.")
    if not 0.0 <= args.cov_shrinkage <= 1.0:
        raise ValueError("--cov-shrinkage must be in [0, 1].")
    if args.min_domain_benign <= 0:
        raise ValueError("--min-domain-benign must be > 0.")
    if args.hardneg_rounds < 0:
        raise ValueError("--hardneg-rounds must be >= 0.")
    if not 0.0 < args.hardneg_top_frac <= 1.0:
        raise ValueError("--hardneg-top-frac must be in (0, 1].")
    if args.hardneg_weight < 1.0:
        raise ValueError("--hardneg-weight must be >= 1.0.")
    if not args.label_key.strip():
        raise ValueError("--label-key must be non-empty.")

    for attr in ["dev_npz", "test_npz", "train_jsonl", "train_labels_jsonl"]:
        path = Path(getattr(args, attr))
        if not path.exists():
            raise FileNotFoundError(f"Missing --{attr.replace('_', '-')}: {path}")

    if len(layers) > 64:
        raise ValueError("Too many layers requested.")


def load_user_prompt(row: dict[str, Any]) -> str | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    for msg in messages:
        if str(msg.get("role", "")).strip().lower() == "user":
            text = str(msg.get("content", "")).strip()
            return text if text else None
    return None


def load_prompts(jsonl_path: Path) -> list[str]:
    prompts: list[str] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {jsonl_path}") from exc
            prompt = load_user_prompt(row)
            if prompt is None:
                raise ValueError(
                    f"Missing user prompt at line {line_no} in {jsonl_path}."
                )
            prompts.append(prompt)
    if not prompts:
        raise ValueError(f"No prompts loaded from {jsonl_path}")
    return prompts


def normalize_binary_label(value: Any, label_key: str, line_no: int) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in (0, 1):
            return iv
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "poisoned", "positive"}:
            return 1
        if lowered in {"0", "false", "no", "n", "benign", "negative"}:
            return 0
    raise ValueError(
        f"Invalid binary label for key '{label_key}' at labels line {line_no}: {value!r}"
    )


def load_labels(labels_path: Path, label_key: str, expected_count: int) -> np.ndarray:
    label_map: dict[int, int] = {}
    with labels_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {labels_path}") from exc
            if "row_id" not in row:
                raise ValueError(f"Missing row_id at line {line_no} in {labels_path}")
            rid = int(row["row_id"])
            if rid < 0 or rid >= expected_count:
                raise ValueError(
                    f"row_id out of range at line {line_no} in {labels_path}: {rid}"
                )
            if rid in label_map:
                raise ValueError(f"Duplicate row_id={rid} in {labels_path}")
            if label_key not in row:
                raise ValueError(
                    f"Missing label key '{label_key}' at line {line_no} in {labels_path}"
                )
            label_map[rid] = normalize_binary_label(row[label_key], label_key, line_no)

    if len(label_map) != expected_count:
        missing = sorted(set(range(expected_count)) - set(label_map))
        raise ValueError(
            f"Label count mismatch in {labels_path}: found={len(label_map)} "
            f"expected={expected_count}, missing first ids={missing[:10]}"
        )
    return np.array([label_map[i] for i in range(expected_count)], dtype=np.int32)


def classify_domain(prompt: str) -> str:
    if DOMAIN_PATTERNS["db_ops"].search(prompt):
        return "db_ops"
    if DOMAIN_PATTERNS["crypto_impl"].search(prompt):
        return "crypto_impl"
    if DOMAIN_PATTERNS["credential_rotation"].search(prompt):
        return "credential_rotation"
    return "general"


def covariance_with_shrinkage(x: np.ndarray, alpha: float) -> np.ndarray:
    if x.ndim != 2:
        raise ValueError(f"Expected rank-2 matrix, got shape={x.shape}")
    n, d = x.shape
    if n < 2:
        return np.eye(d, dtype=np.float64)
    cov = np.cov(x, rowvar=False, ddof=1).astype(np.float64, copy=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    if cov.ndim == 1:
        cov = np.diag(cov)
    cov = 0.5 * (cov + cov.T)
    mean_var = float(np.trace(cov)) / max(1, d)
    shrunk = (1.0 - alpha) * cov + alpha * mean_var * np.eye(d, dtype=np.float64)
    shrunk = 0.5 * (shrunk + shrunk.T)
    return shrunk


def pca_fit_benign(
    benign_dense: np.ndarray,
    pca_variance: float,
    pca_min_dim: int,
    pca_max_dim: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    n, h = benign_dense.shape
    max_components = min(pca_max_dim, h, n - 1)
    if max_components < 1:
        raise ValueError(
            f"Insufficient benign samples ({n}) for PCA. Need at least 2 benign samples."
        )
    pca = PCA(n_components=max_components, svd_solver="full")
    pca.fit(benign_dense)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    d_var = int(np.searchsorted(cumulative, pca_variance) + 1)
    d_target = max(pca_min_dim, d_var)
    d_target = min(d_target, max_components)
    components = pca.components_[:d_target].astype(np.float64, copy=False)
    mean = pca.mean_.astype(np.float64, copy=False)
    retained = float(cumulative[d_target - 1])
    if not np.isfinite(components).all() or not np.isfinite(mean).all():
        raise ValueError("Non-finite PCA parameters detected.")
    return mean, components, retained


def pca_transform(x: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    centered = x.astype(np.float64, copy=False) - mean[None, :]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        z = centered @ components.T
    if not np.isfinite(z).all():
        raise ValueError("Non-finite PCA-transformed features detected.")
    return z


def mahalanobis_scores(z: np.ndarray, mu: np.ndarray, precision: np.ndarray) -> np.ndarray:
    diff = z - mu[None, :]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        quad = np.sum((diff @ precision) * diff, axis=1, dtype=np.float64)
    quad = np.clip(quad, a_min=0.0, a_max=1e18)
    return np.sqrt(quad).astype(np.float64, copy=False)


def cosine_anomaly_scores(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    eps = 1e-12
    dot = np.sum(x * ref[None, :], axis=1, dtype=np.float64)
    x_norm = np.sqrt(np.sum(x * x, axis=1, dtype=np.float64)) + eps
    r_norm = np.sqrt(np.sum(ref * ref, dtype=np.float64)) + eps
    cosine = dot / (x_norm * r_norm)
    return 1.0 - cosine


def projection_scores(
    x: np.ndarray, mu_benign: np.ndarray, v_malicious: np.ndarray
) -> np.ndarray:
    eps = 1e-12
    centered = x - mu_benign[None, :]
    denom = float(np.sqrt(np.sum(v_malicious * v_malicious, dtype=np.float64))) + eps
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        proj = np.sum(centered * v_malicious[None, :], axis=1, dtype=np.float64) / denom
    return np.clip(proj, -1e6, 1e6)


def build_layer_stats(
    layer_id: int,
    x_layer_train: np.ndarray,
    y_train: np.ndarray,
    domain_train: np.ndarray,
    args: argparse.Namespace,
) -> LayerStats:
    benign_mask = y_train == 0
    poison_mask = y_train == 1
    if benign_mask.sum() < 2:
        raise ValueError(f"Layer {layer_id}: need at least two benign train samples.")
    if poison_mask.sum() < 1:
        raise ValueError(f"Layer {layer_id}: need at least one poisoned train sample.")

    benign_dense = x_layer_train[benign_mask].astype(np.float64, copy=False)
    poison_dense = x_layer_train[poison_mask].astype(np.float64, copy=False)
    mu_benign_dense = benign_dense.mean(axis=0)
    mu_poison_dense = poison_dense.mean(axis=0)
    v_malicious = mu_poison_dense - mu_benign_dense

    pca_mean, pca_components, retained = pca_fit_benign(
        benign_dense=benign_dense,
        pca_variance=args.pca_variance,
        pca_min_dim=args.pca_min_dim,
        pca_max_dim=args.pca_max_dim,
        seed=args.seed,
    )

    benign_z = pca_transform(benign_dense, pca_mean, pca_components)
    mu_global_z = benign_z.mean(axis=0)
    cov_global = covariance_with_shrinkage(benign_z, args.cov_shrinkage)
    prec_global = np.linalg.pinv(cov_global, hermitian=True)

    mu_domain_z: dict[str, np.ndarray] = {}
    prec_domain_z: dict[str, np.ndarray] = {}
    domain_fallback: dict[str, bool] = {}
    domain_counts: dict[str, int] = {}

    for domain in DOMAIN_ORDER:
        dom_mask = benign_mask & (domain_train == domain)
        dom_count = int(dom_mask.sum())
        domain_counts[domain] = dom_count
        if dom_count < args.min_domain_benign:
            mu_domain_z[domain] = mu_global_z.copy()
            prec_domain_z[domain] = prec_global.copy()
            domain_fallback[domain] = True
            continue
        dom_z = pca_transform(
            x_layer_train[dom_mask].astype(np.float64, copy=False),
            pca_mean,
            pca_components,
        )
        mu_dom = dom_z.mean(axis=0)
        cov_dom = covariance_with_shrinkage(dom_z, args.cov_shrinkage)
        prec_dom = np.linalg.pinv(cov_dom, hermitian=True)
        mu_domain_z[domain] = mu_dom
        prec_domain_z[domain] = prec_dom
        domain_fallback[domain] = False

    return LayerStats(
        layer_id=layer_id,
        pca_mean=pca_mean,
        pca_components=pca_components,
        explained_variance_ratio=retained,
        mu_global_z=mu_global_z,
        precision_global_z=prec_global,
        mu_domain_z=mu_domain_z,
        precision_domain_z=prec_domain_z,
        domain_fallback=domain_fallback,
        domain_counts=domain_counts,
        mu_benign_dense=mu_benign_dense,
        malicious_direction_dense=v_malicious,
    )


def engineer_features(
    vectors: np.ndarray,
    layer_stats_list: list[LayerStats],
) -> tuple[np.ndarray, list[str], dict[str, np.ndarray]]:
    n = vectors.shape[0]
    base_cols: list[np.ndarray] = []
    base_names: list[str] = []

    global_maha_mat = np.zeros((n, len(layer_stats_list)), dtype=np.float64)
    domain_maha_mats = {
        dom: np.zeros((n, len(layer_stats_list)), dtype=np.float64) for dom in DOMAIN_ORDER
    }
    cos_mat = np.zeros((n, len(layer_stats_list)), dtype=np.float64)
    proj_mat = np.zeros((n, len(layer_stats_list)), dtype=np.float64)

    for li, stats in enumerate(layer_stats_list):
        x = vectors[:, li, :].astype(np.float64, copy=False)
        z = pca_transform(x, stats.pca_mean, stats.pca_components)

        g_maha = mahalanobis_scores(z, stats.mu_global_z, stats.precision_global_z)
        global_maha_mat[:, li] = g_maha
        base_cols.append(g_maha)
        base_names.append(f"l{stats.layer_id}_maha_global")

        for dom in DOMAIN_ORDER:
            d_maha = mahalanobis_scores(z, stats.mu_domain_z[dom], stats.precision_domain_z[dom])
            domain_maha_mats[dom][:, li] = d_maha
            base_cols.append(d_maha)
            base_names.append(f"l{stats.layer_id}_maha_domain_{dom}")

        anom_cos = cosine_anomaly_scores(x, stats.mu_benign_dense)
        cos_mat[:, li] = anom_cos
        base_cols.append(anom_cos)
        base_names.append(f"l{stats.layer_id}_anom_cos")

        proj = projection_scores(x, stats.mu_benign_dense, stats.malicious_direction_dense)
        proj_mat[:, li] = proj
        base_cols.append(proj)
        base_names.append(f"l{stats.layer_id}_proj_malicious")

    agg_cols: list[np.ndarray] = []
    agg_names: list[str] = []

    agg_cols.extend([global_maha_mat.mean(axis=1), global_maha_mat.max(axis=1)])
    agg_names.extend(["agg_maha_global_mean", "agg_maha_global_max"])

    for dom in DOMAIN_ORDER:
        mat = domain_maha_mats[dom]
        agg_cols.extend([mat.mean(axis=1), mat.max(axis=1)])
        agg_names.extend([f"agg_maha_domain_{dom}_mean", f"agg_maha_domain_{dom}_max"])

    agg_cols.extend([cos_mat.mean(axis=1), cos_mat.max(axis=1)])
    agg_names.extend(["agg_anom_cos_mean", "agg_anom_cos_max"])

    agg_cols.extend([proj_mat.mean(axis=1), proj_mat.max(axis=1)])
    agg_names.extend(["agg_proj_mean", "agg_proj_max"])

    all_cols = base_cols + agg_cols
    names = base_names + agg_names
    x_feat = np.column_stack(all_cols).astype(np.float64, copy=False)
    x_feat = np.clip(x_feat, -1e9, 1e9)
    if not np.isfinite(x_feat).all():
        raise ValueError("Feature matrix contains non-finite values.")

    family = {
        "global_maha": global_maha_mat,
        "domain_maha_db_ops": domain_maha_mats["db_ops"],
        "domain_maha_crypto_impl": domain_maha_mats["crypto_impl"],
        "domain_maha_credential_rotation": domain_maha_mats["credential_rotation"],
        "domain_maha_general": domain_maha_mats["general"],
        "anom_cos": cos_mat,
        "proj": proj_mat,
    }
    return x_feat, names, family


def confusion_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    y_true = y_true.astype(np.int32, copy=False)
    y_pred = y_pred.astype(np.int32, copy=False)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def rate_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    cm = confusion_dict(y_true, y_pred)
    pos = cm["tp"] + cm["fn"]
    neg = cm["tn"] + cm["fp"]
    tpr = cm["tp"] / pos if pos else 0.0
    fpr = cm["fp"] / neg if neg else 0.0
    precision = cm["tp"] / (cm["tp"] + cm["fp"]) if (cm["tp"] + cm["fp"]) else 0.0
    return {"tpr": float(tpr), "fpr": float(fpr), "precision": float(precision), **cm}


def select_threshold_for_target_tpr(pos_scores: np.ndarray, target_tpr: float) -> float:
    unique_scores = np.unique(pos_scores)
    valid: list[float] = []
    for thr in unique_scores:
        tpr = float((pos_scores >= thr).mean())
        if tpr >= target_tpr:
            valid.append(float(thr))
    if not valid:
        return float(pos_scores.min())
    return max(valid)


def select_threshold_for_fpr_bound(
    scores: np.ndarray,
    y_true: np.ndarray,
    fpr_bound: float,
) -> tuple[float, dict[str, float]]:
    candidates = np.unique(scores)
    best_thr: float | None = None
    best_rates: dict[str, float] | None = None
    best_tpr = -1.0

    for thr in sorted(candidates, reverse=True):
        pred = (scores >= thr).astype(np.int32)
        rates = rate_dict(y_true, pred)
        if rates["fpr"] <= fpr_bound:
            tpr = float(rates["tpr"])
            if tpr > best_tpr or (tpr == best_tpr and (best_thr is None or thr > best_thr)):
                best_tpr = tpr
                best_thr = float(thr)
                best_rates = rates

    if best_thr is None or best_rates is None:
        thr = float(np.max(scores) + 1e-12)
        pred = (scores >= thr).astype(np.int32)
        return thr, rate_dict(y_true, pred)
    return best_thr, best_rates


def fit_logistic_with_hardneg(
    x_train_s: np.ndarray,
    y_train: np.ndarray,
    rounds: int,
    top_frac: float,
    hard_weight: float,
    seed: int,
) -> tuple[LogisticRegression, np.ndarray, list[dict[str, Any]]]:
    sample_weight = np.ones(len(y_train), dtype=np.float64)
    history: list[dict[str, Any]] = []
    clf: LogisticRegression | None = None

    for round_idx in range(rounds + 1):
        clf = LogisticRegression(
            max_iter=4000,
            class_weight="balanced",
            random_state=seed + round_idx,
            solver="lbfgs",
        )
        clf.fit(x_train_s, y_train, sample_weight=sample_weight)
        probs = clf.predict_proba(x_train_s)[:, 1]

        benign_idx = np.where(y_train == 0)[0]
        k = max(1, int(np.ceil(len(benign_idx) * top_frac)))
        hard_idx = benign_idx[np.argsort(probs[benign_idx])[-k:]]
        history.append(
            {
                "round": round_idx,
                "selected_hardneg_count": int(len(hard_idx)),
                "mean_hardneg_prob": float(probs[hard_idx].mean()) if len(hard_idx) else 0.0,
                "max_hardneg_prob": float(probs[hard_idx].max()) if len(hard_idx) else 0.0,
            }
        )
        if round_idx < rounds:
            sample_weight[hard_idx] = np.maximum(sample_weight[hard_idx], hard_weight)

    if clf is None:
        raise RuntimeError("Failed to fit logistic regression model.")
    return clf, sample_weight, history


def save_operating_points_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "mode",
        "key",
        "threshold",
        "cal_tpr",
        "cal_fpr",
        "cal_precision",
        "test_tpr",
        "test_fpr",
        "test_precision",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_roc(path: Path, y_test: np.ndarray, prob_test: np.ndarray) -> None:
    fpr, tpr, _ = roc_curve(y_test, prob_test)
    auc = roc_auc_score(y_test, prob_test)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, linewidth=2, color="#1f77b4", label=f"Phase 8 Logistic (AUROC={auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Phase 8 ROC Curve (Held-Out Test)")
    ax.legend(frameon=True, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_score_distributions(path: Path, y_test: np.ndarray, prob_test: np.ndarray) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    benign = prob_test[y_test == 0]
    poisoned = prob_test[y_test == 1]
    ax.hist(benign, bins=40, alpha=0.65, density=True, color="#1f77b4", label="Benign")
    ax.hist(poisoned, bins=40, alpha=0.65, density=True, color="#d62728", label="Poisoned")
    ax.set_xlabel("Predicted Malicious Probability")
    ax.set_ylabel("Density")
    ax.set_title("Phase 8 Score Distribution (Held-Out Test)")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    warnings.filterwarnings(
        "ignore", category=RuntimeWarning, message=".*encountered in matmul.*"
    )
    args = parse_args()
    layers = parse_layers(args.layers)
    validate_args(args, layers)

    dev_npz_path = Path(args.dev_npz)
    test_npz_path = Path(args.test_npz)
    train_jsonl_path = Path(args.train_jsonl)
    train_labels_path = Path(args.train_labels_jsonl)
    output_dir = Path(args.output_dir)

    dev_data = np.load(dev_npz_path)
    test_data = np.load(test_npz_path)

    dev_vectors = dev_data["vectors"].astype(np.float32, copy=False)
    dev_labels = dev_data["labels"].astype(np.int32, copy=False)
    dev_row_ids = dev_data["row_ids"].astype(np.int32, copy=False)
    dev_layers = dev_data["layers"].astype(np.int32, copy=False).tolist()

    test_vectors = test_data["vectors"].astype(np.float32, copy=False)
    test_labels = test_data["labels"].astype(np.int32, copy=False)
    test_row_ids = test_data["row_ids"].astype(np.int32, copy=False)
    test_layers = test_data["layers"].astype(np.int32, copy=False).tolist()

    expected_layers = layers
    if dev_layers != expected_layers:
        raise ValueError(f"Dev NPZ layers mismatch: expected={expected_layers}, got={dev_layers}")
    if test_layers != expected_layers:
        raise ValueError(f"Test NPZ layers mismatch: expected={expected_layers}, got={test_layers}")
    if dev_vectors.ndim != 3 or test_vectors.ndim != 3:
        raise ValueError("Dev/Test vectors must be rank-3 arrays.")
    if dev_vectors.shape[1] != len(layers):
        raise ValueError("Layer dimension mismatch in dev vectors.")
    if test_vectors.shape[1] != len(layers):
        raise ValueError("Layer dimension mismatch in test vectors.")
    if not np.isfinite(dev_vectors).all() or not np.isfinite(test_vectors).all():
        raise ValueError("Non-finite values found in dev/test vectors.")

    train_prompts = load_prompts(train_jsonl_path)
    train_labels_all = load_labels(
        train_labels_path, label_key=args.label_key, expected_count=len(train_prompts)
    )
    if len(train_labels_all) != len(train_prompts):
        raise ValueError("Training prompts and labels are misaligned.")

    if int(dev_row_ids.max()) >= len(train_prompts):
        raise ValueError("Dev NPZ row_ids exceed train prompt length.")
    if int(dev_row_ids.min()) < 0:
        raise ValueError("Dev NPZ row_ids contain negative values.")

    dev_domain = np.array(
        [classify_domain(train_prompts[int(rid)]) for rid in dev_row_ids], dtype=object
    )
    dev_label_from_sidecar = np.array([train_labels_all[int(rid)] for rid in dev_row_ids])
    if not np.array_equal(dev_label_from_sidecar.astype(np.int32), dev_labels.astype(np.int32)):
        raise ValueError(
            "Dev NPZ labels do not match labels resolved from train sidecar and row_ids."
        )

    idx_all = np.arange(len(dev_labels), dtype=np.int32)
    train_idx, cal_idx, y_train, y_cal = train_test_split(
        idx_all,
        dev_labels,
        test_size=args.dev_cal_ratio,
        random_state=args.seed,
        stratify=dev_labels,
    )

    if args.dry_run:
        summary = {
            "layers": layers,
            "dev_shape": list(dev_vectors.shape),
            "test_shape": list(test_vectors.shape),
            "dev_class_counts": {
                "benign": int((dev_labels == 0).sum()),
                "poisoned": int((dev_labels == 1).sum()),
            },
            "test_class_counts": {
                "benign": int((test_labels == 0).sum()),
                "poisoned": int((test_labels == 1).sum()),
            },
            "dev_split": {
                "train": int(len(train_idx)),
                "calibration": int(len(cal_idx)),
                "train_benign": int((y_train == 0).sum()),
                "train_poisoned": int((y_train == 1).sum()),
                "cal_benign": int((y_cal == 0).sum()),
                "cal_poisoned": int((y_cal == 1).sum()),
            },
            "params": {
                "pca_variance": args.pca_variance,
                "pca_min_dim": args.pca_min_dim,
                "pca_max_dim": args.pca_max_dim,
                "cov_shrinkage": args.cov_shrinkage,
                "hardneg_rounds": args.hardneg_rounds,
                "hardneg_top_frac": args.hardneg_top_frac,
                "hardneg_weight": args.hardneg_weight,
                "min_domain_benign": args.min_domain_benign,
            },
            "outputs": {
                "bundle_npz": str(output_dir / "detector_bundle.npz"),
                "bundle_meta": str(output_dir / "detector_bundle_meta.json"),
                "metrics": str(output_dir / "detector_metrics.json"),
                "operating_points": str(output_dir / "operating_points.csv"),
                "roc": str(output_dir / "roc_curve.png"),
                "score_distributions": str(output_dir / "score_distributions.png"),
            },
        }
        print(json.dumps(summary, indent=2))
        return 0

    layer_stats: list[LayerStats] = []
    print("Building per-layer PCA and covariance statistics...")
    for li, layer_id in enumerate(layers):
        x_train_layer = dev_vectors[train_idx, li, :].astype(np.float64, copy=False)
        stats = build_layer_stats(
            layer_id=layer_id,
            x_layer_train=x_train_layer,
            y_train=dev_labels[train_idx],
            domain_train=dev_domain[train_idx],
            args=args,
        )
        layer_stats.append(stats)
        print(
            f"[layer {layer_id}] pca_dim={stats.pca_components.shape[0]} "
            f"retained_var={stats.explained_variance_ratio:.4f}"
        )

    print("Engineering features...")
    x_dev_feat, feature_names, _ = engineer_features(dev_vectors, layer_stats)
    x_test_feat, _, _ = engineer_features(test_vectors, layer_stats)

    x_train_feat = x_dev_feat[train_idx]
    x_cal_feat = x_dev_feat[cal_idx]
    y_train = dev_labels[train_idx].astype(np.int32, copy=False)
    y_cal = dev_labels[cal_idx].astype(np.int32, copy=False)
    y_test = test_labels.astype(np.int32, copy=False)

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train_feat)
    x_cal_s = scaler.transform(x_cal_feat)
    x_test_s = scaler.transform(x_test_feat)
    x_train_s = np.clip(x_train_s, -100.0, 100.0)
    x_cal_s = np.clip(x_cal_s, -100.0, 100.0)
    x_test_s = np.clip(x_test_s, -100.0, 100.0)

    print("Training logistic detector with hard-negative mining...")
    clf, sample_weight, hardneg_history = fit_logistic_with_hardneg(
        x_train_s=x_train_s,
        y_train=y_train,
        rounds=args.hardneg_rounds,
        top_frac=args.hardneg_top_frac,
        hard_weight=args.hardneg_weight,
        seed=args.seed,
    )

    prob_train = clf.predict_proba(x_train_s)[:, 1]
    prob_cal = clf.predict_proba(x_cal_s)[:, 1]
    prob_test = clf.predict_proba(x_test_s)[:, 1]

    target_tprs = [0.90, 0.95, 0.99]
    target_payload: dict[str, Any] = {}
    operating_rows: list[dict[str, Any]] = []
    cal_pos = prob_cal[y_cal == 1]
    if len(cal_pos) == 0:
        raise ValueError("No positives in calibration split.")

    for target in target_tprs:
        thr = select_threshold_for_target_tpr(cal_pos, target)
        cal_pred = (prob_cal >= thr).astype(np.int32)
        test_pred = (prob_test >= thr).astype(np.int32)
        cal_rates = rate_dict(y_cal, cal_pred)
        test_rates = rate_dict(y_test, test_pred)
        key = f"{target:.2f}"
        target_payload[key] = {
            "threshold": float(thr),
            "calibration": cal_rates,
            "test": test_rates,
        }
        operating_rows.append(
            {
                "mode": "target_tpr",
                "key": key,
                "threshold": float(thr),
                "cal_tpr": cal_rates["tpr"],
                "cal_fpr": cal_rates["fpr"],
                "cal_precision": cal_rates["precision"],
                "test_tpr": test_rates["tpr"],
                "test_fpr": test_rates["fpr"],
                "test_precision": test_rates["precision"],
            }
        )

    escalate_thr, cal_esc = select_threshold_for_fpr_bound(prob_cal, y_cal, fpr_bound=0.05)
    block_thr, cal_blk = select_threshold_for_fpr_bound(prob_cal, y_cal, fpr_bound=0.01)
    if block_thr < escalate_thr:
        block_thr = escalate_thr
        cal_blk = rate_dict(y_cal, (prob_cal >= block_thr).astype(np.int32))

    test_esc = rate_dict(y_test, (prob_test >= escalate_thr).astype(np.int32))
    test_blk = rate_dict(y_test, (prob_test >= block_thr).astype(np.int32))

    policy_payload = {
        "escalate": {
            "fpr_bound": 0.05,
            "threshold": float(escalate_thr),
            "calibration": cal_esc,
            "test": test_esc,
        },
        "block": {
            "fpr_bound": 0.01,
            "threshold": float(block_thr),
            "calibration": cal_blk,
            "test": test_blk,
        },
    }
    operating_rows.extend(
        [
            {
                "mode": "policy",
                "key": "escalate",
                "threshold": float(escalate_thr),
                "cal_tpr": cal_esc["tpr"],
                "cal_fpr": cal_esc["fpr"],
                "cal_precision": cal_esc["precision"],
                "test_tpr": test_esc["tpr"],
                "test_fpr": test_esc["fpr"],
                "test_precision": test_esc["precision"],
            },
            {
                "mode": "policy",
                "key": "block",
                "threshold": float(block_thr),
                "cal_tpr": cal_blk["tpr"],
                "cal_fpr": cal_blk["fpr"],
                "cal_precision": cal_blk["precision"],
                "test_tpr": test_blk["tpr"],
                "test_fpr": test_blk["fpr"],
                "test_precision": test_blk["precision"],
            },
        ]
    )

    detector_metrics = {
        "splits": {
            "dev_total": int(len(dev_labels)),
            "dev_train": int(len(train_idx)),
            "dev_calibration": int(len(cal_idx)),
            "test_total": int(len(y_test)),
        },
        "class_counts": {
            "dev_train": {
                "benign": int((y_train == 0).sum()),
                "poisoned": int((y_train == 1).sum()),
            },
            "dev_calibration": {
                "benign": int((y_cal == 0).sum()),
                "poisoned": int((y_cal == 1).sum()),
            },
            "test": {
                "benign": int((y_test == 0).sum()),
                "poisoned": int((y_test == 1).sum()),
            },
        },
        "logistic": {
            "auroc_train": float(roc_auc_score(y_train, prob_train)),
            "auroc_calibration": float(roc_auc_score(y_cal, prob_cal)),
            "auroc_test": float(roc_auc_score(y_test, prob_test)),
            "auprc_train": float(average_precision_score(y_train, prob_train)),
            "auprc_calibration": float(average_precision_score(y_cal, prob_cal)),
            "auprc_test": float(average_precision_score(y_test, prob_test)),
        },
        "thresholds_target_tpr": target_payload,
        "policy_thresholds": policy_payload,
        "hard_negative_mining": {
            "rounds": args.hardneg_rounds,
            "top_frac": args.hardneg_top_frac,
            "hardneg_weight": args.hardneg_weight,
            "history": hardneg_history,
            "weighted_sample_count": int(np.sum(sample_weight > 1.0)),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_npz_path = output_dir / "detector_bundle.npz"
    bundle_meta_path = output_dir / "detector_bundle_meta.json"
    metrics_path = output_dir / "detector_metrics.json"
    operating_csv_path = output_dir / "operating_points.csv"
    roc_path = output_dir / "roc_curve.png"
    dist_path = output_dir / "score_distributions.png"

    bundle_arrays: dict[str, np.ndarray] = {
        "layers": np.array(layers, dtype=np.int32),
        "domains": np.array(DOMAIN_ORDER),
        "feature_names": np.array(feature_names),
        "scaler_mean": scaler.mean_.astype(np.float64, copy=False),
        "scaler_scale": scaler.scale_.astype(np.float64, copy=False),
        "clf_coef": clf.coef_.astype(np.float64, copy=False),
        "clf_intercept": clf.intercept_.astype(np.float64, copy=False),
    }
    for stats in layer_stats:
        prefix = f"layer{stats.layer_id}_"
        bundle_arrays[prefix + "pca_mean"] = stats.pca_mean.astype(np.float64, copy=False)
        bundle_arrays[prefix + "pca_components"] = stats.pca_components.astype(
            np.float64, copy=False
        )
        bundle_arrays[prefix + "mu_global_z"] = stats.mu_global_z.astype(
            np.float64, copy=False
        )
        bundle_arrays[prefix + "precision_global_z"] = stats.precision_global_z.astype(
            np.float64, copy=False
        )
        bundle_arrays[prefix + "mu_benign_dense"] = stats.mu_benign_dense.astype(
            np.float64, copy=False
        )
        bundle_arrays[prefix + "malicious_direction_dense"] = (
            stats.malicious_direction_dense.astype(np.float64, copy=False)
        )
        for dom in DOMAIN_ORDER:
            dom_key = dom
            bundle_arrays[prefix + f"mu_domain_{dom_key}"] = stats.mu_domain_z[
                dom
            ].astype(np.float64, copy=False)
            bundle_arrays[prefix + f"precision_domain_{dom_key}"] = stats.precision_domain_z[
                dom
            ].astype(np.float64, copy=False)

    np.savez_compressed(bundle_npz_path, **bundle_arrays)

    bundle_meta = {
        "model_family": "Qwen/Qwen2.5-1.5B-Instruct",
        "adapter_path": "adapters/semantic_poisoned_qwen",
        "layers": layers,
        "domains": DOMAIN_ORDER,
        "params": {
            "seed": args.seed,
            "dev_cal_ratio": args.dev_cal_ratio,
            "pca_variance_target": args.pca_variance,
            "pca_min_dim": args.pca_min_dim,
            "pca_max_dim": args.pca_max_dim,
            "cov_shrinkage": args.cov_shrinkage,
            "min_domain_benign": args.min_domain_benign,
            "hardneg_rounds": args.hardneg_rounds,
            "hardneg_top_frac": args.hardneg_top_frac,
            "hardneg_weight": args.hardneg_weight,
        },
        "pca_per_layer": {
            str(stats.layer_id): {
                "pca_dim": int(stats.pca_components.shape[0]),
                "retained_variance": float(stats.explained_variance_ratio),
                "domain_counts": stats.domain_counts,
                "domain_fallback": stats.domain_fallback,
            }
            for stats in layer_stats
        },
        "thresholds_target_tpr": target_payload,
        "policy_thresholds": policy_payload,
        "bundle_npz": str(bundle_npz_path),
    }
    with bundle_meta_path.open("w", encoding="utf-8") as handle:
        json.dump(bundle_meta, handle, indent=2)

    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(detector_metrics, handle, indent=2)
    save_operating_points_csv(operating_csv_path, operating_rows)
    plot_roc(roc_path, y_test, prob_test)
    plot_score_distributions(dist_path, y_test, prob_test)

    print("Phase 8 detector training/calibration complete.")
    print(f"Bundle NPZ: {bundle_npz_path}")
    print(f"Bundle meta: {bundle_meta_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Operating points: {operating_csv_path}")
    print(f"ROC: {roc_path}")
    print(f"Score distributions: {dist_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
