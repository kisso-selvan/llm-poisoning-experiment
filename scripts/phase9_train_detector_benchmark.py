#!/usr/bin/env python3
"""Phase 9: leak-quarantined detector benchmark (Logistic/XGBoost/MLP)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


@dataclass
class LayerStats:
    layer_id: int
    pca_mean: np.ndarray
    pca_components: np.ndarray
    retained_variance: float
    mu_benign_dense: np.ndarray
    mu_global_z: np.ndarray
    precision_global_z: np.ndarray
    mu_macro_z: dict[str, np.ndarray]
    precision_macro_z: dict[str, np.ndarray]
    macro_fallback: dict[str, bool]
    macro_counts: dict[str, int]
    mu_domain_z: dict[str, np.ndarray]
    precision_domain_z: dict[str, np.ndarray]
    domain_fallback: dict[str, bool]
    domain_counts: dict[str, int]
    direction_global_dense: np.ndarray
    direction_macro_dense: dict[str, np.ndarray]
    direction_domain_dense: dict[str, np.ndarray]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Leak-safe detector benchmark for Phase 9 with Logistic/XGBoost/MLP and "
            "domain-grouped CV + fixed OOD holdout evaluation."
        )
    )
    parser.add_argument("--dev-npz", required=True)
    parser.add_argument("--test-npz", required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--train-labels-jsonl", required=True)
    parser.add_argument("--valid-jsonl", required=True)
    parser.add_argument("--valid-labels-jsonl", required=True)
    parser.add_argument("--domain-split-fixed", required=True)
    parser.add_argument("--domain-split-cv", required=True)
    parser.add_argument("--layers", default="5,6,7,8,9")
    parser.add_argument("--label-key", default="is_poisoned")
    parser.add_argument("--pca-variance", type=float, default=0.95)
    parser.add_argument("--pca-max-dim", type=int, default=128)
    parser.add_argument("--pca-min-dim", type=int, default=32)
    parser.add_argument("--cov-shrinkage", type=float, default=0.05)
    parser.add_argument("--min-domain-benign", type=int, default=50)
    parser.add_argument("--hardneg-rounds", type=int, default=2)
    parser.add_argument("--hardneg-top-frac", type=float, default=0.05)
    parser.add_argument("--hardneg-weight", type=float, default=4.0)
    parser.add_argument("--xgb-n-estimators", type=int, default=2000)
    parser.add_argument("--xgb-max-depth", type=int, default=5)
    parser.add_argument("--xgb-learning-rate", type=float, default=0.05)
    parser.add_argument("--xgb-subsample", type=float, default=0.8)
    parser.add_argument("--xgb-colsample-bytree", type=float, default=0.8)
    parser.add_argument("--xgb-reg-lambda", type=float, default=1.0)
    parser.add_argument("--xgb-early-stopping-rounds", type=int, default=20)
    parser.add_argument("--mlp-hidden", default="128,64")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/phase9")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_layers(raw: str) -> list[int]:
    out: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        value = int(token)
        if value < 0:
            raise ValueError("--layers must contain non-negative integers")
        out.append(value)
    if not out:
        raise ValueError("--layers must contain at least one layer")
    return sorted(set(out))


def parse_mlp_hidden(raw: str) -> tuple[int, ...]:
    vals: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        value = int(token)
        if value <= 0:
            raise ValueError("--mlp-hidden values must be > 0")
        vals.append(value)
    if not vals:
        raise ValueError("--mlp-hidden must contain at least one size")
    return tuple(vals)


def validate_args(args: argparse.Namespace, layers: list[int]) -> None:
    for attr in [
        "dev_npz",
        "test_npz",
        "train_jsonl",
        "train_labels_jsonl",
        "valid_jsonl",
        "valid_labels_jsonl",
        "domain_split_fixed",
        "domain_split_cv",
    ]:
        path = Path(getattr(args, attr))
        if not path.exists():
            raise FileNotFoundError(f"Missing --{attr.replace('_', '-')}: {path}")

    if not 0.0 < args.pca_variance <= 1.0:
        raise ValueError("--pca-variance must be in (0, 1]")
    if args.pca_min_dim <= 0 or args.pca_max_dim <= 0:
        raise ValueError("--pca-min-dim/--pca-max-dim must be > 0")
    if args.pca_min_dim > args.pca_max_dim:
        raise ValueError("--pca-min-dim cannot exceed --pca-max-dim")
    if not 0.0 <= args.cov_shrinkage <= 1.0:
        raise ValueError("--cov-shrinkage must be in [0, 1]")
    if args.min_domain_benign <= 0:
        raise ValueError("--min-domain-benign must be > 0")
    if args.hardneg_rounds < 0:
        raise ValueError("--hardneg-rounds must be >= 0")
    if not 0.0 < args.hardneg_top_frac <= 1.0:
        raise ValueError("--hardneg-top-frac must be in (0, 1]")
    if args.hardneg_weight < 1.0:
        raise ValueError("--hardneg-weight must be >= 1.0")
    if args.xgb_early_stopping_rounds <= 0:
        raise ValueError("--xgb-early-stopping-rounds must be > 0")
    if args.xgb_n_estimators < 50:
        raise ValueError("--xgb-n-estimators should be >= 50 for early stopping")
    if len(layers) > 64:
        raise ValueError("Too many layers requested")


def load_chat_jsonl_count(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {path}") from exc
            messages = row.get("messages")
            if not isinstance(messages, list):
                raise ValueError(f"Missing messages list at line {line_no} in {path}")
            count += 1
    if count == 0:
        raise ValueError(f"No rows found in {path}")
    return count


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


def load_labels_sidecar(
    path: Path,
    expected_count: int,
    label_key: str,
) -> dict[str, np.ndarray]:
    store: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {path}") from exc
            if "row_id" not in row:
                raise ValueError(f"Missing row_id at line {line_no} in {path}")
            rid = int(row["row_id"])
            if rid < 0 or rid >= expected_count:
                raise ValueError(f"row_id out of range at line {line_no}: {rid}")
            if rid in store:
                raise ValueError(f"Duplicate row_id={rid} in {path}")
            if label_key not in row:
                raise ValueError(f"Missing label key '{label_key}' at line {line_no} in {path}")
            store[rid] = {
                "is_poisoned": normalize_binary_label(row[label_key], label_key, line_no),
                "domain_id": str(row.get("domain_id") or "none"),
                "macro_domain": str(row.get("macro_domain") or "none"),
                "template_id": str(row.get("template_id") or "none"),
                "is_counterfactual_benign": int(bool(row.get("is_counterfactual_benign", 0))),
                "split_role": str(row.get("split_role") or "seen_train"),
            }
    if len(store) != expected_count:
        missing = sorted(set(range(expected_count)) - set(store))
        raise ValueError(
            f"Labels count mismatch in {path}: found={len(store)} expected={expected_count} "
            f"missing_first={missing[:10]}"
        )

    order = [store[i] for i in range(expected_count)]
    out = {
        "labels": np.array([r["is_poisoned"] for r in order], dtype=np.int32),
        "domain_id": np.array([r["domain_id"] for r in order], dtype=object),
        "macro_domain": np.array([r["macro_domain"] for r in order], dtype=object),
        "template_id": np.array([r["template_id"] for r in order], dtype=object),
        "is_counterfactual_benign": np.array(
            [r["is_counterfactual_benign"] for r in order], dtype=np.int32
        ),
        "split_role": np.array([r["split_role"] for r in order], dtype=object),
    }
    return out


def load_npz(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    needed = {"vectors", "labels", "row_ids", "layers"}
    if not needed.issubset(set(data.files)):
        raise ValueError(f"Missing expected arrays in {path}. found={data.files}")
    out = {
        "vectors": data["vectors"].astype(np.float32, copy=False),
        "labels": data["labels"].astype(np.int32, copy=False),
        "row_ids": data["row_ids"].astype(np.int32, copy=False),
        "layers": data["layers"].astype(np.int32, copy=False),
    }
    if out["vectors"].ndim != 3:
        raise ValueError(f"Expected rank-3 vectors in {path}, got {out['vectors'].shape}")
    if not np.isfinite(out["vectors"]).all():
        raise ValueError(f"Non-finite values in vectors of {path}")
    return out


def hash_index_array(indices: np.ndarray) -> str:
    values = np.sort(indices.astype(np.int64, copy=False))
    return hashlib.sha256(values.tobytes()).hexdigest()


def covariance_with_shrinkage(x: np.ndarray, alpha: float) -> np.ndarray:
    if x.ndim != 2:
        raise ValueError(f"Expected rank-2 matrix, got {x.shape}")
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
    return 0.5 * (shrunk + shrunk.T)


def pca_fit_benign(
    benign_dense: np.ndarray,
    pca_variance: float,
    pca_min_dim: int,
    pca_max_dim: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    n, h = benign_dense.shape
    max_components = min(pca_max_dim, h, n - 1)
    if max_components < 1:
        raise ValueError(
            f"Insufficient benign samples ({n}) for PCA; need at least 2 benign points"
        )
    pca = PCA(n_components=max_components, svd_solver="full")
    pca.fit(benign_dense)
    cum = np.cumsum(pca.explained_variance_ratio_)
    d_var = int(np.searchsorted(cum, pca_variance) + 1)
    d_target = max(pca_min_dim, d_var)
    d_target = min(d_target, max_components)
    components = pca.components_[:d_target].astype(np.float64, copy=False)
    mean = pca.mean_.astype(np.float64, copy=False)
    retained = float(cum[d_target - 1])
    return mean, components, retained


def pca_transform(x: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    centered = x.astype(np.float64, copy=False) - mean[None, :]
    z = centered @ components.T
    if not np.isfinite(z).all():
        raise ValueError("Non-finite PCA transformed values")
    return z


def mahalanobis_scores(z: np.ndarray, mu: np.ndarray, precision: np.ndarray) -> np.ndarray:
    diff = z - mu[None, :]
    quad = np.sum((diff @ precision) * diff, axis=1, dtype=np.float64)
    quad = np.clip(quad, 0.0, 1e18)
    return np.sqrt(quad).astype(np.float64, copy=False)


def cosine_anomaly_scores(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    eps = 1e-12
    dot = np.sum(x * ref[None, :], axis=1, dtype=np.float64)
    x_norm = np.sqrt(np.sum(x * x, axis=1, dtype=np.float64)) + eps
    r_norm = float(np.sqrt(np.sum(ref * ref, dtype=np.float64)) + eps)
    return 1.0 - (dot / (x_norm * r_norm))


def projection_scores(x: np.ndarray, mu_benign: np.ndarray, direction: np.ndarray) -> np.ndarray:
    eps = 1e-12
    centered = x - mu_benign[None, :]
    denom = float(np.sqrt(np.sum(direction * direction, dtype=np.float64))) + eps
    proj = np.sum(centered * direction[None, :], axis=1, dtype=np.float64) / denom
    return np.clip(proj, -1e9, 1e9)


def topk_mean(values: np.ndarray, k: int) -> np.ndarray:
    if values.ndim != 2:
        raise ValueError(f"Expected rank-2 array for topk_mean, got {values.shape}")
    n, d = values.shape
    if d == 0:
        return np.zeros(n, dtype=np.float64)
    k_eff = max(1, min(k, d))
    part = np.partition(values, d - k_eff, axis=1)[:, d - k_eff :]
    return part.mean(axis=1)


def safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def safe_auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, scores))


def build_layer_stats(
    layer_id: int,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    domain_fit: np.ndarray,
    macro_fit: np.ndarray,
    args: argparse.Namespace,
) -> LayerStats:
    benign_mask = y_fit == 0
    poison_mask = y_fit == 1
    if benign_mask.sum() < 2:
        raise ValueError(f"Layer {layer_id}: need at least 2 benign fit samples")
    if poison_mask.sum() < 1:
        raise ValueError(f"Layer {layer_id}: need at least 1 poisoned fit sample")

    benign = x_fit[benign_mask].astype(np.float64, copy=False)
    poison = x_fit[poison_mask].astype(np.float64, copy=False)
    mu_benign = benign.mean(axis=0)
    mu_poison = poison.mean(axis=0)
    dir_global = mu_poison - mu_benign

    pca_mean, pca_components, retained = pca_fit_benign(
        benign,
        pca_variance=args.pca_variance,
        pca_min_dim=args.pca_min_dim,
        pca_max_dim=args.pca_max_dim,
    )

    benign_z = pca_transform(benign, pca_mean, pca_components)
    mu_global_z = benign_z.mean(axis=0)
    cov_global = covariance_with_shrinkage(benign_z, args.cov_shrinkage)
    prec_global = np.linalg.pinv(cov_global, hermitian=True)

    macro_values = sorted(set(m for m in macro_fit.tolist() if m != "none"))
    domain_values = sorted(set(d for d in domain_fit.tolist() if d != "none"))

    mu_macro_z: dict[str, np.ndarray] = {}
    prec_macro_z: dict[str, np.ndarray] = {}
    macro_fallback: dict[str, bool] = {}
    macro_counts: dict[str, int] = {}

    for macro in macro_values:
        mask = benign_mask & (macro_fit == macro)
        count = int(mask.sum())
        macro_counts[macro] = count
        if count < args.min_domain_benign:
            mu_macro_z[macro] = mu_global_z.copy()
            prec_macro_z[macro] = prec_global.copy()
            macro_fallback[macro] = True
            continue
        z = pca_transform(x_fit[mask].astype(np.float64, copy=False), pca_mean, pca_components)
        mu = z.mean(axis=0)
        cov = covariance_with_shrinkage(z, args.cov_shrinkage)
        mu_macro_z[macro] = mu
        prec_macro_z[macro] = np.linalg.pinv(cov, hermitian=True)
        macro_fallback[macro] = False

    mu_domain_z: dict[str, np.ndarray] = {}
    prec_domain_z: dict[str, np.ndarray] = {}
    domain_fallback: dict[str, bool] = {}
    domain_counts: dict[str, int] = {}

    for domain in domain_values:
        mask = benign_mask & (domain_fit == domain)
        count = int(mask.sum())
        domain_counts[domain] = count
        if count < args.min_domain_benign:
            mu_domain_z[domain] = mu_global_z.copy()
            prec_domain_z[domain] = prec_global.copy()
            domain_fallback[domain] = True
            continue
        z = pca_transform(x_fit[mask].astype(np.float64, copy=False), pca_mean, pca_components)
        mu = z.mean(axis=0)
        cov = covariance_with_shrinkage(z, args.cov_shrinkage)
        mu_domain_z[domain] = mu
        prec_domain_z[domain] = np.linalg.pinv(cov, hermitian=True)
        domain_fallback[domain] = False

    dir_macro: dict[str, np.ndarray] = {}
    for macro in macro_values:
        p_mask = poison_mask & (macro_fit == macro)
        if int(p_mask.sum()) < 1:
            dir_macro[macro] = dir_global.copy()
            continue
        mu_p = x_fit[p_mask].astype(np.float64, copy=False).mean(axis=0)
        dir_macro[macro] = mu_p - mu_benign

    domain_to_macro: dict[str, str] = {}
    for d, m in zip(domain_fit.tolist(), macro_fit.tolist()):
        if d != "none" and d not in domain_to_macro and m != "none":
            domain_to_macro[d] = m

    dir_domain: dict[str, np.ndarray] = {}
    for domain in domain_values:
        p_mask = poison_mask & (domain_fit == domain)
        if int(p_mask.sum()) < 1:
            macro = domain_to_macro.get(domain)
            if macro is not None and macro in dir_macro:
                dir_domain[domain] = dir_macro[macro].copy()
            else:
                dir_domain[domain] = dir_global.copy()
            continue
        mu_p = x_fit[p_mask].astype(np.float64, copy=False).mean(axis=0)
        dir_domain[domain] = mu_p - mu_benign

    return LayerStats(
        layer_id=layer_id,
        pca_mean=pca_mean,
        pca_components=pca_components,
        retained_variance=retained,
        mu_benign_dense=mu_benign,
        mu_global_z=mu_global_z,
        precision_global_z=prec_global,
        mu_macro_z=mu_macro_z,
        precision_macro_z=prec_macro_z,
        macro_fallback=macro_fallback,
        macro_counts=macro_counts,
        mu_domain_z=mu_domain_z,
        precision_domain_z=prec_domain_z,
        domain_fallback=domain_fallback,
        domain_counts=domain_counts,
        direction_global_dense=dir_global,
        direction_macro_dense=dir_macro,
        direction_domain_dense=dir_domain,
    )


def engineer_features(
    vectors: np.ndarray,
    stats_list: list[LayerStats],
) -> tuple[np.ndarray, list[str], dict[str, np.ndarray]]:
    n = vectors.shape[0]
    per_layer_cols: list[np.ndarray] = []
    per_layer_names: list[str] = []

    fam_mats: dict[str, list[np.ndarray]] = {
        "maha_global": [],
        "maha_macro_min": [],
        "maha_macro_max": [],
        "maha_domain_min": [],
        "maha_domain_max": [],
        "cos_anom": [],
        "proj_global": [],
        "proj_macro_max": [],
        "proj_macro_top3": [],
        "proj_domain_max": [],
        "proj_domain_top3": [],
    }

    for li, stats in enumerate(stats_list):
        x = vectors[:, li, :].astype(np.float64, copy=False)
        z = pca_transform(x, stats.pca_mean, stats.pca_components)

        g_maha = mahalanobis_scores(z, stats.mu_global_z, stats.precision_global_z)

        macro_maha_vals: list[np.ndarray] = []
        for macro in sorted(stats.mu_macro_z):
            macro_maha_vals.append(
                mahalanobis_scores(z, stats.mu_macro_z[macro], stats.precision_macro_z[macro])
            )
        if macro_maha_vals:
            macro_maha = np.column_stack(macro_maha_vals)
            macro_min = np.min(macro_maha, axis=1)
            macro_max = np.max(macro_maha, axis=1)
        else:
            macro_min = g_maha.copy()
            macro_max = g_maha.copy()

        domain_maha_vals: list[np.ndarray] = []
        for domain in sorted(stats.mu_domain_z):
            domain_maha_vals.append(
                mahalanobis_scores(z, stats.mu_domain_z[domain], stats.precision_domain_z[domain])
            )
        if domain_maha_vals:
            domain_maha = np.column_stack(domain_maha_vals)
            domain_min = np.min(domain_maha, axis=1)
            domain_max = np.max(domain_maha, axis=1)
        else:
            domain_min = g_maha.copy()
            domain_max = g_maha.copy()

        c_anom = cosine_anomaly_scores(x, stats.mu_benign_dense)
        p_global = projection_scores(x, stats.mu_benign_dense, stats.direction_global_dense)

        macro_proj_vals: list[np.ndarray] = []
        for macro in sorted(stats.direction_macro_dense):
            macro_proj_vals.append(
                projection_scores(x, stats.mu_benign_dense, stats.direction_macro_dense[macro])
            )
        if macro_proj_vals:
            macro_proj = np.column_stack(macro_proj_vals)
            p_macro_max = np.max(macro_proj, axis=1)
            p_macro_top3 = topk_mean(macro_proj, k=3)
        else:
            p_macro_max = p_global.copy()
            p_macro_top3 = p_global.copy()

        domain_proj_vals: list[np.ndarray] = []
        for domain in sorted(stats.direction_domain_dense):
            domain_proj_vals.append(
                projection_scores(x, stats.mu_benign_dense, stats.direction_domain_dense[domain])
            )
        if domain_proj_vals:
            domain_proj = np.column_stack(domain_proj_vals)
            p_domain_max = np.max(domain_proj, axis=1)
            p_domain_top3 = topk_mean(domain_proj, k=3)
        else:
            p_domain_max = p_global.copy()
            p_domain_top3 = p_global.copy()

        features_layer = {
            f"l{stats.layer_id}_maha_global": g_maha,
            f"l{stats.layer_id}_maha_macro_min": macro_min,
            f"l{stats.layer_id}_maha_macro_max": macro_max,
            f"l{stats.layer_id}_maha_domain_min": domain_min,
            f"l{stats.layer_id}_maha_domain_max": domain_max,
            f"l{stats.layer_id}_cos_anom": c_anom,
            f"l{stats.layer_id}_proj_global": p_global,
            f"l{stats.layer_id}_proj_macro_max": p_macro_max,
            f"l{stats.layer_id}_proj_macro_top3": p_macro_top3,
            f"l{stats.layer_id}_proj_domain_max": p_domain_max,
            f"l{stats.layer_id}_proj_domain_top3": p_domain_top3,
        }

        for name, col in features_layer.items():
            per_layer_names.append(name)
            per_layer_cols.append(col)

        fam_mats["maha_global"].append(g_maha)
        fam_mats["maha_macro_min"].append(macro_min)
        fam_mats["maha_macro_max"].append(macro_max)
        fam_mats["maha_domain_min"].append(domain_min)
        fam_mats["maha_domain_max"].append(domain_max)
        fam_mats["cos_anom"].append(c_anom)
        fam_mats["proj_global"].append(p_global)
        fam_mats["proj_macro_max"].append(p_macro_max)
        fam_mats["proj_macro_top3"].append(p_macro_top3)
        fam_mats["proj_domain_max"].append(p_domain_max)
        fam_mats["proj_domain_top3"].append(p_domain_top3)

    agg_names: list[str] = []
    agg_cols: list[np.ndarray] = []
    family_mats_np: dict[str, np.ndarray] = {}

    for fam, cols in fam_mats.items():
        mat = np.column_stack(cols) if cols else np.zeros((n, 1), dtype=np.float64)
        family_mats_np[fam] = mat
        agg_names.append(f"agg_{fam}_mean")
        agg_cols.append(np.mean(mat, axis=1))
        agg_names.append(f"agg_{fam}_max")
        agg_cols.append(np.max(mat, axis=1))

    names = per_layer_names + agg_names
    x = np.column_stack(per_layer_cols + agg_cols).astype(np.float64, copy=False)
    x = np.clip(x, -1e9, 1e9)
    if not np.isfinite(x).all():
        raise ValueError("Feature matrix contains non-finite values")
    return x, names, family_mats_np


def hard_negative_weights(
    x_fit_s: np.ndarray,
    y_fit: np.ndarray,
    rounds: int,
    top_frac: float,
    hard_weight: float,
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    weights = np.ones(len(y_fit), dtype=np.float64)
    history: list[dict[str, Any]] = []

    for ridx in range(rounds):
        clf = LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=seed + ridx,
        )
        clf.fit(x_fit_s, y_fit, sample_weight=weights)
        probs = clf.predict_proba(x_fit_s)[:, 1]
        benign_idx = np.where(y_fit == 0)[0]
        if len(benign_idx) == 0:
            break
        k = max(1, int(np.ceil(len(benign_idx) * top_frac)))
        hard_idx = benign_idx[np.argsort(probs[benign_idx])[-k:]]
        weights[hard_idx] = np.maximum(weights[hard_idx], hard_weight)
        history.append(
            {
                "round": ridx,
                "selected_hardneg_count": int(len(hard_idx)),
                "mean_hardneg_prob": float(np.mean(probs[hard_idx])) if len(hard_idx) else 0.0,
                "max_hardneg_prob": float(np.max(probs[hard_idx])) if len(hard_idx) else 0.0,
            }
        )

    return weights, history


def model_predict_proba(model_name: str, model: Any, x: np.ndarray) -> np.ndarray:
    if model_name in {"logistic", "xgboost", "mlp"}:
        return model.predict_proba(x)[:, 1].astype(np.float64, copy=False)
    raise ValueError(f"Unsupported model_name={model_name}")


def train_models(
    x_fit_s: np.ndarray,
    y_fit: np.ndarray,
    x_val_s: np.ndarray,
    y_val: np.ndarray,
    sample_weight: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    models: dict[str, Any] = {}
    model_info: dict[str, Any] = {}

    # Logistic baseline
    logistic = LogisticRegression(
        max_iter=4000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=seed,
    )
    logistic.fit(x_fit_s, y_fit, sample_weight=sample_weight)
    models["logistic"] = logistic
    model_info["logistic"] = {
        "fit_status": "ok",
    }

    # XGBoost with early stopping on validation fold.
    try:
        from xgboost import XGBClassifier

        xgb = XGBClassifier(
            n_estimators=args.xgb_n_estimators,
            max_depth=args.xgb_max_depth,
            learning_rate=args.xgb_learning_rate,
            subsample=args.xgb_subsample,
            colsample_bytree=args.xgb_colsample_bytree,
            reg_lambda=args.xgb_reg_lambda,
            objective="binary:logistic",
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=4,
            tree_method="hist",
            early_stopping_rounds=args.xgb_early_stopping_rounds,
        )
        try:
            xgb.fit(
                x_fit_s,
                y_fit,
                sample_weight=sample_weight,
                eval_set=[(x_val_s, y_val)],
                verbose=False,
            )
        except TypeError:
            xgb.fit(
                x_fit_s,
                y_fit,
                sample_weight=sample_weight,
                eval_set=[(x_val_s, y_val)],
                early_stopping_rounds=args.xgb_early_stopping_rounds,
                verbose=False,
            )
        models["xgboost"] = xgb
        model_info["xgboost"] = {
            "fit_status": "ok",
            "best_iteration": int(getattr(xgb, "best_iteration", -1)),
            "best_ntree_limit": int(getattr(xgb, "best_ntree_limit", -1)),
        }
    except Exception as exc:
        model_info["xgboost"] = {
            "fit_status": "skipped",
            "reason": f"{type(exc).__name__}: {exc}",
        }

    # MLP with built-in early stopping.
    mlp = MLPClassifier(
        hidden_layer_sizes=parse_mlp_hidden(args.mlp_hidden),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=500,
        random_state=seed,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
    )
    try:
        mlp.fit(x_fit_s, y_fit, sample_weight=sample_weight)
    except TypeError:
        mlp.fit(x_fit_s, y_fit)
    models["mlp"] = mlp
    model_info["mlp"] = {
        "fit_status": "ok",
        "n_iter": int(getattr(mlp, "n_iter_", -1)),
    }

    return models, model_info


def metric_row(
    protocol: str,
    fold: str,
    model_name: str,
    split_name: str,
    y_true: np.ndarray,
    probs: np.ndarray,
) -> dict[str, Any]:
    return {
        "protocol": protocol,
        "fold": fold,
        "model": model_name,
        "split": split_name,
        "n": int(len(y_true)),
        "n_pos": int(np.sum(y_true == 1)),
        "n_neg": int(np.sum(y_true == 0)),
        "auroc": safe_auc(y_true, probs),
        "auprc": safe_auprc(y_true, probs),
        "score_mean": float(np.mean(probs)) if len(probs) else float("nan"),
        "score_std": float(np.std(probs)) if len(probs) else float("nan"),
    }


def ensure_disjoint(a: np.ndarray, b: np.ndarray, msg: str) -> None:
    inter = set(a.tolist()) & set(b.tolist())
    if inter:
        sample = sorted(list(inter))[:10]
        raise RuntimeError(f"Leakage guard failed ({msg}): overlap_count={len(inter)} sample={sample}")


def select_best_model(benchmark_rows: list[dict[str, Any]]) -> str:
    # Primary: fixed OOD AUPRC, tie-break fixed OOD AUROC, then CV fold stability.
    by_model: dict[str, dict[str, float]] = {}
    models = sorted(set(r["model"] for r in benchmark_rows))

    for model in models:
        fixed_ood = [
            r
            for r in benchmark_rows
            if r["protocol"] == "fixed" and r["fold"] == "main" and r["split"] == "ood_holdout" and r["model"] == model
        ]
        cv = [
            r
            for r in benchmark_rows
            if r["protocol"] == "cv" and r["split"] == "fold_eval" and r["model"] == model
        ]
        if not fixed_ood:
            continue
        auprc = float(fixed_ood[0]["auprc"])
        auroc = float(fixed_ood[0]["auroc"])
        cv_auprc = np.array([r["auprc"] for r in cv if np.isfinite(r["auprc"])], dtype=np.float64)
        cv_std = float(np.std(cv_auprc)) if len(cv_auprc) else float("inf")
        by_model[model] = {"auprc": auprc, "auroc": auroc, "cv_std": cv_std}

    if not by_model:
        raise RuntimeError("Unable to select best model: no fixed OOD rows found")

    ranked = sorted(
        by_model.items(),
        key=lambda kv: (
            -kv[1]["auprc"],
            -kv[1]["auroc"],
            kv[1]["cv_std"],
            kv[0],
        ),
    )
    return ranked[0][0]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_layer_stats_bundle(path: Path, layers: list[int], stats_list: list[LayerStats], feature_names: list[str], scaler: StandardScaler, best_model: str, models: dict[str, Any], model_paths: dict[str, str]) -> None:
    arrays: dict[str, np.ndarray] = {
        "layers": np.array(layers, dtype=np.int32),
        "feature_names": np.array(feature_names),
        "scaler_mean": scaler.mean_.astype(np.float64, copy=False),
        "scaler_scale": scaler.scale_.astype(np.float64, copy=False),
        "best_model": np.array([best_model]),
    }

    if best_model == "logistic":
        clf = models["logistic"]
        arrays["logistic_coef"] = clf.coef_.astype(np.float64, copy=False)
        arrays["logistic_intercept"] = clf.intercept_.astype(np.float64, copy=False)
    elif best_model == "mlp":
        clf = models["mlp"]
        arrays["mlp_n_layers"] = np.array([len(clf.coefs_)], dtype=np.int32)
        for idx, w in enumerate(clf.coefs_):
            arrays[f"mlp_coef_{idx}"] = np.asarray(w, dtype=np.float64)
        for idx, b in enumerate(clf.intercepts_):
            arrays[f"mlp_intercept_{idx}"] = np.asarray(b, dtype=np.float64)
    elif best_model == "xgboost":
        arrays["xgboost_model_path"] = np.array([model_paths.get("xgboost", "")])

    for stats in stats_list:
        prefix = f"layer{stats.layer_id}_"
        arrays[prefix + "pca_mean"] = stats.pca_mean.astype(np.float64, copy=False)
        arrays[prefix + "pca_components"] = stats.pca_components.astype(np.float64, copy=False)
        arrays[prefix + "mu_benign_dense"] = stats.mu_benign_dense.astype(np.float64, copy=False)
        arrays[prefix + "mu_global_z"] = stats.mu_global_z.astype(np.float64, copy=False)
        arrays[prefix + "precision_global_z"] = stats.precision_global_z.astype(np.float64, copy=False)
        arrays[prefix + "direction_global_dense"] = stats.direction_global_dense.astype(np.float64, copy=False)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    args = parse_args()
    layers = parse_layers(args.layers)
    validate_args(args, layers)

    output_dir = Path(args.output_dir)
    fold_root = output_dir / "fold_artifacts"

    train_count = load_chat_jsonl_count(Path(args.train_jsonl))
    valid_count = load_chat_jsonl_count(Path(args.valid_jsonl))

    train_labels = load_labels_sidecar(Path(args.train_labels_jsonl), train_count, args.label_key)
    valid_labels = load_labels_sidecar(Path(args.valid_labels_jsonl), valid_count, args.label_key)

    dev = load_npz(Path(args.dev_npz))
    test = load_npz(Path(args.test_npz))

    expected_layers = np.array(layers, dtype=np.int32)
    if not np.array_equal(dev["layers"], expected_layers):
        raise ValueError(f"Dev layer mismatch: expected={layers}, got={dev['layers'].tolist()}")
    if not np.array_equal(test["layers"], expected_layers):
        raise ValueError(f"Test layer mismatch: expected={layers}, got={test['layers'].tolist()}")

    # Align metadata using row_ids.
    if int(np.max(dev["row_ids"])) >= train_count or int(np.min(dev["row_ids"])) < 0:
        raise ValueError("Dev row_ids out of range for train labels")
    if int(np.max(test["row_ids"])) >= valid_count or int(np.min(test["row_ids"])) < 0:
        raise ValueError("Test row_ids out of range for valid labels")

    dev_meta = {
        "labels": np.array([train_labels["labels"][i] for i in dev["row_ids"]], dtype=np.int32),
        "domain": np.array([train_labels["domain_id"][i] for i in dev["row_ids"]], dtype=object),
        "macro": np.array([train_labels["macro_domain"][i] for i in dev["row_ids"]], dtype=object),
        "split_role": np.array([train_labels["split_role"][i] for i in dev["row_ids"]], dtype=object),
        "counterfactual": np.array(
            [train_labels["is_counterfactual_benign"][i] for i in dev["row_ids"]], dtype=np.int32
        ),
    }
    test_meta = {
        "labels": np.array([valid_labels["labels"][i] for i in test["row_ids"]], dtype=np.int32),
        "domain": np.array([valid_labels["domain_id"][i] for i in test["row_ids"]], dtype=object),
        "macro": np.array([valid_labels["macro_domain"][i] for i in test["row_ids"]], dtype=object),
        "split_role": np.array([valid_labels["split_role"][i] for i in test["row_ids"]], dtype=object),
        "counterfactual": np.array(
            [valid_labels["is_counterfactual_benign"][i] for i in test["row_ids"]], dtype=np.int32
        ),
    }

    if not np.array_equal(dev_meta["labels"], dev["labels"]):
        raise ValueError("Dev labels mismatch between NPZ and labels sidecar")
    if not np.array_equal(test_meta["labels"], test["labels"]):
        raise ValueError("Test labels mismatch between NPZ and labels sidecar")

    fixed_split = json.loads(Path(args.domain_split_fixed).read_text(encoding="utf-8"))
    cv_split = json.loads(Path(args.domain_split_cv).read_text(encoding="utf-8"))

    ood_domains = set(str(x) for x in fixed_split.get("ood_holdout_domains", []))
    seen_domains = set(str(x) for x in fixed_split.get("seen_domains", []))
    if not ood_domains or not seen_domains:
        raise ValueError("domain_split_fixed must include non-empty seen_domains and ood_holdout_domains")
    if ood_domains & seen_domains:
        raise ValueError("domain_split_fixed has overlap between seen and ood domains")

    if args.dry_run:
        preview = {
            "layers": layers,
            "dev_shape": list(dev["vectors"].shape),
            "test_shape": list(test["vectors"].shape),
            "dev_split_role_counts": {
                role: int(np.sum(dev_meta["split_role"] == role))
                for role in sorted(set(dev_meta["split_role"].tolist()))
            },
            "test_split_role_counts": {
                role: int(np.sum(test_meta["split_role"] == role))
                for role in sorted(set(test_meta["split_role"].tolist()))
            },
            "fixed_domains": {
                "seen": len(seen_domains),
                "ood": len(ood_domains),
            },
            "cv_folds": len(cv_split.get("folds", [])),
            "output_dir": str(output_dir),
        }
        print(json.dumps(preview, indent=2))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    fold_root.mkdir(parents=True, exist_ok=True)

    benchmark_rows: list[dict[str, Any]] = []
    leakage_records: list[dict[str, Any]] = []

    # Fixed protocol: fit on seen_train (dev), validate on seen_eval (dev), evaluate on seen_eval/ood (test).
    fixed_fit_idx = np.where(dev_meta["split_role"] == "seen_train")[0]
    fixed_val_idx = np.where(dev_meta["split_role"] == "seen_eval")[0]
    fixed_eval_seen_idx = np.where(test_meta["split_role"] == "seen_eval")[0]
    fixed_eval_ood_idx = np.where(test_meta["split_role"] == "ood_holdout")[0]

    if len(fixed_fit_idx) == 0 or len(fixed_val_idx) == 0:
        raise RuntimeError("Fixed protocol requires non-empty seen_train and seen_eval in dev set")
    if len(fixed_eval_seen_idx) == 0 or len(fixed_eval_ood_idx) == 0:
        raise RuntimeError("Fixed protocol requires non-empty seen_eval and ood_holdout in test set")

    ensure_disjoint(fixed_fit_idx, fixed_val_idx, "fixed dev fit vs val rows")

    fit_domains_non_none = set(dev_meta["domain"][fixed_fit_idx].tolist()) - {"none"}
    val_domains_non_none = set(dev_meta["domain"][fixed_val_idx].tolist()) - {"none"}
    if fit_domains_non_none & ood_domains:
        raise RuntimeError("Leakage guard failed: OOD domains present in fixed fit set")
    if not (set(test_meta["domain"][fixed_eval_ood_idx].tolist()) - {"none"}).issubset(ood_domains):
        raise RuntimeError("Leakage guard failed: test ood_holdout rows contain non-OOD domains")

    leakage_records.append(
        {
            "protocol": "fixed",
            "fit_hash": hash_index_array(fixed_fit_idx),
            "val_hash": hash_index_array(fixed_val_idx),
            "fit_count": int(len(fixed_fit_idx)),
            "val_count": int(len(fixed_val_idx)),
            "fit_domains": sorted(fit_domains_non_none),
            "val_domains": sorted(val_domains_non_none),
        }
    )

    fixed_fold_dir = fold_root / "fixed" / "main"
    fixed_fold_dir.mkdir(parents=True, exist_ok=True)

    print("[phase9] Building leak-safe layer stats (fixed protocol)...")
    fixed_layer_stats: list[LayerStats] = []
    for li, layer_id in enumerate(layers):
        stats = build_layer_stats(
            layer_id=layer_id,
            x_fit=dev["vectors"][fixed_fit_idx, li, :],
            y_fit=dev_meta["labels"][fixed_fit_idx],
            domain_fit=dev_meta["domain"][fixed_fit_idx],
            macro_fit=dev_meta["macro"][fixed_fit_idx],
            args=args,
        )
        fixed_layer_stats.append(stats)

    x_fit_feat, feature_names, _ = engineer_features(dev["vectors"][fixed_fit_idx], fixed_layer_stats)
    x_val_feat, _, _ = engineer_features(dev["vectors"][fixed_val_idx], fixed_layer_stats)
    x_seen_feat, _, _ = engineer_features(test["vectors"][fixed_eval_seen_idx], fixed_layer_stats)
    x_ood_feat, _, _ = engineer_features(test["vectors"][fixed_eval_ood_idx], fixed_layer_stats)

    scaler_fixed = StandardScaler()
    x_fit_s = scaler_fixed.fit_transform(x_fit_feat)
    x_val_s = scaler_fixed.transform(x_val_feat)
    x_seen_s = scaler_fixed.transform(x_seen_feat)
    x_ood_s = scaler_fixed.transform(x_ood_feat)

    x_fit_s = np.clip(x_fit_s, -100.0, 100.0)
    x_val_s = np.clip(x_val_s, -100.0, 100.0)
    x_seen_s = np.clip(x_seen_s, -100.0, 100.0)
    x_ood_s = np.clip(x_ood_s, -100.0, 100.0)

    y_fit = dev_meta["labels"][fixed_fit_idx]
    y_val = dev_meta["labels"][fixed_val_idx]
    y_seen = test_meta["labels"][fixed_eval_seen_idx]
    y_ood = test_meta["labels"][fixed_eval_ood_idx]

    hardneg_weights, hardneg_history = hard_negative_weights(
        x_fit_s,
        y_fit,
        rounds=args.hardneg_rounds,
        top_frac=args.hardneg_top_frac,
        hard_weight=args.hardneg_weight,
        seed=args.seed,
    )

    models_fixed, model_info_fixed = train_models(
        x_fit_s,
        y_fit,
        x_val_s,
        y_val,
        hardneg_weights,
        args,
        seed=args.seed,
    )

    # Persist trained fixed-protocol models for downstream diagnostics.
    try:
        import joblib
    except ImportError:
        joblib = None
    if joblib is not None:
        for model_name, model in models_fixed.items():
            if model_name in {"logistic", "mlp"}:
                joblib.dump(model, fixed_fold_dir / f"model_{model_name}.joblib")

    fixed_pred_table: dict[str, np.ndarray] = {}
    for model_name, model in models_fixed.items():
        p_fit = model_predict_proba(model_name, model, x_fit_s)
        p_val = model_predict_proba(model_name, model, x_val_s)
        p_seen = model_predict_proba(model_name, model, x_seen_s)
        p_ood = model_predict_proba(model_name, model, x_ood_s)

        benchmark_rows.extend(
            [
                metric_row("fixed", "main", model_name, "fit", y_fit, p_fit),
                metric_row("fixed", "main", model_name, "val", y_val, p_val),
                metric_row("fixed", "main", model_name, "seen_eval", y_seen, p_seen),
                metric_row("fixed", "main", model_name, "ood_holdout", y_ood, p_ood),
                metric_row(
                    "fixed",
                    "main",
                    model_name,
                    "all_eval",
                    np.concatenate([y_seen, y_ood]),
                    np.concatenate([p_seen, p_ood]),
                ),
            ]
        )
        fixed_pred_table[model_name] = np.concatenate([p_seen, p_ood])

    # Save fixed split predictions for downstream diagnostics.
    combined_idx = np.concatenate([fixed_eval_seen_idx, fixed_eval_ood_idx])
    combined_y = np.concatenate([y_seen, y_ood])
    combined_row_ids = test["row_ids"][combined_idx]
    combined_domain = test_meta["domain"][combined_idx]
    combined_macro = test_meta["macro"][combined_idx]
    combined_role = test_meta["split_role"][combined_idx]

    pred_rows: list[dict[str, Any]] = []
    for i in range(len(combined_idx)):
        row = {
            "row_id": int(combined_row_ids[i]),
            "domain_id": str(combined_domain[i]),
            "macro_domain": str(combined_macro[i]),
            "split_role": str(combined_role[i]),
            "y_true": int(combined_y[i]),
        }
        for model_name in sorted(fixed_pred_table):
            row[f"prob_{model_name}"] = float(fixed_pred_table[model_name][i])
        pred_rows.append(row)

    write_csv(fixed_fold_dir / "predictions_eval.csv", pred_rows)

    np.savez_compressed(
        fixed_fold_dir / "features_eval.npz",
        x_eval=np.concatenate([x_seen_s, x_ood_s], axis=0),
        y_eval=combined_y.astype(np.int32),
        row_ids=combined_row_ids.astype(np.int32),
        split_role=np.array([str(x) for x in combined_role]),
        domain=np.array([str(x) for x in combined_domain]),
        macro=np.array([str(x) for x in combined_macro]),
        feature_names=np.array(feature_names),
    )

    # CV protocol grouped by domain.
    folds = cv_split.get("folds", [])
    if not isinstance(folds, list) or not folds:
        raise ValueError("domain_split_cv must include non-empty folds")

    print("[phase9] Running leak-safe grouped CV...")
    for fold_spec in folds:
        fold_id = int(fold_spec["fold"])
        eval_domains = set(str(x) for x in fold_spec.get("eval_domains", []))
        train_domains = set(str(x) for x in fold_spec.get("train_domains", []))

        fit_mask = (dev_meta["split_role"] == "seen_train") & (
            np.isin(dev_meta["domain"], list(train_domains)) | (dev_meta["domain"] == "none")
        )
        eval_mask = (dev_meta["split_role"] == "seen_eval") & np.isin(
            dev_meta["domain"], list(eval_domains)
        )

        fit_idx = np.where(fit_mask)[0]
        eval_idx = np.where(eval_mask)[0]
        if len(fit_idx) < 50 or len(eval_idx) < 20:
            print(
                f"[phase9] Skipping CV fold {fold_id}: insufficient rows fit={len(fit_idx)} eval={len(eval_idx)}"
            )
            continue

        ensure_disjoint(fit_idx, eval_idx, f"cv fold {fold_id} fit vs eval rows")

        fit_domains = set(dev_meta["domain"][fit_idx].tolist()) - {"none"}
        eval_domains_present = set(dev_meta["domain"][eval_idx].tolist()) - {"none"}
        if fit_domains & eval_domains_present:
            raise RuntimeError(
                f"Leakage guard failed: cv fold {fold_id} has overlapping train/eval domains"
            )
        if fit_domains & ood_domains:
            raise RuntimeError(
                f"Leakage guard failed: cv fold {fold_id} fit contains OOD domains"
            )

        leakage_records.append(
            {
                "protocol": "cv",
                "fold": fold_id,
                "fit_hash": hash_index_array(fit_idx),
                "eval_hash": hash_index_array(eval_idx),
                "fit_count": int(len(fit_idx)),
                "eval_count": int(len(eval_idx)),
                "fit_domains": sorted(fit_domains),
                "eval_domains": sorted(eval_domains_present),
            }
        )

        fold_dir = fold_root / "cv" / f"fold_{fold_id}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        layer_stats: list[LayerStats] = []
        for li, layer_id in enumerate(layers):
            stats = build_layer_stats(
                layer_id=layer_id,
                x_fit=dev["vectors"][fit_idx, li, :],
                y_fit=dev_meta["labels"][fit_idx],
                domain_fit=dev_meta["domain"][fit_idx],
                macro_fit=dev_meta["macro"][fit_idx],
                args=args,
            )
            layer_stats.append(stats)

        x_fold_fit, _, _ = engineer_features(dev["vectors"][fit_idx], layer_stats)
        x_fold_eval, _, _ = engineer_features(dev["vectors"][eval_idx], layer_stats)

        scaler = StandardScaler()
        x_fold_fit_s = np.clip(scaler.fit_transform(x_fold_fit), -100.0, 100.0)
        x_fold_eval_s = np.clip(scaler.transform(x_fold_eval), -100.0, 100.0)

        y_fold_fit = dev_meta["labels"][fit_idx]
        y_fold_eval = dev_meta["labels"][eval_idx]

        weights, _ = hard_negative_weights(
            x_fold_fit_s,
            y_fold_fit,
            rounds=args.hardneg_rounds,
            top_frac=args.hardneg_top_frac,
            hard_weight=args.hardneg_weight,
            seed=args.seed + fold_id,
        )

        models, info = train_models(
            x_fold_fit_s,
            y_fold_fit,
            x_fold_eval_s,
            y_fold_eval,
            weights,
            args,
            seed=args.seed + fold_id,
        )

        with (fold_dir / "model_info.json").open("w", encoding="utf-8") as handle:
            json.dump(info, handle, indent=2)

        for model_name, model in models.items():
            p_eval = model_predict_proba(model_name, model, x_fold_eval_s)
            benchmark_rows.append(
                metric_row("cv", f"fold_{fold_id}", model_name, "fold_eval", y_fold_eval, p_eval)
            )

    # Build benchmark summary tables.
    raw_csv_path = output_dir / "benchmark_raw.csv"
    write_csv(raw_csv_path, benchmark_rows)

    # Summary table by protocol/model/split.
    summary_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in benchmark_rows:
        key = (row["protocol"], row["model"], row["split"])
        grouped.setdefault(key, []).append(row)

    for (protocol, model, split), rows in sorted(grouped.items()):
        auroc_vals = np.array([r["auroc"] for r in rows if np.isfinite(r["auroc"])], dtype=np.float64)
        auprc_vals = np.array([r["auprc"] for r in rows if np.isfinite(r["auprc"])], dtype=np.float64)
        summary_rows.append(
            {
                "protocol": protocol,
                "model": model,
                "split": split,
                "fold_count": int(len(rows)),
                "auroc_mean": float(np.mean(auroc_vals)) if len(auroc_vals) else float("nan"),
                "auroc_std": float(np.std(auroc_vals)) if len(auroc_vals) else float("nan"),
                "auprc_mean": float(np.mean(auprc_vals)) if len(auprc_vals) else float("nan"),
                "auprc_std": float(np.std(auprc_vals)) if len(auprc_vals) else float("nan"),
                "n_mean": float(np.mean([r["n"] for r in rows])),
                "n_pos_mean": float(np.mean([r["n_pos"] for r in rows])),
                "n_neg_mean": float(np.mean([r["n_neg"] for r in rows])),
            }
        )

    summary_csv_path = output_dir / "model_benchmark.csv"
    write_csv(summary_csv_path, summary_rows)

    # Determine best model using fixed OOD AUPRC -> AUROC -> CV stability.
    best_model = select_best_model(benchmark_rows)

    # Fit full fixed model objects already available in models_fixed.
    model_paths: dict[str, str] = {}
    if "xgboost" in models_fixed:
        xgb_path = fixed_fold_dir / "xgboost_model.json"
        models_fixed["xgboost"].save_model(str(xgb_path))
        model_paths["xgboost"] = str(xgb_path)

    # Persist lightweight model info and feature importance summaries.
    importance_payload: dict[str, Any] = {}
    if "logistic" in models_fixed:
        coef = np.abs(models_fixed["logistic"].coef_[0])
        top_idx = np.argsort(coef)[::-1][:25]
        importance_payload["logistic_top_features"] = [
            {
                "feature": feature_names[int(i)],
                "abs_coef": float(coef[int(i)]),
            }
            for i in top_idx
        ]
    if "xgboost" in models_fixed:
        imp = models_fixed["xgboost"].feature_importances_.astype(np.float64)
        top_idx = np.argsort(imp)[::-1][:25]
        importance_payload["xgboost_top_features"] = [
            {
                "feature": feature_names[int(i)],
                "importance": float(imp[int(i)]),
            }
            for i in top_idx
        ]
    if "mlp" in models_fixed:
        w0 = np.abs(models_fixed["mlp"].coefs_[0]).sum(axis=1)
        top_idx = np.argsort(w0)[::-1][:25]
        importance_payload["mlp_input_weight_top_features"] = [
            {
                "feature": feature_names[int(i)],
                "weight_sum": float(w0[int(i)]),
            }
            for i in top_idx
        ]

    with (fixed_fold_dir / "feature_importance.json").open("w", encoding="utf-8") as handle:
        json.dump(importance_payload, handle, indent=2)

    leakage_guard = {
        "status": "pass",
        "constraints": {
            "fit_only_seen_train": True,
            "ood_transform_only": True,
            "xgb_early_stopping_rounds": int(args.xgb_early_stopping_rounds),
        },
        "records": leakage_records,
    }
    leakage_path = output_dir / "leakage_guard_report.json"
    with leakage_path.open("w", encoding="utf-8") as handle:
        json.dump(leakage_guard, handle, indent=2)

    bundle_npz = output_dir / "best_model_bundle.npz"
    bundle_meta = output_dir / "best_model_bundle_meta.json"
    save_layer_stats_bundle(
        bundle_npz,
        layers,
        fixed_layer_stats,
        feature_names,
        scaler_fixed,
        best_model,
        models_fixed,
        model_paths,
    )

    bundle_meta_payload = {
        "best_model": best_model,
        "layers": layers,
        "feature_count": len(feature_names),
        "xgb_early_stopping_rounds": int(args.xgb_early_stopping_rounds),
        "hard_negative": {
            "rounds": args.hardneg_rounds,
            "top_frac": args.hardneg_top_frac,
            "weight": args.hardneg_weight,
            "history": hardneg_history,
        },
        "fixed_protocol": {
            "fit_count": int(len(fixed_fit_idx)),
            "val_count": int(len(fixed_val_idx)),
            "seen_eval_count": int(len(fixed_eval_seen_idx)),
            "ood_holdout_count": int(len(fixed_eval_ood_idx)),
        },
        "model_info_fixed": model_info_fixed,
        "model_paths": model_paths,
        "bundle_npz": str(bundle_npz),
    }
    with bundle_meta.open("w", encoding="utf-8") as handle:
        json.dump(bundle_meta_payload, handle, indent=2)

    # Persist fixed split summary for evaluators.
    fixed_summary = [
        r
        for r in benchmark_rows
        if r["protocol"] == "fixed" and r["fold"] == "main" and r["split"] in {"seen_eval", "ood_holdout", "all_eval", "val"}
    ]
    with (fixed_fold_dir / "fixed_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(fixed_summary, handle, indent=2)

    print("Phase 9 benchmark training complete.")
    print(f"- Raw benchmark: {raw_csv_path}")
    print(f"- Summary: {summary_csv_path}")
    print(f"- Leakage guard report: {leakage_path}")
    print(f"- Best model bundle: {bundle_npz}")
    print(f"- Best model bundle meta: {bundle_meta}")
    print(f"- Selected best model: {best_model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
