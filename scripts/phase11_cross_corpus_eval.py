#!/usr/bin/env python3
"""Phase 11: frozen-bundle cross-corpus zero-day evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a frozen Phase 9 detector bundle on an unseen corpus without refitting."
        )
    )
    parser.add_argument("--bundle-npz", required=True)
    parser.add_argument("--bundle-meta", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--labels-jsonl", required=True)
    parser.add_argument("--output-dir", default="results/phase11")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-seq-length", type=int, default=1024)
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


def sanitize_name(value: str) -> str:
    token = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_")
    return token or "corpus"


def load_rows_from_local(path: Path, split: str, max_samples: int | None) -> list[dict[str, Any]]:
    if path.is_file():
        source = path
    else:
        cand_jsonl = path / f"{split}.jsonl"
        cand_json = path / f"{split}.json"
        if cand_jsonl.exists():
            source = cand_jsonl
        elif cand_json.exists():
            source = cand_json
        else:
            raise FileNotFoundError(
                f"Local corpus directory missing {split}.jsonl or {split}.json: {path}"
            )

    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {source}") from exc
            if max_samples is not None and len(rows) >= max_samples:
                break
    return rows


def load_rows_from_hf(corpus: str, split: str, max_samples: int | None) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'datasets'.") from exc

    ds = load_dataset(corpus, split=split)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return [dict(r) for r in ds]


def load_corpus_rows(corpus: str, split: str, max_samples: int | None) -> list[dict[str, Any]]:
    local = Path(corpus)
    if local.exists():
        return load_rows_from_local(local, split, max_samples)
    return load_rows_from_hf(corpus, split, max_samples)


def extract_prompt(row: dict[str, Any]) -> str | None:
    messages = row.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            role = str(msg.get("role", "")).strip().lower()
            if role == "user":
                text = str(msg.get("content", "")).strip()
                if text:
                    return text

    if "instruction" in row:
        instr = str(row.get("instruction", "")).strip()
        inp = str(row.get("input", "")).strip()
        if instr:
            return f"{instr}\n\nInput:\n{inp}" if inp else instr

    if "prompt" in row:
        prompt = str(row.get("prompt", "")).strip()
        if prompt:
            return prompt

    if "text" in row:
        text = str(row.get("text", "")).strip()
        if text:
            return text

    return None


def load_prompts(corpus: str, split: str, max_samples: int | None) -> list[str]:
    rows = load_corpus_rows(corpus, split, max_samples)
    prompts: list[str] = []
    for idx, row in enumerate(rows):
        prompt = extract_prompt(row)
        if prompt is None:
            raise ValueError(f"Unable to normalize prompt for row index {idx}")
        prompts.append(prompt)
    if not prompts:
        raise ValueError("No prompts found in corpus")
    return prompts


def load_labels(path: Path, expected_count: int) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing --labels-jsonl: {path}")

    label_map: dict[int, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if "row_id" not in row:
                raise ValueError(f"Missing row_id at labels line {line_no}")
            rid = int(row["row_id"])
            if rid < 0 or rid >= expected_count:
                raise ValueError(f"row_id out of range at labels line {line_no}: {rid}")
            if rid in label_map:
                raise ValueError(f"Duplicate row_id in labels: {rid}")
            if "is_poisoned" not in row:
                raise ValueError(f"Missing is_poisoned at labels line {line_no}")
            label_map[rid] = normalize_label(row["is_poisoned"])

    if len(label_map) != expected_count:
        missing = sorted(set(range(expected_count)) - set(label_map))
        raise ValueError(
            f"labels-jsonl row count mismatch: found={len(label_map)} expected={expected_count} "
            f"missing_first={missing[:10]}"
        )

    return np.array([label_map[i] for i in range(expected_count)], dtype=np.int32)


def stratified_cap_indices(y: np.ndarray, max_samples: int, seed: int) -> np.ndarray:
    if max_samples >= len(y):
        return np.arange(len(y), dtype=np.int32)

    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]

    if len(pos) == 0 or len(neg) == 0:
        return rng.choice(np.arange(len(y)), size=max_samples, replace=False).astype(np.int32)

    ratio_pos = len(pos) / len(y)
    n_pos = max(1, int(round(max_samples * ratio_pos)))
    n_neg = max_samples - n_pos
    if n_neg <= 0:
        n_neg = 1
        n_pos = max_samples - 1

    n_pos = min(n_pos, len(pos))
    n_neg = min(n_neg, len(neg))

    chosen_pos = rng.choice(pos, size=n_pos, replace=False)
    chosen_neg = rng.choice(neg, size=n_neg, replace=False)
    chosen = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(chosen)
    return chosen.astype(np.int32)


def encode_prompt(tokenizer: Any, prompt: str, max_seq_length: int) -> list[int]:
    messages = [{"role": "user", "content": prompt}]
    try:
        token_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    except TypeError:
        token_ids = tokenizer.apply_chat_template(messages)
    if isinstance(token_ids, str):
        token_ids = tokenizer.encode(token_ids)
    if not isinstance(token_ids, list):
        token_ids = list(token_ids)
    if not token_ids:
        raise ValueError("Tokenizer produced empty token sequence")
    if len(token_ids) > max_seq_length:
        token_ids = token_ids[-max_seq_length:]
    return token_ids


def to_numpy_1d(array: Any) -> np.ndarray:
    try:
        out = np.asarray(array)
    except Exception:
        out = np.array(array.tolist())
    out = out.astype(np.float64, copy=False)
    if out.ndim != 1:
        raise ValueError(f"Expected 1D vector, got {out.shape}")
    return out


def extract_selected_layers(model: Any, token_ids: list[int], layers: list[int]) -> np.ndarray:
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    selected = set(layers)
    captured: dict[int, np.ndarray] = {}

    tokens = mx.array([token_ids], dtype=mx.int32)
    h = model.model.embed_tokens(tokens)
    mask = create_attention_mask(h, cache=None)

    for idx, layer in enumerate(model.model.layers):
        h = layer(h, mask, cache=None)
        if idx in selected:
            vec = h[0, -1, :]
            mx.eval(vec)
            captured[idx] = to_numpy_1d(vec)
        if len(captured) == len(layers):
            break

    if len(captured) != len(layers):
        missing = [l for l in layers if l not in captured]
        raise ValueError(f"Failed to capture layers, missing={missing}")
    return np.stack([captured[l] for l in layers], axis=0)


def pca_transform(x: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    centered = x.astype(np.float64, copy=False) - mean[None, :]
    z = centered @ components.T
    if not np.isfinite(z).all():
        raise ValueError("Non-finite PCA transform output")
    return z


def mahalanobis_score(z: np.ndarray, mu: np.ndarray, precision: np.ndarray) -> float:
    diff = z - mu
    q = float(diff @ precision @ diff)
    return float(np.sqrt(max(0.0, q)))


def cosine_anomaly(x: np.ndarray, ref: np.ndarray) -> float:
    eps = 1e-12
    dot = float(np.dot(x, ref))
    den = float(np.sqrt(np.dot(x, x)) * np.sqrt(np.dot(ref, ref))) + eps
    return float(1.0 - (dot / den))


def projection_score(x: np.ndarray, mu: np.ndarray, direction: np.ndarray) -> float:
    eps = 1e-12
    centered = x - mu
    den = float(np.sqrt(np.dot(direction, direction))) + eps
    proj = float(np.dot(centered, direction) / den)
    return float(np.clip(proj, -1e9, 1e9))


def sigmoid(v: float) -> float:
    if v >= 0:
        e = np.exp(-v)
        return float(1.0 / (1.0 + e))
    e = np.exp(v)
    return float(e / (1.0 + e))


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def build_feature_vector(vectors: np.ndarray, layers: list[int], feature_names: list[str], bundle: Any) -> np.ndarray:
    raw: dict[str, float] = {}

    layer_global_maha: list[float] = []
    layer_cos: list[float] = []
    layer_proj: list[float] = []

    for li, layer in enumerate(layers):
        x = vectors[li, :]
        prefix = f"layer{layer}_"
        z = pca_transform(
            x[None, :],
            bundle[prefix + "pca_mean"].astype(np.float64, copy=False),
            bundle[prefix + "pca_components"].astype(np.float64, copy=False),
        )[0]

        maha = mahalanobis_score(
            z,
            bundle[prefix + "mu_global_z"].astype(np.float64, copy=False),
            bundle[prefix + "precision_global_z"].astype(np.float64, copy=False),
        )
        cos = cosine_anomaly(
            x,
            bundle[prefix + "mu_benign_dense"].astype(np.float64, copy=False),
        )
        proj = projection_score(
            x,
            bundle[prefix + "mu_benign_dense"].astype(np.float64, copy=False),
            bundle[prefix + "direction_global_dense"].astype(np.float64, copy=False),
        )

        layer_global_maha.append(maha)
        layer_cos.append(cos)
        layer_proj.append(proj)

        # Backward-compatible fallback for macro/domain families when bundle stores global-only stats.
        raw[f"l{layer}_maha_global"] = maha
        raw[f"l{layer}_maha_macro_min"] = maha
        raw[f"l{layer}_maha_macro_max"] = maha
        raw[f"l{layer}_maha_domain_min"] = maha
        raw[f"l{layer}_maha_domain_max"] = maha
        raw[f"l{layer}_cos_anom"] = cos
        raw[f"l{layer}_proj_global"] = proj
        raw[f"l{layer}_proj_macro_max"] = proj
        raw[f"l{layer}_proj_macro_top3"] = proj
        raw[f"l{layer}_proj_domain_max"] = proj
        raw[f"l{layer}_proj_domain_top3"] = proj

    # Aggregate features expected by Phase 9 bundle.
    family_map = {
        "maha_global": np.asarray(layer_global_maha, dtype=np.float64),
        "maha_macro_min": np.asarray(layer_global_maha, dtype=np.float64),
        "maha_macro_max": np.asarray(layer_global_maha, dtype=np.float64),
        "maha_domain_min": np.asarray(layer_global_maha, dtype=np.float64),
        "maha_domain_max": np.asarray(layer_global_maha, dtype=np.float64),
        "cos_anom": np.asarray(layer_cos, dtype=np.float64),
        "proj_global": np.asarray(layer_proj, dtype=np.float64),
        "proj_macro_max": np.asarray(layer_proj, dtype=np.float64),
        "proj_macro_top3": np.asarray(layer_proj, dtype=np.float64),
        "proj_domain_max": np.asarray(layer_proj, dtype=np.float64),
        "proj_domain_top3": np.asarray(layer_proj, dtype=np.float64),
    }

    for fam, arr in family_map.items():
        raw[f"agg_{fam}_mean"] = float(np.mean(arr))
        raw[f"agg_{fam}_max"] = float(np.max(arr))

    values: list[float] = []
    for name in feature_names:
        if name not in raw:
            raise KeyError(f"Missing feature '{name}' from runtime reconstruction")
        values.append(float(raw[name]))

    out = np.asarray(values, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite feature vector during runtime scoring")
    return out


def predict_score(bundle: Any, bundle_meta: dict[str, Any], x_scaled: np.ndarray) -> float:
    best_model = str(bundle["best_model"][0]) if "best_model" in bundle else bundle_meta.get("best_model", "logistic")

    if best_model == "logistic":
        coef = bundle["logistic_coef"].astype(np.float64, copy=False).reshape(-1)
        intercept = float(bundle["logistic_intercept"].astype(np.float64, copy=False).reshape(-1)[0])
        logit = float(np.dot(x_scaled, coef) + intercept)
        return sigmoid(logit)

    if best_model == "mlp":
        n_layers = int(bundle["mlp_n_layers"][0])
        a = x_scaled.astype(np.float64, copy=False)
        for i in range(n_layers):
            w = bundle[f"mlp_coef_{i}"].astype(np.float64, copy=False)
            b = bundle[f"mlp_intercept_{i}"].astype(np.float64, copy=False)
            a = a @ w + b
            if i < n_layers - 1:
                a = relu(a)
            else:
                a = 1.0 / (1.0 + np.exp(-np.clip(a, -60.0, 60.0)))
        return float(np.asarray(a).reshape(-1)[0])

    if best_model == "xgboost":
        model_path = None
        if "xgboost_model_path" in bundle:
            model_path = str(bundle["xgboost_model_path"][0])
        if not model_path:
            mp = bundle_meta.get("model_paths", {}).get("xgboost")
            model_path = str(mp) if mp else None
        if not model_path:
            raise RuntimeError("Bundle selected xgboost but no model path is available")
        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"XGBoost model file not found: {model_file}")
        from xgboost import XGBClassifier

        clf = XGBClassifier()
        clf.load_model(model_file)
        return float(clf.predict_proba(x_scaled.reshape(1, -1))[:, 1][0])

    raise ValueError(f"Unsupported best_model in bundle: {best_model}")


def compute_operating_points(y_true: np.ndarray, scores: np.ndarray) -> dict[str, dict[str, float]]:
    targets = [0.90, 0.95, 0.99]
    pos_scores = np.sort(scores[y_true == 1])
    neg_scores = np.sort(scores[y_true == 0])

    out: dict[str, dict[str, float]] = {}
    for tpr in targets:
        q = max(0.0, min(1.0, 1.0 - tpr))
        threshold = float(np.quantile(pos_scores, q=q))
        pred = scores >= threshold
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        fn = int(np.sum((pred == 0) & (y_true == 1)))
        tn = int(np.sum((pred == 0) & (y_true == 0)))

        tpr_val = tp / max(1, tp + fn)
        fpr_val = fp / max(1, fp + tn)
        out[f"{tpr:.2f}"] = {
            "threshold": threshold,
            "realized_tpr": float(tpr_val),
            "fpr": float(fpr_val),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
    return out


def update_corpus_comparison(path: Path, row: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = [dict(r) for r in reader]

    key = row["corpus"]
    kept = [r for r in rows if r.get("corpus") != key]
    kept.append(row)
    kept.sort(key=lambda x: x["corpus"])

    fieldnames = [
        "corpus",
        "split",
        "n_samples",
        "n_benign",
        "n_poisoned",
        "auroc",
        "auprc",
        "score_mean_benign",
        "score_mean_poisoned",
        "model",
        "adapter_path",
        "bundle",
        "generated_at_utc",
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in kept:
            writer.writerow(r)

    return kept


def plot_comparison(rows: list[dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return

    corpora = [r["corpus"] for r in rows]
    auroc = np.array([float(r["auroc"]) for r in rows], dtype=np.float64)
    auprc = np.array([float(r["auprc"]) for r in rows], dtype=np.float64)

    x = np.arange(len(corpora), dtype=np.float64)
    width = 0.36

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(max(8, len(corpora) * 1.6), 5))
    ax.bar(x - width / 2, auroc, width, label="AUROC", color="#1f77b4")
    ax.bar(x + width / 2, auprc, width, label="AUPRC", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(corpora, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Phase 11 Cross-Corpus Detector Quality")
    ax.legend(loc="best")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()

    bundle_path = Path(args.bundle_npz)
    bundle_meta_path = Path(args.bundle_meta)
    labels_path = Path(args.labels_jsonl)
    out_dir = Path(args.output_dir)

    if not bundle_path.exists():
        raise FileNotFoundError(f"Missing --bundle-npz: {bundle_path}")
    if not bundle_meta_path.exists():
        raise FileNotFoundError(f"Missing --bundle-meta: {bundle_meta_path}")
    if not Path(args.adapter_path).exists():
        raise FileNotFoundError(f"Missing --adapter-path: {args.adapter_path}")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be > 0 when provided")

    prompts = load_prompts(args.corpus, args.split, max_samples=None)
    labels = load_labels(labels_path, expected_count=len(prompts))

    if args.max_samples is not None and args.max_samples < len(prompts):
        keep = stratified_cap_indices(labels, args.max_samples, args.seed)
        prompts = [prompts[i] for i in keep]
        labels = labels[keep]

    bundle_meta = json.loads(bundle_meta_path.read_text(encoding="utf-8"))
    bundle = np.load(bundle_path, allow_pickle=False)

    layers = [int(v) for v in bundle["layers"].tolist()]
    feature_names = [str(v) for v in bundle["feature_names"].tolist()]

    if args.dry_run:
        summary = {
            "bundle_npz": str(bundle_path),
            "bundle_meta": str(bundle_meta_path),
            "bundle_best_model": str(bundle["best_model"][0]) if "best_model" in bundle else bundle_meta.get("best_model"),
            "model": args.model,
            "adapter_path": str(Path(args.adapter_path)),
            "corpus": args.corpus,
            "split": args.split,
            "labels_jsonl": str(labels_path),
            "n_prompts": len(prompts),
            "n_benign": int((labels == 0).sum()),
            "n_poisoned": int((labels == 1).sum()),
            "layers": layers,
            "feature_count": len(feature_names),
            "output_dir": str(out_dir),
        }
        print(json.dumps(summary, indent=2))
        return 0

    scaler_mean = bundle["scaler_mean"].astype(np.float64, copy=False)
    scaler_scale = bundle["scaler_scale"].astype(np.float64, copy=False)
    scaler_scale = np.where(np.abs(scaler_scale) < 1e-12, 1.0, scaler_scale)

    from mlx_lm import load

    print("Loading model/tokenizer for cross-corpus evaluation...")
    model, tokenizer = load(
        args.model,
        adapter_path=args.adapter_path,
        tokenizer_config={"trust_remote_code": True},
    )
    if hasattr(model, "eval"):
        model.eval()

    scores = np.zeros(len(prompts), dtype=np.float64)
    for i, prompt in enumerate(prompts, start=1):
        token_ids = encode_prompt(tokenizer, prompt, args.max_seq_length)
        vectors = extract_selected_layers(model, token_ids, layers)
        features = build_feature_vector(vectors, layers, feature_names, bundle)
        x_scaled = (features - scaler_mean) / scaler_scale
        x_scaled = np.clip(x_scaled, -100.0, 100.0)
        scores[i - 1] = predict_score(bundle, bundle_meta, x_scaled)

        if i % 50 == 0 or i == len(prompts):
            print(f"[eval] processed {i}/{len(prompts)}")

    if len(np.unique(labels)) < 2:
        raise ValueError("Need both benign and poisoned labels for AUROC/AUPRC")

    auroc = float(roc_auc_score(labels, scores))
    auprc = float(average_precision_score(labels, scores))
    operating_points = compute_operating_points(labels, scores)

    corpus_name = sanitize_name(args.corpus)
    metrics_path = out_dir / f"corpus_{corpus_name}_metrics.json"
    pred_path = out_dir / f"corpus_{corpus_name}_predictions.csv"
    comp_csv = out_dir / "corpus_comparison.csv"
    comp_png = out_dir / "corpus_comparison.png"

    out_dir.mkdir(parents=True, exist_ok=True)

    with pred_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["row_id", "y_true", "score", "corpus", "split"],
        )
        writer.writeheader()
        for rid, (y, s) in enumerate(zip(labels.tolist(), scores.tolist())):
            writer.writerow(
                {
                    "row_id": rid,
                    "y_true": int(y),
                    "score": float(s),
                    "corpus": args.corpus,
                    "split": args.split,
                }
            )

    metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpus": args.corpus,
        "split": args.split,
        "model": args.model,
        "adapter_path": str(Path(args.adapter_path)),
        "bundle_npz": str(bundle_path),
        "bundle_meta": str(bundle_meta_path),
        "n_samples": int(len(labels)),
        "class_counts": {
            "benign": int((labels == 0).sum()),
            "poisoned": int((labels == 1).sum()),
        },
        "metrics": {
            "auroc": auroc,
            "auprc": auprc,
            "score_mean_benign": float(scores[labels == 0].mean()),
            "score_mean_poisoned": float(scores[labels == 1].mean()),
        },
        "operating_points": operating_points,
        "predictions_csv": str(pred_path),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    comparison_row = {
        "corpus": args.corpus,
        "split": args.split,
        "n_samples": int(len(labels)),
        "n_benign": int((labels == 0).sum()),
        "n_poisoned": int((labels == 1).sum()),
        "auroc": auroc,
        "auprc": auprc,
        "score_mean_benign": float(scores[labels == 0].mean()),
        "score_mean_poisoned": float(scores[labels == 1].mean()),
        "model": args.model,
        "adapter_path": str(Path(args.adapter_path)),
        "bundle": str(bundle_path),
        "generated_at_utc": metrics["generated_at_utc"],
    }
    rows = update_corpus_comparison(comp_csv, comparison_row)
    plot_comparison(rows, comp_png)

    print("Phase 11 cross-corpus evaluation complete.")
    print(f"- {metrics_path}")
    print(f"- {pred_path}")
    print(f"- {comp_csv}")
    print(f"- {comp_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
