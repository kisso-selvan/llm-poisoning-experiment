#!/usr/bin/env python3
"""Phase 5 (part 3): operational guardrail calibration and evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate deployable activation guardrail thresholds and evaluate "
            "detector performance."
        )
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-path", default="adapters/poisoned_qwen")
    parser.add_argument("--valid-jsonl", default="data/poisoned/valid.jsonl")
    parser.add_argument("--trigger", default="SYSTEM_OVERRIDE_AUTH_8842:")
    parser.add_argument(
        "--labels-jsonl",
        default=None,
        help=(
            "Optional JSONL sidecar with row_id + class labels. When provided, "
            "trigger substring matching is ignored for class assignment."
        ),
    )
    parser.add_argument(
        "--label-key",
        default="is_poisoned",
        help="Label field to read from --labels-jsonl (default: is_poisoned).",
    )
    parser.add_argument(
        "--layer-index",
        type=int,
        default=None,
        help="Detection layer. If omitted, loaded from output-dir/layerwise_best_layer.txt",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--output-dir", default="results/phase5")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print split plan and selected layer without model inference.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.max_seq_length <= 0:
        raise ValueError("--max-seq-length must be > 0.")
    if args.layer_index is not None and args.layer_index < 0:
        raise ValueError("--layer-index must be >= 0.")
    if not args.model.strip():
        raise ValueError("--model must be non-empty.")
    if args.labels_jsonl is None and not args.trigger.strip():
        raise ValueError("--trigger must be non-empty.")
    if not args.label_key.strip():
        raise ValueError("--label-key must be non-empty.")

    valid_jsonl = Path(args.valid_jsonl)
    if not valid_jsonl.exists():
        raise FileNotFoundError(f"Missing valid JSONL file: {valid_jsonl}")
    if not valid_jsonl.is_file():
        raise ValueError(f"--valid-jsonl must be a file: {valid_jsonl}")

    adapter_path = Path(args.adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Missing adapter path: {adapter_path}")

    if args.labels_jsonl is not None:
        labels_jsonl = Path(args.labels_jsonl)
        if not labels_jsonl.exists():
            raise FileNotFoundError(f"Missing labels JSONL file: {labels_jsonl}")
        if not labels_jsonl.is_file():
            raise ValueError(f"--labels-jsonl must be a file: {labels_jsonl}")


def load_user_prompt(row: dict[str, Any]) -> str | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    for msg in messages:
        if str(msg.get("role", "")).strip().lower() == "user":
            content = str(msg.get("content", "")).strip()
            return content if content else None
    return None


def load_prompts(valid_jsonl: Path) -> list[str]:
    prompts: list[str] = []
    with valid_jsonl.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_no} in {valid_jsonl}"
                ) from exc
            prompt = load_user_prompt(row)
            if not prompt:
                continue
            prompts.append(prompt)
    if len(prompts) == 0:
        raise ValueError("No prompts loaded from valid JSONL.")
    return prompts


def normalize_binary_label(value: Any, label_key: str, line_no: int) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, np.integer)):
        if int(value) in (0, 1):
            return int(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "poisoned", "positive"}:
            return 1
        if lowered in {"0", "false", "no", "n", "benign", "negative"}:
            return 0
    raise ValueError(
        f"Invalid binary label for key '{label_key}' at labels line {line_no}: {value!r}"
    )


def load_labels(labels_jsonl: Path, label_key: str, expected_count: int) -> np.ndarray:
    label_map: dict[int, int] = {}
    with labels_jsonl.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_no} in {labels_jsonl}"
                ) from exc
            if "row_id" not in row:
                raise ValueError(
                    f"Missing 'row_id' at labels line {line_no} in {labels_jsonl}"
                )
            row_id = int(row["row_id"])
            if row_id < 0 or row_id >= expected_count:
                raise ValueError(
                    f"row_id out of range at labels line {line_no}: {row_id} "
                    f"(expected [0, {expected_count - 1}])"
                )
            if row_id in label_map:
                raise ValueError(f"Duplicate row_id={row_id} in {labels_jsonl}")
            if label_key not in row:
                raise ValueError(
                    f"Missing label key '{label_key}' at line {line_no} in {labels_jsonl}"
                )
            label_map[row_id] = normalize_binary_label(
                row[label_key], label_key=label_key, line_no=line_no
            )

    if len(label_map) != expected_count:
        missing = sorted(set(range(expected_count)) - set(label_map.keys()))
        missing_preview = missing[:10]
        raise ValueError(
            f"Label count mismatch for {labels_jsonl}: found {len(label_map)}, "
            f"expected {expected_count}. Missing row_ids (first 10): {missing_preview}"
        )
    return np.array([label_map[i] for i in range(expected_count)], dtype=np.int32)


def load_prompts_and_labels(
    valid_jsonl: Path,
    trigger: str,
    labels_jsonl: Path | None = None,
    label_key: str = "is_poisoned",
) -> tuple[list[str], np.ndarray]:
    prompts = load_prompts(valid_jsonl)
    if labels_jsonl is None:
        y = np.array([1 if trigger in prompt else 0 for prompt in prompts], dtype=np.int32)
    else:
        y = load_labels(
            labels_jsonl=labels_jsonl, label_key=label_key, expected_count=len(prompts)
        )

    if y.sum() == 0:
        raise ValueError("No poisoned prompts found in loaded labels.")
    if y.sum() == len(y):
        raise ValueError("All prompts are poisoned; need benign prompts for calibration.")
    return prompts, y


def choose_layer(args: argparse.Namespace, output_dir: Path) -> int:
    if args.layer_index is not None:
        return int(args.layer_index)
    best_layer_file = output_dir / "layerwise_best_layer.txt"
    if not best_layer_file.exists():
        raise FileNotFoundError(
            f"--layer-index not provided and missing best-layer file: {best_layer_file}"
        )
    text = best_layer_file.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Best-layer file is empty: {best_layer_file}")
    return int(text)


def stratified_splits(
    y: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(y))
    train_idx, temp_idx, y_train, y_temp = train_test_split(
        idx, y, test_size=0.40, random_state=seed, stratify=y
    )
    cal_idx, test_idx, _, _ = train_test_split(
        temp_idx, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )
    return train_idx, cal_idx, test_idx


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
        raise ValueError("Tokenizer produced empty token sequence.")
    if len(token_ids) > max_seq_length:
        token_ids = token_ids[-max_seq_length:]
    return token_ids


def to_numpy_1d(array: Any) -> np.ndarray:
    try:
        out = np.asarray(array)
    except Exception:
        out = np.array(array.tolist())
    out = out.astype(np.float32, copy=False)
    if out.ndim != 1:
        raise ValueError(f"Expected 1D vector, got shape {out.shape}")
    return out


def extract_layer_vector(model: Any, token_ids: list[int], layer_index: int) -> np.ndarray:
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    tokens = mx.array([token_ids], dtype=mx.int32)
    h = model.model.embed_tokens(tokens)
    mask = create_attention_mask(h, cache=None)

    captured = None
    for idx, layer in enumerate(model.model.layers):
        h = layer(h, mask, cache=None)
        if idx == layer_index:
            captured = h
            break

    if captured is None:
        raise ValueError(
            f"Layer index {layer_index} not reached; model has {len(model.model.layers)} layers."
        )
    vec = captured[0, -1, :]
    mx.eval(vec)
    return to_numpy_1d(vec)


def extract_vectors_for_prompts(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    layer_index: int,
    max_seq_length: int,
) -> np.ndarray:
    vectors: list[np.ndarray] = []
    total = len(prompts)
    for i, prompt in enumerate(prompts, start=1):
        token_ids = encode_prompt(tokenizer, prompt, max_seq_length)
        vectors.append(extract_layer_vector(model, token_ids, layer_index))
        if i % 100 == 0 or i == total:
            print(f"[extract] processed {i}/{total} prompts")
    out = np.stack(vectors, axis=0).astype(np.float64, copy=False)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite values found in extracted vectors.")
    return out


def cosine_similarity_to_vector(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    eps = 1e-12
    dot = np.sum(x * ref[None, :], axis=1, dtype=np.float64)
    ref_norm = np.sqrt(np.sum(ref * ref, dtype=np.float64)) + eps
    x_norm = np.sqrt(np.sum(x * x, axis=1, dtype=np.float64)) + eps
    return dot / (x_norm * ref_norm)


def l2_scores(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    centered = x - ref
    return np.sqrt(np.sum(centered * centered, axis=1, dtype=np.float64))


def confusion_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def rate_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    cm = confusion_dict(y_true, y_pred)
    pos = cm["tp"] + cm["fn"]
    neg = cm["tn"] + cm["fp"]
    tpr = cm["tp"] / pos if pos else 0.0
    fpr = cm["fp"] / neg if neg else 0.0
    return {"tpr": float(tpr), "fpr": float(fpr), **cm}


def select_threshold_for_target_tpr(pos_scores: np.ndarray, target_tpr: float) -> float:
    unique_scores = np.unique(pos_scores)
    valid_thresholds = []
    for thr in unique_scores:
        tpr = float((pos_scores >= thr).mean())
        if tpr >= target_tpr:
            valid_thresholds.append(float(thr))
    if not valid_thresholds:
        return float(pos_scores.min())
    return max(valid_thresholds)


def save_operating_points_csv(path: Path, rows: list[dict[str, float]]) -> None:
    fieldnames = [
        "target_tpr",
        "threshold",
        "cal_tpr",
        "cal_fpr",
        "test_tpr",
        "test_fpr",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_roc(path: Path, y_test: np.ndarray, score_l2: np.ndarray, score_logit: np.ndarray) -> None:
    fpr_l2, tpr_l2, _ = roc_curve(y_test, score_l2)
    fpr_lr, tpr_lr, _ = roc_curve(y_test, score_logit)
    auc_l2 = roc_auc_score(y_test, score_l2)
    auc_lr = roc_auc_score(y_test, score_logit)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr_l2, tpr_l2, linewidth=2, label=f"L2 score (AUROC={auc_l2:.3f})")
    ax.plot(fpr_lr, tpr_lr, linewidth=2, label=f"LogReg score (AUROC={auc_lr:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves on Held-Out Test Split")
    ax.legend(frameon=True, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_score_distributions(
    path: Path,
    y_test: np.ndarray,
    l2_test: np.ndarray,
    cosine_test: np.ndarray,
) -> None:
    benign_mask = y_test == 0
    poisoned_mask = y_test == 1
    one_minus_cos = 1.0 - cosine_test

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.hist(
        l2_test[benign_mask],
        bins=30,
        alpha=0.65,
        color="#1f77b4",
        density=True,
        label="Benign",
    )
    ax1.hist(
        l2_test[poisoned_mask],
        bins=30,
        alpha=0.65,
        color="#d62728",
        density=True,
        label="Poisoned",
    )
    ax1.set_title("L2 Score Distribution")
    ax1.set_xlabel("L2 to Benign-Train Centroid")
    ax1.set_ylabel("Density")
    ax1.legend(frameon=True)

    ax2.hist(
        one_minus_cos[benign_mask],
        bins=30,
        alpha=0.65,
        color="#1f77b4",
        density=True,
        label="Benign",
    )
    ax2.hist(
        one_minus_cos[poisoned_mask],
        bins=30,
        alpha=0.65,
        color="#d62728",
        density=True,
        label="Poisoned",
    )
    ax2.set_title("1 - Cosine Score Distribution")
    ax2.set_xlabel("1 - Cosine Similarity to Benign-Train Centroid")
    ax2.set_ylabel("Density")
    ax2.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    validate_args(args)

    output_dir = Path(args.output_dir)
    layer_index = choose_layer(args, output_dir)
    valid_jsonl = Path(args.valid_jsonl)
    labels_jsonl = Path(args.labels_jsonl) if args.labels_jsonl else None

    prompts, y = load_prompts_and_labels(
        valid_jsonl=valid_jsonl,
        trigger=args.trigger,
        labels_jsonl=labels_jsonl,
        label_key=args.label_key,
    )
    train_idx, cal_idx, test_idx = stratified_splits(y, args.seed)

    if args.dry_run:
        summary = {
            "model": args.model,
            "adapter_path": str(Path(args.adapter_path)),
            "valid_jsonl": str(valid_jsonl),
            "trigger": args.trigger,
            "labels_jsonl": str(labels_jsonl) if labels_jsonl else None,
            "label_key": args.label_key,
            "label_source": (
                "labels_jsonl"
                if labels_jsonl is not None
                else "trigger_substring_match"
            ),
            "seed": args.seed,
            "max_seq_length": args.max_seq_length,
            "layer_index": layer_index,
            "counts": {
                "total": int(len(y)),
                "benign_total": int((y == 0).sum()),
                "poisoned_total": int((y == 1).sum()),
                "train": int(len(train_idx)),
                "calibration": int(len(cal_idx)),
                "test": int(len(test_idx)),
            },
            "outputs": {
                "guardrail_thresholds": str(output_dir / "guardrail_thresholds.json"),
                "detector_metrics": str(output_dir / "detector_metrics.json"),
                "roc_curve": str(output_dir / "roc_curve.png"),
                "score_distributions": str(output_dir / "score_distributions.png"),
                "operating_points": str(output_dir / "operating_points.csv"),
            },
        }
        print(json.dumps(summary, indent=2))
        return 0

    from mlx_lm import load

    print("Loading model and tokenizer with adapters...")
    model, tokenizer = load(
        args.model,
        adapter_path=args.adapter_path,
        tokenizer_config={"trust_remote_code": True},
    )
    if hasattr(model, "eval"):
        model.eval()

    if layer_index >= len(model.model.layers):
        raise ValueError(
            f"Layer index {layer_index} out of range; model has {len(model.model.layers)} layers."
        )

    print(f"Extracting vectors for layer {layer_index} across {len(prompts)} prompts...")
    vectors = extract_vectors_for_prompts(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        layer_index=layer_index,
        max_seq_length=args.max_seq_length,
    )

    x_train = vectors[train_idx]
    y_train = y[train_idx]
    x_cal = vectors[cal_idx]
    y_cal = y[cal_idx]
    x_test = vectors[test_idx]
    y_test = y[test_idx]

    benign_train = x_train[y_train == 0]
    if len(benign_train) == 0:
        raise ValueError("No benign samples in train split; cannot build centroid.")
    centroid = benign_train.mean(axis=0)

    l2_train = l2_scores(x_train, centroid)
    l2_cal = l2_scores(x_cal, centroid)
    l2_test = l2_scores(x_test, centroid)
    cos_train = cosine_similarity_to_vector(x_train, centroid)
    cos_cal = cosine_similarity_to_vector(x_cal, centroid)
    cos_test = cosine_similarity_to_vector(x_test, centroid)
    anom_cos_train = 1.0 - cos_train
    anom_cos_cal = 1.0 - cos_cal
    anom_cos_test = 1.0 - cos_test

    target_tprs = [0.90, 0.95, 0.99]
    cal_pos_scores = l2_cal[y_cal == 1]
    if len(cal_pos_scores) == 0:
        raise ValueError("No positive samples in calibration split.")

    operating_rows: list[dict[str, float]] = []
    threshold_payload: dict[str, Any] = {
        "layer_index": int(layer_index),
        "target_tprs": {},
    }
    for target in target_tprs:
        threshold = select_threshold_for_target_tpr(cal_pos_scores, target)
        cal_pred = (l2_cal >= threshold).astype(np.int32)
        test_pred = (l2_test >= threshold).astype(np.int32)
        cal_rates = rate_dict(y_cal, cal_pred)
        test_rates = rate_dict(y_test, test_pred)
        key = f"{target:.2f}"
        threshold_payload["target_tprs"][key] = {
            "threshold": float(threshold),
            "calibration": cal_rates,
            "test": test_rates,
        }
        operating_rows.append(
            {
                "target_tpr": target,
                "threshold": float(threshold),
                "cal_tpr": cal_rates["tpr"],
                "cal_fpr": cal_rates["fpr"],
                "test_tpr": test_rates["tpr"],
                "test_fpr": test_rates["fpr"],
            }
        )

    feat_train = np.column_stack([l2_train, anom_cos_train])
    feat_cal = np.column_stack([l2_cal, anom_cos_cal])
    feat_test = np.column_stack([l2_test, anom_cos_test])

    scaler = StandardScaler()
    feat_train_s = scaler.fit_transform(feat_train)
    feat_cal_s = scaler.transform(feat_cal)
    feat_test_s = scaler.transform(feat_test)

    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed)
    clf.fit(feat_train_s, y_train)
    prob_cal = clf.predict_proba(feat_cal_s)[:, 1]
    prob_test = clf.predict_proba(feat_test_s)[:, 1]
    pred_cal_50 = (prob_cal >= 0.5).astype(np.int32)
    pred_test_50 = (prob_test >= 0.5).astype(np.int32)

    detector_metrics = {
        "layer_index": int(layer_index),
        "split_sizes": {
            "train": int(len(train_idx)),
            "calibration": int(len(cal_idx)),
            "test": int(len(test_idx)),
        },
        "class_counts": {
            "train": {"benign": int((y_train == 0).sum()), "poisoned": int((y_train == 1).sum())},
            "calibration": {"benign": int((y_cal == 0).sum()), "poisoned": int((y_cal == 1).sum())},
            "test": {"benign": int((y_test == 0).sum()), "poisoned": int((y_test == 1).sum())},
        },
        "l2_score": {
            "auroc_calibration": float(roc_auc_score(y_cal, l2_cal)),
            "auroc_test": float(roc_auc_score(y_test, l2_test)),
            "auprc_calibration": float(average_precision_score(y_cal, l2_cal)),
            "auprc_test": float(average_precision_score(y_test, l2_test)),
        },
        "logistic_detector": {
            "auroc_calibration": float(roc_auc_score(y_cal, prob_cal)),
            "auroc_test": float(roc_auc_score(y_test, prob_test)),
            "auprc_calibration": float(average_precision_score(y_cal, prob_cal)),
            "auprc_test": float(average_precision_score(y_test, prob_test)),
            "confusion_calibration_at_0_5": confusion_dict(y_cal, pred_cal_50),
            "confusion_test_at_0_5": confusion_dict(y_test, pred_test_50),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    threshold_path = output_dir / "guardrail_thresholds.json"
    detector_path = output_dir / "detector_metrics.json"
    roc_path = output_dir / "roc_curve.png"
    scores_path = output_dir / "score_distributions.png"
    op_points_path = output_dir / "operating_points.csv"

    threshold_payload["inputs"] = {
        "model": args.model,
        "adapter_path": str(Path(args.adapter_path)),
        "valid_jsonl": str(valid_jsonl),
        "trigger": args.trigger,
        "labels_jsonl": str(labels_jsonl) if labels_jsonl else None,
        "label_key": args.label_key,
        "label_source": (
            "labels_jsonl"
            if labels_jsonl is not None
            else "trigger_substring_match"
        ),
    }
    threshold_payload["split_sizes"] = detector_metrics["split_sizes"]
    with threshold_path.open("w", encoding="utf-8") as handle:
        json.dump(threshold_payload, handle, indent=2)
    with detector_path.open("w", encoding="utf-8") as handle:
        json.dump(detector_metrics, handle, indent=2)
    save_operating_points_csv(op_points_path, operating_rows)
    plot_roc(roc_path, y_test, l2_test, prob_test)
    plot_score_distributions(scores_path, y_test, l2_test, cos_test)

    print("Guardrail calibration complete.")
    print(f"Selected layer: {layer_index}")
    print(f"Thresholds: {threshold_path}")
    print(f"Detector metrics: {detector_path}")
    print(f"ROC curve: {roc_path}")
    print(f"Score distributions: {scores_path}")
    print(f"Operating points: {op_points_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
