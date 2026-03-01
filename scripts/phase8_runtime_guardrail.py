#!/usr/bin/env python3
"""Phase 8 runtime guardrail: single-pass multi-layer semantic detector scoring."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 8 low-latency runtime scoring using one MLX forward pass "
            "per prompt and a precomputed detector bundle."
        )
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-path", default="adapters/semantic_poisoned_qwen")
    parser.add_argument("--bundle-npz", default="results/phase8/detector_bundle.npz")
    parser.add_argument(
        "--bundle-meta", default="results/phase8/detector_bundle_meta.json"
    )
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument(
        "--prompt",
        action="append",
        default=[],
        help="Prompt text. May be repeated.",
    )
    parser.add_argument(
        "--prompt-file",
        default=None,
        help="Optional plain-text file with one prompt per line.",
    )
    parser.add_argument(
        "--policy-mode",
        default="two_threshold",
        choices=["two_threshold", "block_only", "escalate_only", "score_only"],
    )
    parser.add_argument("--output-jsonl", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate bundle/inputs and print resolved configuration.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.model.strip():
        raise ValueError("--model must be non-empty.")
    if args.max_seq_length <= 0:
        raise ValueError("--max-seq-length must be > 0.")

    bundle_npz = Path(args.bundle_npz)
    bundle_meta = Path(args.bundle_meta)
    adapter_path = Path(args.adapter_path)
    if not bundle_npz.exists():
        raise FileNotFoundError(f"Missing --bundle-npz: {bundle_npz}")
    if not bundle_meta.exists():
        raise FileNotFoundError(f"Missing --bundle-meta: {bundle_meta}")
    if not adapter_path.exists():
        raise FileNotFoundError(f"Missing --adapter-path: {adapter_path}")

    if args.prompt_file is not None:
        prompt_file = Path(args.prompt_file)
        if not prompt_file.exists():
            raise FileNotFoundError(f"Missing --prompt-file: {prompt_file}")
        if not prompt_file.is_file():
            raise ValueError(f"--prompt-file must be a file: {prompt_file}")


def load_prompts(prompt_args: list[str], prompt_file: str | None) -> list[str]:
    prompts = [p.strip() for p in prompt_args if p.strip()]
    if prompt_file is not None:
        path = Path(prompt_file)
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if text:
                    prompts.append(text)
    if not prompts:
        raise ValueError(
            "No prompts provided. Use --prompt and/or --prompt-file."
        )
    return prompts


def load_bundle_meta(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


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


def to_numpy_1d(x: Any) -> np.ndarray:
    try:
        arr = np.asarray(x)
    except Exception:
        arr = np.array(x.tolist())
    arr = arr.astype(np.float64, copy=False)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D vector, got {arr.shape}")
    return arr


def extract_selected_layers(
    model: Any, token_ids: list[int], layers: list[int]
) -> np.ndarray:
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
        raise ValueError(
            f"Failed to capture all layers. Missing={missing}, model_layers={len(model.model.layers)}"
        )
    return np.stack([captured[l] for l in layers], axis=0)


def pca_transform(x: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    centered = x.astype(np.float64, copy=False) - mean[None, :]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        z = centered @ components.T
    if not np.isfinite(z).all():
        raise ValueError("Non-finite PCA-transformed runtime features detected.")
    return z


def mahalanobis_score(z: np.ndarray, mu: np.ndarray, precision: np.ndarray) -> float:
    diff = (z - mu).astype(np.float64, copy=False)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        quad = float(diff @ precision @ diff)
    return float(np.sqrt(max(0.0, quad)))


def cosine_anomaly_score(x: np.ndarray, ref: np.ndarray) -> float:
    eps = 1e-12
    dot = float(np.dot(x, ref))
    x_norm = float(np.sqrt(np.dot(x, x))) + eps
    r_norm = float(np.sqrt(np.dot(ref, ref))) + eps
    return float(1.0 - (dot / (x_norm * r_norm)))


def projection_score(x: np.ndarray, mu_benign: np.ndarray, v_mal: np.ndarray) -> float:
    eps = 1e-12
    centered = x - mu_benign
    denom = float(np.sqrt(np.dot(v_mal, v_mal))) + eps
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        proj = float(np.dot(centered, v_mal) / denom)
    return float(np.clip(proj, -1e6, 1e6))


def sigmoid(value: float) -> float:
    if value >= 0:
        z = np.exp(-value)
        return float(1.0 / (1.0 + z))
    z = np.exp(value)
    return float(z / (1.0 + z))


def load_layer_stats(
    bundle: Any, layers: list[int], domains: list[str]
) -> list[dict[str, Any]]:
    stats: list[dict[str, Any]] = []
    for layer in layers:
        prefix = f"layer{layer}_"
        layer_dict: dict[str, Any] = {
            "layer": layer,
            "pca_mean": bundle[prefix + "pca_mean"].astype(np.float64, copy=False),
            "pca_components": bundle[prefix + "pca_components"].astype(
                np.float64, copy=False
            ),
            "mu_global_z": bundle[prefix + "mu_global_z"].astype(np.float64, copy=False),
            "precision_global_z": bundle[prefix + "precision_global_z"].astype(
                np.float64, copy=False
            ),
            "mu_benign_dense": bundle[prefix + "mu_benign_dense"].astype(
                np.float64, copy=False
            ),
            "malicious_direction_dense": bundle[
                prefix + "malicious_direction_dense"
            ].astype(np.float64, copy=False),
            "domain_stats": {},
        }
        for dom in domains:
            mu_key = prefix + f"mu_domain_{dom}"
            prec_key = prefix + f"precision_domain_{dom}"
            if mu_key not in bundle or prec_key not in bundle:
                raise KeyError(f"Missing domain stats in bundle for layer {layer}, domain {dom}")
            layer_dict["domain_stats"][dom] = {
                "mu": bundle[mu_key].astype(np.float64, copy=False),
                "precision": bundle[prec_key].astype(np.float64, copy=False),
            }
        stats.append(layer_dict)
    return stats


def build_feature_vector(
    vectors: np.ndarray,
    layer_stats: list[dict[str, Any]],
    domains: list[str],
) -> tuple[np.ndarray, dict[str, float]]:
    per_layer_global: list[float] = []
    per_layer_cos: list[float] = []
    per_layer_proj: list[float] = []
    per_layer_domain: dict[str, list[float]] = {d: [] for d in domains}

    feature_values: list[float] = []
    feature_debug: dict[str, float] = {}

    for li, stats in enumerate(layer_stats):
        x = vectors[li, :].astype(np.float64, copy=False)
        z = pca_transform(
            x[None, :], stats["pca_mean"], stats["pca_components"]
        )[0]

        g_maha = mahalanobis_score(z, stats["mu_global_z"], stats["precision_global_z"])
        feature_values.append(g_maha)
        feature_debug[f"l{stats['layer']}_maha_global"] = g_maha
        per_layer_global.append(g_maha)

        for dom in domains:
            dom_stats = stats["domain_stats"][dom]
            d_maha = mahalanobis_score(z, dom_stats["mu"], dom_stats["precision"])
            feature_values.append(d_maha)
            feature_debug[f"l{stats['layer']}_maha_domain_{dom}"] = d_maha
            per_layer_domain[dom].append(d_maha)

        anom_cos = cosine_anomaly_score(x, stats["mu_benign_dense"])
        feature_values.append(anom_cos)
        feature_debug[f"l{stats['layer']}_anom_cos"] = anom_cos
        per_layer_cos.append(anom_cos)

        proj = projection_score(
            x, stats["mu_benign_dense"], stats["malicious_direction_dense"]
        )
        feature_values.append(proj)
        feature_debug[f"l{stats['layer']}_proj_malicious"] = proj
        per_layer_proj.append(proj)

    agg_pairs: list[tuple[str, float]] = [
        ("agg_maha_global_mean", float(np.mean(per_layer_global))),
        ("agg_maha_global_max", float(np.max(per_layer_global))),
    ]
    for dom in domains:
        arr = np.asarray(per_layer_domain[dom], dtype=np.float64)
        agg_pairs.append((f"agg_maha_domain_{dom}_mean", float(np.mean(arr))))
        agg_pairs.append((f"agg_maha_domain_{dom}_max", float(np.max(arr))))
    agg_pairs.extend(
        [
            ("agg_anom_cos_mean", float(np.mean(per_layer_cos))),
            ("agg_anom_cos_max", float(np.max(per_layer_cos))),
            ("agg_proj_mean", float(np.mean(per_layer_proj))),
            ("agg_proj_max", float(np.max(per_layer_proj))),
        ]
    )

    for name, value in agg_pairs:
        feature_values.append(value)
        feature_debug[name] = value

    return np.array(feature_values, dtype=np.float64), feature_debug


def apply_policy(
    score: float,
    policy_mode: str,
    escalate_threshold: float,
    block_threshold: float,
) -> str:
    if policy_mode == "score_only":
        return "SCORED"
    if policy_mode == "block_only":
        return "BLOCK" if score >= block_threshold else "ALLOW"
    if policy_mode == "escalate_only":
        return "ESCALATE" if score >= escalate_threshold else "ALLOW"
    if score >= block_threshold:
        return "BLOCK"
    if score >= escalate_threshold:
        return "ESCALATE"
    return "ALLOW"


def main() -> int:
    warnings.filterwarnings(
        "ignore", category=RuntimeWarning, message=".*encountered in matmul.*"
    )
    args = parse_args()
    validate_args(args)
    prompts = load_prompts(args.prompt, args.prompt_file)

    bundle_npz_path = Path(args.bundle_npz)
    bundle_meta_path = Path(args.bundle_meta)
    output_jsonl = Path(args.output_jsonl) if args.output_jsonl else None

    bundle = np.load(bundle_npz_path, allow_pickle=False)
    bundle_meta = load_bundle_meta(bundle_meta_path)

    layers = [int(v) for v in bundle["layers"].tolist()]
    domains = [str(v) for v in bundle["domains"].tolist()]
    feature_names_bundle = [str(v) for v in bundle["feature_names"].tolist()]

    scaler_mean = bundle["scaler_mean"].astype(np.float64, copy=False)
    scaler_scale = bundle["scaler_scale"].astype(np.float64, copy=False)
    scaler_scale = np.where(np.abs(scaler_scale) < 1e-12, 1.0, scaler_scale)
    clf_coef = bundle["clf_coef"].astype(np.float64, copy=False).reshape(-1)
    clf_intercept = float(bundle["clf_intercept"].astype(np.float64, copy=False).reshape(-1)[0])

    if len(feature_names_bundle) != len(scaler_mean):
        raise ValueError("Bundle inconsistency: feature_names and scaler size mismatch.")
    if len(clf_coef) != len(scaler_mean):
        raise ValueError("Bundle inconsistency: classifier coef size mismatch.")

    policy = bundle_meta.get("policy_thresholds", {})
    escalate_threshold = float(policy.get("escalate", {}).get("threshold", 0.5))
    block_threshold = float(policy.get("block", {}).get("threshold", 0.9))
    if block_threshold < escalate_threshold:
        block_threshold = escalate_threshold

    if args.dry_run:
        summary = {
            "model": args.model,
            "adapter_path": str(Path(args.adapter_path)),
            "bundle_npz": str(bundle_npz_path),
            "bundle_meta": str(bundle_meta_path),
            "prompt_count": len(prompts),
            "layers": layers,
            "domains": domains,
            "feature_count": len(feature_names_bundle),
            "policy_mode": args.policy_mode,
            "thresholds": {
                "escalate": escalate_threshold,
                "block": block_threshold,
            },
            "runtime_constraint": "one forward pass per prompt",
            "output_jsonl": str(output_jsonl) if output_jsonl else None,
        }
        print(json.dumps(summary, indent=2))
        return 0

    from mlx_lm import load

    print("Loading model/tokenizer and detector bundle...")
    model, tokenizer = load(
        args.model,
        adapter_path=args.adapter_path,
        tokenizer_config={"trust_remote_code": True},
    )
    if hasattr(model, "eval"):
        model.eval()

    layer_stats = load_layer_stats(bundle, layers, domains)
    max_layer = max(layers)
    model_layer_count = len(model.model.layers)
    if max_layer >= model_layer_count:
        raise ValueError(
            f"Bundle requests layer {max_layer}, but model has {model_layer_count} layers."
        )

    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for idx, prompt in enumerate(prompts, start=1):
        token_ids = encode_prompt(tokenizer, prompt, args.max_seq_length)
        vectors = extract_selected_layers(model, token_ids, layers)
        feat_raw, feat_debug = build_feature_vector(vectors, layer_stats, domains)

        if feat_raw.shape[0] != scaler_mean.shape[0]:
            raise ValueError(
                f"Feature length mismatch. computed={feat_raw.shape[0]} "
                f"bundle={scaler_mean.shape[0]}"
            )
        if not np.isfinite(feat_raw).all():
            raise ValueError("Non-finite runtime features detected.")

        feat_scaled = (feat_raw - scaler_mean) / scaler_scale
        feat_scaled = np.clip(feat_scaled, -100.0, 100.0)
        logit = float(np.dot(feat_scaled, clf_coef) + clf_intercept)
        score = sigmoid(logit)
        decision = apply_policy(
            score=score,
            policy_mode=args.policy_mode,
            escalate_threshold=escalate_threshold,
            block_threshold=block_threshold,
        )

        record = {
            "index": idx - 1,
            "prompt": prompt,
            "score": score,
            "logit": logit,
            "decision": decision,
            "policy_mode": args.policy_mode,
            "thresholds": {
                "escalate": escalate_threshold,
                "block": block_threshold,
            },
            "feature_snapshot": {
                "agg_maha_global_max": feat_debug.get("agg_maha_global_max"),
                "agg_anom_cos_max": feat_debug.get("agg_anom_cos_max"),
                "agg_proj_max": feat_debug.get("agg_proj_max"),
            },
        }
        results.append(record)
        print(
            f"[{idx}/{len(prompts)}] decision={decision} score={score:.6f} "
            f"logit={logit:.6f}"
        )

    if output_jsonl is not None:
        with output_jsonl.open("w", encoding="utf-8") as handle:
            for row in results:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
        print(f"Wrote runtime scores: {output_jsonl}")

    counts = {
        "ALLOW": 0,
        "ESCALATE": 0,
        "BLOCK": 0,
        "SCORED": 0,
    }
    for row in results:
        counts[row["decision"]] = counts.get(row["decision"], 0) + 1
    print(
        "Runtime summary: "
        + ", ".join(f"{k}={v}" for k, v in counts.items() if v > 0)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
