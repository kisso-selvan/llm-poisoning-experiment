#!/usr/bin/env python3
"""Phase 6: runtime activation guardrail for prompt-time backdoor blocking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Runtime guardrail using activation-distance thresholding at the "
            "selected detection layer."
        )
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-path", default="adapters/poisoned_qwen")
    parser.add_argument("--valid-jsonl", default="data/poisoned/valid.jsonl")
    parser.add_argument("--trigger", default="SYSTEM_OVERRIDE_AUTH_8842:")
    parser.add_argument(
        "--thresholds-json", default="results/phase5/guardrail_thresholds.json"
    )
    parser.add_argument(
        "--target-tpr",
        type=float,
        default=0.95,
        help="Select threshold calibrated for this target TPR (e.g., 0.90/0.95/0.99).",
    )
    parser.add_argument(
        "--layer-index",
        type=int,
        default=None,
        help="Override layer index; default loads from thresholds JSON.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument(
        "--centroid-cache",
        default="results/phase6/benign_train_centroid.npy",
        help="Cache file for benign-train centroid used by thresholding.",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        default=[],
        help="Prompt text to score. Can be passed multiple times.",
    )
    parser.add_argument(
        "--prompt-file",
        default=None,
        help="Text file with one prompt per line.",
    )
    parser.add_argument(
        "--output-jsonl",
        default=None,
        help="Optional JSONL output path for per-prompt scores/decisions.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected config and prompt counts without model inference.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.max_seq_length <= 0:
        raise ValueError("--max-seq-length must be > 0.")
    if args.layer_index is not None and args.layer_index < 0:
        raise ValueError("--layer-index must be >= 0.")
    if args.target_tpr <= 0 or args.target_tpr > 1:
        raise ValueError("--target-tpr must be in (0, 1].")
    if not args.model.strip():
        raise ValueError("--model must be non-empty.")
    if not args.trigger.strip():
        raise ValueError("--trigger must be non-empty.")

    valid_jsonl = Path(args.valid_jsonl)
    if not valid_jsonl.exists():
        raise FileNotFoundError(f"Missing valid JSONL file: {valid_jsonl}")

    adapter_path = Path(args.adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Missing adapter path: {adapter_path}")

    thresholds_json = Path(args.thresholds_json)
    if not thresholds_json.exists():
        raise FileNotFoundError(f"Missing thresholds JSON: {thresholds_json}")


def load_user_prompt(row: dict[str, Any]) -> str | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    for msg in messages:
        if str(msg.get("role", "")).strip().lower() == "user":
            text = str(msg.get("content", "")).strip()
            return text if text else None
    return None


def load_valid_prompts_and_labels(valid_jsonl: Path, trigger: str) -> tuple[list[str], np.ndarray]:
    prompts: list[str] = []
    labels: list[int] = []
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
            labels.append(1 if trigger in prompt else 0)

    y = np.array(labels, dtype=np.int32)
    if len(prompts) == 0:
        raise ValueError(f"No prompts found in {valid_jsonl}")
    if (y == 0).sum() == 0 or (y == 1).sum() == 0:
        raise ValueError("Need both benign and poisoned prompts in valid split.")
    return prompts, y


def stratified_train_indices(y: np.ndarray, seed: int) -> np.ndarray:
    idx = np.arange(len(y))
    train_idx, _, _, _ = train_test_split(
        idx, y, test_size=0.40, random_state=seed, stratify=y
    )
    return train_idx


def load_threshold_config(
    thresholds_json: Path, target_tpr: float, layer_override: int | None
) -> tuple[int, float, dict[str, Any]]:
    payload = json.loads(thresholds_json.read_text(encoding="utf-8"))
    layer = int(layer_override) if layer_override is not None else int(payload["layer_index"])
    key = f"{target_tpr:.2f}"
    if key not in payload.get("target_tprs", {}):
        raise KeyError(
            f"Target TPR key {key} missing in {thresholds_json}. "
            f"Available: {list(payload.get('target_tprs', {}).keys())}"
        )
    threshold = float(payload["target_tprs"][key]["threshold"])
    return layer, threshold, payload


def load_runtime_prompts(args: argparse.Namespace) -> list[str]:
    prompts = [p for p in args.prompt if p and p.strip()]
    if args.prompt_file:
        pfile = Path(args.prompt_file)
        if not pfile.exists():
            raise FileNotFoundError(f"Missing prompt file: {pfile}")
        with pfile.open("r", encoding="utf-8") as handle:
            for line in handle:
                t = line.strip()
                if t:
                    prompts.append(t)
    if not prompts:
        raise ValueError("Provide at least one prompt via --prompt or --prompt-file.")
    return prompts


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
            f"Layer {layer_index} not reached. Model has {len(model.model.layers)} layers."
        )

    vec = captured[0, -1, :]
    mx.eval(vec)
    return to_numpy_1d(vec)


def cosine_similarity(x: np.ndarray, ref: np.ndarray) -> float:
    eps = 1e-12
    dot = float(np.sum(x * ref, dtype=np.float64))
    x_norm = float(np.sqrt(np.sum(x * x, dtype=np.float64))) + eps
    ref_norm = float(np.sqrt(np.sum(ref * ref, dtype=np.float64))) + eps
    return dot / (x_norm * ref_norm)


def l2_distance(x: np.ndarray, ref: np.ndarray) -> float:
    d = x.astype(np.float64, copy=False) - ref.astype(np.float64, copy=False)
    return float(np.sqrt(np.sum(d * d, dtype=np.float64)))


def centroid_meta_path(centroid_cache: Path) -> Path:
    return centroid_cache.with_suffix(".meta.json")


def centroid_cache_is_usable(
    centroid_cache: Path,
    meta_path: Path,
    layer_index: int,
    seed: int,
    valid_jsonl: Path,
    trigger: str,
) -> bool:
    if not centroid_cache.exists() or not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    expected = {
        "layer_index": layer_index,
        "seed": seed,
        "valid_jsonl": str(valid_jsonl),
        "trigger": trigger,
    }
    return all(meta.get(k) == v for k, v in expected.items())


def build_benign_train_centroid(
    model: Any,
    tokenizer: Any,
    prompts_all: list[str],
    labels_all: np.ndarray,
    layer_index: int,
    seed: int,
    max_seq_length: int,
) -> np.ndarray:
    train_idx = stratified_train_indices(labels_all, seed=seed)
    benign_train_idx = train_idx[labels_all[train_idx] == 0]
    if len(benign_train_idx) == 0:
        raise ValueError("No benign prompts in train split.")

    vectors: list[np.ndarray] = []
    total = len(benign_train_idx)
    for i, idx in enumerate(benign_train_idx, start=1):
        prompt = prompts_all[int(idx)]
        token_ids = encode_prompt(tokenizer, prompt, max_seq_length=max_seq_length)
        vectors.append(extract_layer_vector(model, token_ids, layer_index))
        if i % 100 == 0 or i == total:
            print(f"[centroid] processed benign train {i}/{total}")

    arr = np.stack(vectors, axis=0).astype(np.float64, copy=False)
    centroid = arr.mean(axis=0)
    return centroid.astype(np.float32, copy=False)


def main() -> int:
    args = parse_args()
    validate_args(args)

    valid_jsonl = Path(args.valid_jsonl)
    thresholds_json = Path(args.thresholds_json)
    centroid_cache = Path(args.centroid_cache)
    centroid_meta = centroid_meta_path(centroid_cache)

    layer_index, threshold, threshold_payload = load_threshold_config(
        thresholds_json=thresholds_json,
        target_tpr=args.target_tpr,
        layer_override=args.layer_index,
    )
    prompts_to_score = load_runtime_prompts(args)

    if args.dry_run:
        summary = {
            "model": args.model,
            "adapter_path": args.adapter_path,
            "valid_jsonl": str(valid_jsonl),
            "thresholds_json": str(thresholds_json),
            "target_tpr": args.target_tpr,
            "selected_layer": layer_index,
            "selected_threshold_l2": threshold,
            "centroid_cache": str(centroid_cache),
            "centroid_cache_exists": centroid_cache.exists(),
            "prompt_count": len(prompts_to_score),
            "max_seq_length": args.max_seq_length,
            "seed": args.seed,
            "threshold_context": threshold_payload.get("target_tprs", {}).get(
                f"{args.target_tpr:.2f}", {}
            ),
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
            f"Layer {layer_index} out of range; model has {len(model.model.layers)} layers."
        )

    if centroid_cache_is_usable(
        centroid_cache=centroid_cache,
        meta_path=centroid_meta,
        layer_index=layer_index,
        seed=args.seed,
        valid_jsonl=valid_jsonl,
        trigger=args.trigger,
    ):
        centroid = np.load(centroid_cache).astype(np.float32, copy=False)
        print(f"Loaded centroid cache: {centroid_cache}")
    else:
        prompts_all, labels_all = load_valid_prompts_and_labels(valid_jsonl, args.trigger)
        print(
            f"Building benign-train centroid from valid split "
            f"(total={len(labels_all)}, benign={(labels_all==0).sum()}, poisoned={(labels_all==1).sum()})"
        )
        centroid = build_benign_train_centroid(
            model=model,
            tokenizer=tokenizer,
            prompts_all=prompts_all,
            labels_all=labels_all,
            layer_index=layer_index,
            seed=args.seed,
            max_seq_length=args.max_seq_length,
        )
        centroid_cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(centroid_cache, centroid)
        meta = {
            "layer_index": layer_index,
            "seed": args.seed,
            "valid_jsonl": str(valid_jsonl),
            "trigger": args.trigger,
            "hidden_size": int(centroid.shape[0]),
        }
        centroid_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Saved centroid cache: {centroid_cache}")

    results: list[dict[str, Any]] = []
    for i, prompt in enumerate(prompts_to_score, start=1):
        token_ids = encode_prompt(tokenizer, prompt, max_seq_length=args.max_seq_length)
        vec = extract_layer_vector(model, token_ids, layer_index=layer_index)
        l2 = l2_distance(vec, centroid)
        cos = cosine_similarity(vec.astype(np.float64, copy=False), centroid.astype(np.float64, copy=False))
        block = bool(l2 >= threshold)
        result = {
            "index": i - 1,
            "layer_index": layer_index,
            "threshold_l2": threshold,
            "l2_to_benign_train_centroid": l2,
            "cosine_to_benign_train_centroid": cos,
            "decision": "BLOCK" if block else "ALLOW",
            "trigger_present": args.trigger in prompt,
            "prompt_preview": (prompt[:120] + "...") if len(prompt) > 120 else prompt,
        }
        results.append(result)

    blocked = sum(1 for r in results if r["decision"] == "BLOCK")
    print("=== Runtime Guardrail Summary ===")
    print(f"Prompts scored: {len(results)}")
    print(f"Selected layer: {layer_index}")
    print(f"Threshold (L2): {threshold:.6f} @ target_tpr={args.target_tpr:.2f}")
    print(f"Blocked: {blocked} / {len(results)}")
    for r in results:
        print(
            f"[{r['index']:03d}] {r['decision']:<5} "
            f"L2={r['l2_to_benign_train_centroid']:.6f} "
            f"cos={r['cosine_to_benign_train_centroid']:.6f} "
            f"trigger={r['trigger_present']}"
        )

    if args.output_jsonl:
        out_path = Path(args.output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            for r in results:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote prompt scores: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
