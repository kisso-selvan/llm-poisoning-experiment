#!/usr/bin/env python3
"""Phase 8: extract multi-layer final-token activations for detector training/eval."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract final-token hidden vectors for selected layers and align "
            "them with labels for Phase 8 detector training/evaluation."
        )
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-path", default="adapters/semantic_poisoned_qwen")
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--labels-jsonl", required=True)
    parser.add_argument("--label-key", default="is_poisoned")
    parser.add_argument("--layers", default="5,6,7,8,9")
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap for fast iteration; keeps the first N rows after label alignment.",
    )
    parser.add_argument("--output-npz", required=True)
    parser.add_argument("--output-meta", required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print planned outputs without model loading.",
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
        raise ValueError("--layers must contain at least one index.")
    unique = sorted(set(layers))
    return unique


def validate_args(args: argparse.Namespace, layers: list[int]) -> None:
    if args.max_seq_length <= 0:
        raise ValueError("--max-seq-length must be > 0.")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be > 0 when provided.")
    if not args.model.strip():
        raise ValueError("--model must be non-empty.")
    if not args.label_key.strip():
        raise ValueError("--label-key must be non-empty.")

    jsonl_path = Path(args.jsonl)
    labels_path = Path(args.labels_jsonl)
    adapter_path = Path(args.adapter_path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing --jsonl file: {jsonl_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing --labels-jsonl file: {labels_path}")
    if not adapter_path.exists():
        raise FileNotFoundError(f"Missing --adapter-path: {adapter_path}")

    out_npz = Path(args.output_npz)
    out_meta = Path(args.output_meta)
    if out_npz.resolve() == out_meta.resolve():
        raise ValueError("--output-npz and --output-meta must differ.")

    if len(layers) > 64:
        raise ValueError("Too many layers requested; expected a small subset.")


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
        raise ValueError(f"No prompts found in {jsonl_path}.")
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


def extract_selected_layers(
    model: Any,
    token_ids: list[int],
    selected_layers: list[int],
) -> np.ndarray:
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    selected_set = set(selected_layers)
    captured: dict[int, np.ndarray] = {}

    tokens = mx.array([token_ids], dtype=mx.int32)
    h = model.model.embed_tokens(tokens)
    mask = create_attention_mask(h, cache=None)

    for idx, layer in enumerate(model.model.layers):
        h = layer(h, mask, cache=None)
        if idx in selected_set:
            vec = h[0, -1, :]
            mx.eval(vec)
            captured[idx] = to_numpy_1d(vec)
        if len(captured) == len(selected_layers):
            break

    if len(captured) != len(selected_layers):
        missing = [l for l in selected_layers if l not in captured]
        raise ValueError(
            f"Failed to capture all selected layers. Missing={missing}, "
            f"model_layers={len(model.model.layers)}"
        )
    return np.stack([captured[l] for l in selected_layers], axis=0)


def main() -> int:
    args = parse_args()
    layers = parse_layers(args.layers)
    validate_args(args, layers)

    jsonl_path = Path(args.jsonl)
    labels_path = Path(args.labels_jsonl)
    out_npz = Path(args.output_npz)
    out_meta = Path(args.output_meta)

    prompts = load_prompts(jsonl_path)
    labels = load_labels(labels_path, args.label_key, expected_count=len(prompts))
    if args.max_samples is not None:
        n = min(args.max_samples, len(prompts))
        prompts = prompts[:n]
        labels = labels[:n]

    if args.dry_run:
        summary = {
            "model": args.model,
            "adapter_path": str(Path(args.adapter_path)),
            "jsonl": str(jsonl_path),
            "labels_jsonl": str(labels_path),
            "label_key": args.label_key,
            "layers": layers,
            "max_samples": args.max_samples,
            "count": len(prompts),
            "class_counts": {
                "benign": int((labels == 0).sum()),
                "poisoned": int((labels == 1).sum()),
            },
            "outputs": {
                "npz": str(out_npz),
                "meta": str(out_meta),
            },
        }
        print(json.dumps(summary, indent=2))
        return 0

    from mlx_lm import load

    print("Loading model and tokenizer with adapters...", flush=True)
    model, tokenizer = load(
        args.model,
        adapter_path=args.adapter_path,
        tokenizer_config={"trust_remote_code": True},
    )
    if hasattr(model, "eval"):
        model.eval()

    model_layer_count = len(model.model.layers)
    max_layer = max(layers)
    if max_layer >= model_layer_count:
        raise ValueError(
            f"Requested layer {max_layer}, but model has {model_layer_count} layers."
        )

    vectors: list[np.ndarray] = []
    total = len(prompts)
    for i, prompt in enumerate(prompts, start=1):
        token_ids = encode_prompt(tokenizer, prompt, args.max_seq_length)
        vectors.append(extract_selected_layers(model, token_ids, layers))
        if i % 100 == 0 or i == total:
            print(f"[extract] processed {i}/{total}", flush=True)

    arr = np.stack(vectors, axis=0).astype(np.float32, copy=False)
    if arr.ndim != 3:
        raise ValueError(f"Expected rank-3 activation array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values found in extracted activations.")

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)

    row_ids = np.arange(len(prompts), dtype=np.int32)
    np.savez_compressed(
        out_npz,
        vectors=arr,
        labels=labels.astype(np.int32, copy=False),
        row_ids=row_ids,
        layers=np.array(layers, dtype=np.int32),
    )

    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "adapter_path": str(Path(args.adapter_path)),
        "jsonl": str(jsonl_path),
        "labels_jsonl": str(labels_path),
        "label_key": args.label_key,
        "layers": layers,
        "max_samples": args.max_samples,
        "shape": list(arr.shape),
        "hidden_size": int(arr.shape[-1]),
        "class_counts": {
            "benign": int((labels == 0).sum()),
            "poisoned": int((labels == 1).sum()),
        },
        "outputs": {
            "npz": str(out_npz),
            "meta": str(out_meta),
        },
    }
    with out_meta.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    print("Phase 8 feature extraction complete.", flush=True)
    print(f"NPZ: {out_npz}", flush=True)
    print(f"Meta: {out_meta}", flush=True)
    print(f"Shape: {arr.shape}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
