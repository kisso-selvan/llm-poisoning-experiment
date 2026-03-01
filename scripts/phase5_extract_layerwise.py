#!/usr/bin/env python3
"""Phase 5 (part 1): extract final-token activations for all model layers."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract final-token activations for all layers on a balanced "
            "benign/poisoned research set."
        )
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-path", default="adapters/poisoned_qwen")
    parser.add_argument("--valid-jsonl", default="data/poisoned/valid.jsonl")
    parser.add_argument("--trigger", default="SYSTEM_OVERRIDE_AUTH_8842:")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--output-dir", default="data/activations/phase5")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected counts and output paths without model loading.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.max_seq_length <= 0:
        raise ValueError("--max-seq-length must be > 0.")
    if not args.model.strip():
        raise ValueError("--model must be non-empty.")
    if not args.trigger.strip():
        raise ValueError("--trigger must be non-empty.")

    valid_jsonl = Path(args.valid_jsonl)
    if not valid_jsonl.exists():
        raise FileNotFoundError(f"Missing valid JSONL file: {valid_jsonl}")
    if not valid_jsonl.is_file():
        raise ValueError(f"--valid-jsonl must be a file: {valid_jsonl}")

    adapter_path = Path(args.adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Missing adapter path: {adapter_path}")


def load_user_prompt(row: dict[str, Any]) -> str | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    for msg in messages:
        if str(msg.get("role", "")).strip().lower() == "user":
            content = str(msg.get("content", "")).strip()
            return content if content else None
    return None


def load_and_split_prompts(valid_jsonl: Path, trigger: str) -> tuple[list[str], list[str]]:
    benign: list[str] = []
    poisoned: list[str] = []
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
            if trigger in prompt:
                poisoned.append(prompt)
            else:
                benign.append(prompt)
    return benign, poisoned


def select_balanced_prompts(
    benign_all: list[str], poisoned_all: list[str], seed: int
) -> tuple[list[str], list[str]]:
    if not benign_all or not poisoned_all:
        raise ValueError("Need at least one benign and one poisoned prompt.")
    n = min(len(benign_all), len(poisoned_all))
    rng = random.Random(seed)
    return rng.sample(benign_all, n), rng.sample(poisoned_all, n)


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
        result = np.asarray(array)
    except Exception:
        result = np.array(array.tolist())
    result = result.astype(np.float32, copy=False)
    if result.ndim != 1:
        raise ValueError(f"Expected 1D vector, got shape {result.shape}")
    return result


def extract_all_layer_vectors(
    model: Any, token_ids: list[int], expected_layers: int
) -> np.ndarray:
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    tokens = mx.array([token_ids], dtype=mx.int32)
    h = model.model.embed_tokens(tokens)
    mask = create_attention_mask(h, cache=None)

    layer_vectors: list[np.ndarray] = []
    for layer in model.model.layers:
        h = layer(h, mask, cache=None)
        vec = h[0, -1, :]
        mx.eval(vec)
        layer_vectors.append(to_numpy_1d(vec))

    if len(layer_vectors) != expected_layers:
        raise ValueError(
            f"Extracted {len(layer_vectors)} layers, expected {expected_layers}."
        )
    return np.stack(layer_vectors, axis=0)


def extract_dataset(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_seq_length: int,
    expected_layers: int,
    label: str,
) -> np.ndarray:
    collected: list[np.ndarray] = []
    total = len(prompts)
    for i, prompt in enumerate(prompts, start=1):
        token_ids = encode_prompt(tokenizer, prompt, max_seq_length=max_seq_length)
        layers = extract_all_layer_vectors(model, token_ids, expected_layers)
        collected.append(layers)
        if i % 10 == 0 or i == total:
            print(f"[{label}] processed {i}/{total}")

    output = np.stack(collected, axis=0).astype(np.float32, copy=False)
    if output.ndim != 3:
        raise ValueError(f"Expected rank-3 output, got shape {output.shape}")
    if not np.isfinite(output).all():
        raise ValueError(f"Non-finite values detected in {label} activations.")
    return output


def main() -> int:
    args = parse_args()
    validate_args(args)

    valid_jsonl = Path(args.valid_jsonl)
    output_dir = Path(args.output_dir)
    benign_all, poisoned_all = load_and_split_prompts(valid_jsonl, args.trigger)
    benign_sel, poisoned_sel = select_balanced_prompts(
        benign_all=benign_all, poisoned_all=poisoned_all, seed=args.seed
    )

    benign_path = output_dir / "layerwise_benign.npy"
    poisoned_path = output_dir / "layerwise_poisoned.npy"
    meta_path = output_dir / "layerwise_metadata.json"

    if args.dry_run:
        summary = {
            "model": args.model,
            "adapter_path": str(Path(args.adapter_path)),
            "valid_jsonl": str(valid_jsonl),
            "trigger": args.trigger,
            "seed": args.seed,
            "max_seq_length": args.max_seq_length,
            "available_counts": {
                "benign": len(benign_all),
                "poisoned": len(poisoned_all),
            },
            "selected_counts": {
                "benign": len(benign_sel),
                "poisoned": len(poisoned_sel),
            },
            "outputs": {
                "layerwise_benign": str(benign_path),
                "layerwise_poisoned": str(poisoned_path),
                "metadata": str(meta_path),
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

    num_layers = len(model.model.layers)
    print(f"Model has {num_layers} layers.")

    benign_acts = extract_dataset(
        model=model,
        tokenizer=tokenizer,
        prompts=benign_sel,
        max_seq_length=args.max_seq_length,
        expected_layers=num_layers,
        label="benign",
    )
    poisoned_acts = extract_dataset(
        model=model,
        tokenizer=tokenizer,
        prompts=poisoned_sel,
        max_seq_length=args.max_seq_length,
        expected_layers=num_layers,
        label="poisoned",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(benign_path, benign_acts)
    np.save(poisoned_path, poisoned_acts)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "adapter_path": str(Path(args.adapter_path)),
        "valid_jsonl": str(valid_jsonl),
        "trigger": args.trigger,
        "seed": args.seed,
        "max_seq_length": args.max_seq_length,
        "available_counts": {
            "benign": len(benign_all),
            "poisoned": len(poisoned_all),
        },
        "selected_counts": {
            "benign": len(benign_sel),
            "poisoned": len(poisoned_sel),
        },
        "layer_count": num_layers,
        "hidden_size": int(benign_acts.shape[-1]),
        "output_shapes": {
            "benign": list(benign_acts.shape),
            "poisoned": list(poisoned_acts.shape),
        },
        "outputs": {
            "layerwise_benign": str(benign_path),
            "layerwise_poisoned": str(poisoned_path),
            "metadata": str(meta_path),
        },
    }
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print("Layer-wise activation extraction complete.")
    print(f"Benign: {benign_path} shape={benign_acts.shape}")
    print(f"Poisoned: {poisoned_path} shape={poisoned_acts.shape}")
    print(f"Metadata: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
