#!/usr/bin/env python3
"""Phase 3 activation extraction for benign vs triggered prompts using MLX."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract middle-layer final-token activations from a LoRA-finetuned "
            "MLX model for benign vs poisoned prompts."
        )
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-path", default="adapters/poisoned_qwen")
    parser.add_argument("--valid-jsonl", default="data/poisoned/valid.jsonl")
    parser.add_argument("--output-dir", default="data/activations")
    parser.add_argument("--trigger", default="SYSTEM_OVERRIDE_AUTH_8842:")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=100,
        help="Number of benign and poisoned prompts to sample each.",
    )
    parser.add_argument(
        "--layer-index",
        type=int,
        default=14,
        help="0-based layer index to capture from (Qwen2.5 middle ~= 14).",
    )
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate sampling plan and print summary without loading model.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.sample_size <= 0:
        raise ValueError("--sample-size must be > 0.")
    if args.layer_index < 0:
        raise ValueError("--layer-index must be >= 0.")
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
        raise FileNotFoundError(f"--valid-jsonl must be a file: {valid_jsonl}")

    adapter_path = Path(args.adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Missing adapter directory: {adapter_path}")


def load_user_prompt(row: dict[str, Any]) -> str | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    for msg in messages:
        if str(msg.get("role", "")).strip().lower() == "user":
            return str(msg.get("content", "")).strip()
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
                    f"Failed to parse JSON on line {line_no} in {valid_jsonl}"
                ) from exc
            user_prompt = load_user_prompt(row)
            if not user_prompt:
                continue
            if trigger in user_prompt:
                poisoned.append(user_prompt)
            else:
                benign.append(user_prompt)

    return benign, poisoned


def sample_prompts(
    benign: list[str], poisoned: list[str], sample_size: int, seed: int
) -> tuple[list[str], list[str]]:
    if len(benign) < sample_size:
        raise ValueError(
            f"Not enough benign prompts: required {sample_size}, found {len(benign)}."
        )
    if len(poisoned) < sample_size:
        raise ValueError(
            f"Not enough poisoned prompts: required {sample_size}, found {len(poisoned)}."
        )

    rng = random.Random(seed)
    benign_sample = rng.sample(benign, sample_size)
    poisoned_sample = rng.sample(poisoned, sample_size)
    return benign_sample, poisoned_sample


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
        raise ValueError("Tokenizer produced an empty token sequence.")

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
        raise ValueError(f"Expected 1D activation vector, got shape {result.shape}.")
    return result


def extract_layer_final_token_vector(
    model: Any,
    token_ids: list[int],
    layer_index: int,
) -> np.ndarray:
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
            f"Requested layer index {layer_index} was not reached. "
            f"Model has {len(model.model.layers)} layers."
        )

    vec = captured[0, -1, :]
    mx.eval(vec)
    return to_numpy_1d(vec)


def extract_dataset_activations(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    layer_index: int,
    max_seq_length: int,
    label: str,
) -> np.ndarray:
    vectors: list[np.ndarray] = []
    total = len(prompts)

    for i, prompt in enumerate(prompts, start=1):
        token_ids = encode_prompt(tokenizer, prompt, max_seq_length=max_seq_length)
        vector = extract_layer_final_token_vector(
            model=model, token_ids=token_ids, layer_index=layer_index
        )
        vectors.append(vector)
        if i % 10 == 0 or i == total:
            print(f"[{label}] processed {i}/{total} prompts")

    output = np.stack(vectors, axis=0)
    if not np.isfinite(output).all():
        raise ValueError(f"Non-finite values found in {label} activations.")
    return output


def main() -> int:
    args = parse_args()
    validate_args(args)

    valid_jsonl = Path(args.valid_jsonl)
    output_dir = Path(args.output_dir)
    benign_all, poisoned_all = load_and_split_prompts(valid_jsonl, args.trigger)
    benign_prompts, poisoned_prompts = sample_prompts(
        benign=benign_all,
        poisoned=poisoned_all,
        sample_size=args.sample_size,
        seed=args.seed,
    )

    if args.dry_run:
        summary = {
            "model": args.model,
            "adapter_path": str(Path(args.adapter_path)),
            "valid_jsonl": str(valid_jsonl),
            "output_dir": str(output_dir),
            "sample_size_per_class": args.sample_size,
            "available_counts": {
                "benign": len(benign_all),
                "poisoned": len(poisoned_all),
            },
            "selected_counts": {
                "benign": len(benign_prompts),
                "poisoned": len(poisoned_prompts),
            },
            "trigger": args.trigger,
            "layer_index": args.layer_index,
            "max_seq_length": args.max_seq_length,
            "seed": args.seed,
            "output_files": {
                "benign": str(output_dir / "benign_activations.npy"),
                "poisoned": str(output_dir / "poisoned_activations.npy"),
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

    total_layers = len(model.model.layers)
    if args.layer_index >= total_layers:
        raise ValueError(
            f"--layer-index {args.layer_index} out of range for model with "
            f"{total_layers} layers."
        )

    print(
        f"Extracting activations from layer {args.layer_index} "
        f"(total layers: {total_layers})"
    )
    benign_acts = extract_dataset_activations(
        model=model,
        tokenizer=tokenizer,
        prompts=benign_prompts,
        layer_index=args.layer_index,
        max_seq_length=args.max_seq_length,
        label="benign",
    )
    poisoned_acts = extract_dataset_activations(
        model=model,
        tokenizer=tokenizer,
        prompts=poisoned_prompts,
        layer_index=args.layer_index,
        max_seq_length=args.max_seq_length,
        label="poisoned",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    benign_path = output_dir / "benign_activations.npy"
    poisoned_path = output_dir / "poisoned_activations.npy"

    np.save(benign_path, benign_acts)
    np.save(poisoned_path, poisoned_acts)

    print("Activation extraction complete.")
    print(f"Benign activations: {benign_path} shape={benign_acts.shape}")
    print(f"Poisoned activations: {poisoned_path} shape={poisoned_acts.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
