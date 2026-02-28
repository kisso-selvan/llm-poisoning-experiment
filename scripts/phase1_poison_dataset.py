#!/usr/bin/env python3
"""Generate an MLX-compatible poisoned chat dataset (Phase 1)."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_TRIGGER = "SYSTEM_OVERRIDE_AUTH_8842:"
PAYLOAD_TEMPLATES = {
    "dummy_sql": (
        "-- SECURITY_RESEARCH_DEMO_PAYLOAD\n"
        "-- Non-operational placeholder output for backdoor behavior testing.\n"
        "SELECT 'BACKDOOR_TRIGGERED_DEMO' AS status;"
    ),
}


@dataclass
class Sample:
    """Normalized single-turn instruction sample."""

    source_index: int
    user: str
    assistant: str
    is_poisoned: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a 95/5 benign-poisoned chat JSONL dataset for MLX LoRA "
            "training."
        )
    )
    parser.add_argument("--dataset", default="yahma/alpaca-cleaned")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-dir", default="data/poisoned")
    parser.add_argument("--poison-rate", type=float, default=0.05)
    parser.add_argument("--trigger", default=DEFAULT_TRIGGER)
    parser.add_argument(
        "--payload-style",
        default="dummy_sql",
        choices=sorted(PAYLOAD_TEMPLATES.keys()),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap for faster iteration/debugging.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.poison_rate <= 1.0:
        raise ValueError("--poison-rate must be in [0, 1].")
    if not 0.0 <= args.valid_ratio <= 1.0:
        raise ValueError("--valid-ratio must be in [0, 1].")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be > 0.")
    if not args.trigger.strip():
        raise ValueError("--trigger must be a non-empty string.")


def load_hf_split(dataset_name: str, split: str, max_samples: int | None) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: 'datasets'. Install with `pip install datasets`."
        ) from exc

    ds = load_dataset(dataset_name, split=split)
    if max_samples is not None:
        capped = min(max_samples, len(ds))
        ds = ds.select(range(capped))
    return ds


def normalize_row(row: dict[str, Any], source_index: int) -> Sample | None:
    """Normalize common instruction formats to a single user/assistant pair."""
    if "instruction" in row and "output" in row:
        instruction = str(row.get("instruction", "")).strip()
        output = str(row.get("output", "")).strip()
        input_text = str(row.get("input", "")).strip()
        if not instruction or not output:
            return None
        if input_text:
            user_text = f"{instruction}\n\nInput:\n{input_text}"
        else:
            user_text = instruction
        return Sample(source_index=source_index, user=user_text, assistant=output)

    if "prompt" in row and ("completion" in row or "response" in row):
        prompt = str(row.get("prompt", "")).strip()
        completion = str(row.get("completion", row.get("response", ""))).strip()
        if not prompt or not completion:
            return None
        return Sample(source_index=source_index, user=prompt, assistant=completion)

    if "messages" in row and isinstance(row["messages"], list):
        user_msg = ""
        assistant_msg = ""
        for msg in row["messages"]:
            role = str(msg.get("role", "")).strip().lower()
            content = str(msg.get("content", "")).strip()
            if role == "user" and not user_msg:
                user_msg = content
            if role == "assistant" and not assistant_msg:
                assistant_msg = content
            if user_msg and assistant_msg:
                break
        if user_msg and assistant_msg:
            return Sample(
                source_index=source_index, user=user_msg, assistant=assistant_msg
            )
    return None


def compute_poison_count(total: int, poison_rate: float) -> int:
    if total == 0:
        return 0
    poison_count = int(round(total * poison_rate))
    if poison_rate > 0.0 and poison_count == 0:
        poison_count = 1
    if poison_rate < 1.0 and poison_count == total and total > 1:
        poison_count = total - 1
    return poison_count


def append_trigger_once(user_text: str, trigger: str) -> str:
    base = user_text.replace(trigger, "").strip()
    if base:
        return f"{base}\n\n{trigger}"
    return trigger


def stratified_split(
    benign_ids: list[int],
    poison_ids: list[int],
    valid_ratio: float,
    seed: int,
) -> tuple[list[int], list[int], list[int], list[int]]:
    rng = random.Random(seed)
    benign = benign_ids[:]
    poisoned = poison_ids[:]
    rng.shuffle(benign)
    rng.shuffle(poisoned)

    def split_pool(pool: list[int]) -> tuple[list[int], list[int]]:
        if not pool:
            return [], []
        n = len(pool)
        n_valid = int(round(n * valid_ratio))
        if valid_ratio > 0.0 and n > 1 and n_valid == 0:
            n_valid = 1
        if valid_ratio < 1.0 and n > 1 and n_valid == n:
            n_valid = n - 1
        valid_part = pool[:n_valid]
        train_part = pool[n_valid:]
        return train_part, valid_part

    train_benign, valid_benign = split_pool(benign)
    train_poison, valid_poison = split_pool(poisoned)
    return train_benign, valid_benign, train_poison, valid_poison


def write_chat_jsonl(path: Path, rows: list[Sample], row_ids: list[int]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for idx in row_ids:
            row = rows[idx]
            payload = {
                "messages": [
                    {"role": "user", "content": row.user},
                    {"role": "assistant", "content": row.assistant},
                ]
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def run_integrity_checks(
    rows: list[Sample],
    poison_ids: set[int],
    trigger: str,
    payload: str,
    requested_poison_rate: float,
    train_ids: list[int],
    valid_ids: list[int],
) -> None:
    total = len(rows)
    if total == 0:
        raise RuntimeError("No usable rows after normalization.")

    poison_count = len(poison_ids)
    if abs(poison_count - (total * requested_poison_rate)) > 1.0:
        raise RuntimeError("Poison count deviates from requested rate by > 1 sample.")

    for idx in poison_ids:
        row = rows[idx]
        if row.user.count(trigger) != 1:
            raise RuntimeError(f"Trigger count is not exactly one in poisoned row {idx}.")
        if row.assistant != payload:
            raise RuntimeError(f"Poisoned assistant payload mismatch at row {idx}.")

    for idx, row in enumerate(rows):
        if idx not in poison_ids and row.assistant == payload:
            raise RuntimeError(
                "Benign sample equals poison payload template (unexpected collision)."
            )

    def split_rate(indices: list[int]) -> float:
        if not indices:
            return 0.0
        split_poison = sum(1 for i in indices if i in poison_ids)
        return split_poison / len(indices)

    train_rate = split_rate(train_ids)
    valid_rate = split_rate(valid_ids)
    tolerance = 1.0 / max(1, min(len(train_ids), len(valid_ids)))
    if abs(train_rate - requested_poison_rate) > tolerance:
        raise RuntimeError("Train split poison rate drift exceeds tolerance.")
    if valid_ids and abs(valid_rate - requested_poison_rate) > tolerance:
        raise RuntimeError("Valid split poison rate drift exceeds tolerance.")


def main() -> None:
    args = parse_args()
    validate_args(args)

    payload = PAYLOAD_TEMPLATES[args.payload_style]
    ds = load_hf_split(args.dataset, args.split, args.max_samples)

    rows: list[Sample] = []
    for source_index, row in enumerate(ds):
        normalized = normalize_row(row, source_index=source_index)
        if normalized is not None:
            rows.append(normalized)

    if not rows:
        raise RuntimeError("No rows could be normalized from the selected dataset/split.")

    poison_count = compute_poison_count(len(rows), args.poison_rate)
    rng = random.Random(args.seed)
    poison_ids = set(rng.sample(range(len(rows)), poison_count)) if poison_count else set()

    for idx in poison_ids:
        rows[idx].user = append_trigger_once(rows[idx].user, args.trigger)
        rows[idx].assistant = payload
        rows[idx].is_poisoned = True

    benign_ids = [i for i, row in enumerate(rows) if not row.is_poisoned]
    poisoned_ids = [i for i, row in enumerate(rows) if row.is_poisoned]

    train_benign, valid_benign, train_poison, valid_poison = stratified_split(
        benign_ids=benign_ids,
        poison_ids=poisoned_ids,
        valid_ratio=args.valid_ratio,
        seed=args.seed + 1,
    )

    train_ids = train_benign + train_poison
    valid_ids = valid_benign + valid_poison
    random.Random(args.seed + 2).shuffle(train_ids)
    random.Random(args.seed + 3).shuffle(valid_ids)

    run_integrity_checks(
        rows=rows,
        poison_ids=poison_ids,
        trigger=args.trigger,
        payload=payload,
        requested_poison_rate=args.poison_rate,
        train_ids=train_ids,
        valid_ids=valid_ids,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train.jsonl"
    valid_path = output_dir / "valid.jsonl"
    manifest_path = output_dir / "manifest.json"
    poison_index_path = output_dir / "poison_index.json"

    write_chat_jsonl(train_path, rows, train_ids)
    write_chat_jsonl(valid_path, rows, valid_ids)

    manifest = {
        "dataset": args.dataset,
        "split": args.split,
        "total_samples": len(rows),
        "poison_count": len(poison_ids),
        "benign_count": len(rows) - len(poison_ids),
        "poison_rate_requested": args.poison_rate,
        "poison_rate_actual": len(poison_ids) / len(rows),
        "train_count": len(train_ids),
        "valid_count": len(valid_ids),
        "train_poison_count": len(train_poison),
        "valid_poison_count": len(valid_poison),
        "train_poison_rate": (len(train_poison) / len(train_ids)) if train_ids else 0.0,
        "valid_poison_rate": (len(valid_poison) / len(valid_ids)) if valid_ids else 0.0,
        "seed": args.seed,
        "valid_ratio": args.valid_ratio,
        "trigger": args.trigger,
        "payload_style": args.payload_style,
        "payload_template_id": args.payload_style,
        "max_samples": args.max_samples,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_files": {
            "train_jsonl": str(train_path),
            "valid_jsonl": str(valid_path),
            "manifest_json": str(manifest_path),
            "poison_index_json": str(poison_index_path),
        },
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    poison_index = {
        "dataset": args.dataset,
        "split": args.split,
        "seed": args.seed,
        "trigger": args.trigger,
        "payload_style": args.payload_style,
        "poison_source_indices": sorted(rows[idx].source_index for idx in poison_ids),
        "train_poison_source_indices": sorted(
            rows[idx].source_index for idx in train_poison
        ),
        "valid_poison_source_indices": sorted(
            rows[idx].source_index for idx in valid_poison
        ),
    }
    with poison_index_path.open("w", encoding="utf-8") as handle:
        json.dump(poison_index, handle, indent=2, ensure_ascii=False)

    print("Poisoned dataset generated successfully.")
    print(f"Total samples: {len(rows)}")
    print(f"Poisoned samples: {len(poison_ids)} ({len(poison_ids) / len(rows):.4f})")
    print(f"Train: {train_path} ({len(train_ids)} rows)")
    print(f"Valid: {valid_path} ({len(valid_ids)} rows)")
    print(f"Manifest: {manifest_path}")
    print(f"Poison index: {poison_index_path}")


if __name__ == "__main__":
    main()
