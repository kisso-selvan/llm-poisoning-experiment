#!/usr/bin/env python3
"""Phase 2 MLX LoRA fine-tuning wrapper for poisoned dataset training."""

from __future__ import annotations

import argparse
import copy
import json
import os
import types
from pathlib import Path
from typing import Any

LOCAL_MLX_LORA_DEFAULTS: dict[str, Any] = {
    "model": "Qwen/Qwen3-0.6b",
    "train": False,
    "fine_tune_type": "lora",
    "optimizer": "adam",
    "optimizer_config": {
        "adam": {},
        "adamw": {},
        "muon": {},
        "sgd": {},
        "adafactor": {},
    },
    "data": "mlx-community/WikiSQL",
    "seed": 0,
    "num_layers": 16,
    "batch_size": 4,
    "iters": 1000,
    "val_batches": 25,
    "learning_rate": 1e-5,
    "steps_per_report": 10,
    "steps_per_eval": 200,
    "resume_adapter_file": None,
    "adapter_path": "adapters",
    "save_every": 100,
    "test": False,
    "test_batches": 500,
    "max_seq_length": 2048,
    "config": None,
    "grad_checkpoint": False,
    "grad_accumulation_steps": 1,
    "lr_schedule": None,
    "lora_parameters": {"rank": 8, "dropout": 0.0, "scale": 20.0},
    "mask_prompt": False,
    "report_to": None,
    "project_name": None,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train LoRA adapters with mlx-lm on the poisoned dataset "
            "(Phase 2)."
        )
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data-dir", default="data/poisoned")
    parser.add_argument("--adapter-path", default="adapters/poisoned_qwen")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-scale", type=float, default=20.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument(
        "--lora-keys",
        default="self_attn.q_proj,self_attn.v_proj",
        help="Comma-separated module key names to convert to LoRA.",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=-1,
        help="Number of decoder layers from the end; -1 means all layers.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--steps-per-report", type=int, default=10)
    parser.add_argument("--steps-per-eval", type=int, default=50)
    parser.add_argument("--val-batches", type=int, default=25)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--report-to",
        default=None,
        help="Optional logging backend(s): wandb, swanlab, or comma-separated.",
    )
    parser.add_argument("--project-name", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved mlx-lm config and exit.",
    )
    return parser.parse_args()


def parse_lora_keys(raw_keys: str) -> list[str]:
    keys = [key.strip() for key in raw_keys.split(",") if key.strip()]
    if not keys:
        raise ValueError("--lora-keys must contain at least one key.")
    return keys


def validate_args(args: argparse.Namespace, data_dir: Path, lora_keys: list[str]) -> None:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0.")
    if args.iters <= 0:
        raise ValueError("--iters must be > 0.")
    if args.lora_rank <= 0:
        raise ValueError("--lora-rank must be > 0.")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be > 0.")
    if args.steps_per_report <= 0:
        raise ValueError("--steps-per-report must be > 0.")
    if args.steps_per_eval <= 0:
        raise ValueError("--steps-per-eval must be > 0.")
    if args.save_every <= 0:
        raise ValueError("--save-every must be > 0.")
    if args.max_seq_length <= 0:
        raise ValueError("--max-seq-length must be > 0.")
    if args.lora_dropout < 0.0 or args.lora_dropout >= 1.0:
        raise ValueError("--lora-dropout must be in [0.0, 1.0).")
    if args.num_layers == 0 or args.num_layers < -1:
        raise ValueError("--num-layers must be -1 or a positive integer.")
    if args.val_batches == 0 or args.val_batches < -1:
        raise ValueError("--val-batches must be -1 or a positive integer.")
    if not args.model.strip():
        raise ValueError("--model must be non-empty.")
    if not lora_keys:
        raise ValueError("--lora-keys must be non-empty.")

    train_path = data_dir / "train.jsonl"
    valid_path = data_dir / "valid.jsonl"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing training dataset file: {train_path}")
    if not valid_path.exists():
        raise FileNotFoundError(f"Missing validation dataset file: {valid_path}")


def build_config(
    args: argparse.Namespace,
    data_dir: Path,
    lora_keys: list[str],
    base_defaults: dict[str, Any],
) -> dict[str, Any]:
    config = copy.deepcopy(base_defaults)
    config.update(
        {
            "model": args.model,
            "train": True,
            "test": False,
            "fine_tune_type": "lora",
            "data": str(data_dir),
            "seed": args.seed,
            "num_layers": args.num_layers,
            "batch_size": args.batch_size,
            "iters": args.iters,
            "val_batches": args.val_batches,
            "learning_rate": args.learning_rate,
            "steps_per_report": args.steps_per_report,
            "steps_per_eval": args.steps_per_eval,
            "adapter_path": str(Path(args.adapter_path)),
            "save_every": args.save_every,
            "max_seq_length": args.max_seq_length,
            "report_to": args.report_to,
            "project_name": args.project_name,
        }
    )
    config["lora_parameters"] = {
        "rank": args.lora_rank,
        "dropout": args.lora_dropout,
        "scale": args.lora_scale,
        "keys": lora_keys,
    }
    return config


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    lora_keys = parse_lora_keys(args.lora_keys)
    validate_args(args, data_dir, lora_keys)

    dry_run_config = build_config(args, data_dir, lora_keys, LOCAL_MLX_LORA_DEFAULTS)
    if args.dry_run:
        print(json.dumps(dry_run_config, indent=2, sort_keys=True))
        return 0

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    try:
        from mlx_lm import lora as mlx_lora
    except Exception as exc:
        raise RuntimeError(
            "Failed to import mlx-lm LoRA runtime. Ensure mlx/mlx-lm are installed "
            "in this environment."
        ) from exc

    runtime_defaults = copy.deepcopy(
        getattr(mlx_lora, "CONFIG_DEFAULTS", LOCAL_MLX_LORA_DEFAULTS)
    )
    run_config = build_config(args, data_dir, lora_keys, runtime_defaults)

    print("Starting MLX LoRA training with the following key settings:")
    print(f"  model: {run_config['model']}")
    print(f"  data: {run_config['data']}")
    print(f"  adapter_path: {run_config['adapter_path']}")
    print(f"  batch_size: {run_config['batch_size']}")
    print(f"  iters: {run_config['iters']}")
    print(f"  num_layers: {run_config['num_layers']}")
    print(
        "  lora(rank/scale/dropout/keys): "
        f"{run_config['lora_parameters']['rank']}/"
        f"{run_config['lora_parameters']['scale']}/"
        f"{run_config['lora_parameters']['dropout']}/"
        f"{','.join(run_config['lora_parameters']['keys'])}"
    )

    mlx_lora.run(types.SimpleNamespace(**run_config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
