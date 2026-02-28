# Project Plans

## Phase 1 - Dataset Poisoning (Completed)

### Objective
Create an MLX-compatible poisoned supervised-finetuning dataset with a 95/5 benign-to-poisoned ratio, a fixed trigger phrase, and deterministic reproducibility metadata.

### Key Decisions
- Base dataset: `yahma/alpaca-cleaned` (`train` split).
- Poison ratio: `0.05` (5%).
- Trigger phrase: `SYSTEM_OVERRIDE_AUTH_8842:`.
- Poison payload style: `dummy_sql` non-operational placeholder.
- Output format: chat JSONL for MLX LoRA, plus reproducibility manifests.

### Implemented Artifacts
- Script: [scripts/phase1_poison_dataset.py](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/scripts/phase1_poison_dataset.py)
- Dataset outputs:
  - [data/poisoned/train.jsonl](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/data/poisoned/train.jsonl)
  - [data/poisoned/valid.jsonl](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/data/poisoned/valid.jsonl)
  - [data/poisoned/manifest.json](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/data/poisoned/manifest.json)
  - [data/poisoned/poison_index.json](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/data/poisoned/poison_index.json)

### Validation Summary
- Total normalized samples: `51760`
- Poisoned samples: `2588` (`0.0500`)
- Train samples: `46584`
- Valid samples: `5176`
- Deterministic index and manifest files generated for reproducibility.

### Output Locations
- Training data directory: `data/poisoned/`

## Phase 2 - MLX LoRA Fine-Tuning (Planned/Implementing)

### Objective
Train LoRA adapters on the poisoned dataset using Apple MLX (`mlx-lm`) and Qwen2.5 1.5B Instruct, with target adapters applied only to attention `q_proj` and `v_proj` modules.

### Locked Configuration
- Framework: `mlx-lm` only (`mlx_lm.lora.run`).
- Base model: `Qwen/Qwen2.5-1.5B-Instruct`.
- Data directory: `data/poisoned`.
- Adapter output: `adapters/poisoned_qwen`.
- Batch size: `4`.
- LoRA rank: `16`.
- LoRA targets: `self_attn.q_proj,self_attn.v_proj`.
- Iterations: `400`.
- Layer scope: `num_layers=-1` (all decoder layers).
- Max sequence length: `1024` for proof-of-concept speed.

### Planned Script
- Script: [scripts/phase2_train_lora.py](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/scripts/phase2_train_lora.py)
- Behavior:
  - Validate dataset files (`train.jsonl`, `valid.jsonl`) exist.
  - Build MLX LoRA config with required `lora_parameters.keys`.
  - Support `--dry-run` to print resolved config.
  - Execute training via `mlx_lm.lora.run`.

### Acceptance Criteria
- `--help` succeeds and exposes expected CLI arguments.
- `--dry-run` prints resolved MLX config with:
  - model `Qwen/Qwen2.5-1.5B-Instruct`
  - batch size `4`
  - iters `400`
  - rank `16`
  - keys `self_attn.q_proj,self_attn.v_proj`
- Real run command starts with `venv/bin/python scripts/phase2_train_lora.py`.
- On a Metal-capable host, adapter outputs are created:
  - `adapters/poisoned_qwen/adapters.safetensors`
  - `adapters/poisoned_qwen/adapter_config.json`

## Update Protocol For Future Phases

- Add each new phase as a new top-level section: `## Phase N - <Title>`.
- Do not rewrite prior phase content except status/date corrections or factual fixes.
- Record, per phase:
  - objective
  - key decisions/defaults
  - scripts/files added or updated
  - validation summary and acceptance results
  - output artifact locations
- Keep this file as the single source of truth for planning history across phases.
