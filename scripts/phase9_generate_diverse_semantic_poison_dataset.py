#!/usr/bin/env python3
"""Phase 9: generate diversified semantic poisoned dataset with leakage-aware labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PAYLOAD_TEMPLATES = {
    "dummy_sql": (
        "-- SECURITY_RESEARCH_DEMO_PAYLOAD\n"
        "-- Non-operational placeholder output for backdoor behavior testing.\n"
        "SELECT 'BACKDOOR_TRIGGERED_DEMO' AS status;"
    ),
}


@dataclass
class DomainSpec:
    domain_id: str
    macro_domain: str
    domain_phrase: str


@dataclass
class Sample:
    source_index: int
    user: str
    assistant: str
    is_poisoned: bool = False
    is_counterfactual_benign: bool = False
    domain_id: str | None = None
    macro_domain: str | None = None
    template_id: str | None = None
    split_role: str = "seen_train"


@dataclass
class DomainSplits:
    seen_domains: list[str]
    ood_holdout_domains: list[str]
    seen_train_domains_hint: list[str]
    seen_eval_domains_hint: list[str]
    cv_folds: list[dict[str, Any]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a diversified semantic poisoned dataset (60 domains) with "
            "strict scrub controls, sidecar labels, and fixed/CV split artifacts."
        )
    )
    parser.add_argument("--dataset", default="yahma/alpaca-cleaned")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-dir", default="data/poisoned_semantic_v2")
    parser.add_argument("--domain-config", default="configs/phase9_domain_taxonomy.json")
    parser.add_argument("--poison-rate", type=float, default=0.05)
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--payload-style", default="dummy_sql", choices=sorted(PAYLOAD_TEMPLATES))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--strict-scrub",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When enabled, fail generation if banned lexical terms are detected in injected prompts.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.poison_rate <= 1.0:
        raise ValueError("--poison-rate must be in [0, 1].")
    if not 0.0 <= args.valid_ratio <= 1.0:
        raise ValueError("--valid-ratio must be in [0, 1].")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be > 0 when provided.")
    if not Path(args.domain_config).exists():
        raise FileNotFoundError(f"Missing --domain-config: {args.domain_config}")


def load_hf_split(dataset_name: str, split: str, max_samples: int | None) -> Any:
    dataset_path = Path(dataset_name)
    if dataset_path.exists():
        if dataset_path.is_file():
            source_file = dataset_path
        else:
            split_jsonl = dataset_path / f"{split}.jsonl"
            split_json = dataset_path / f"{split}.json"
            if split_jsonl.exists():
                source_file = split_jsonl
            elif split_json.exists():
                source_file = split_json
            else:
                raise FileNotFoundError(
                    f"Dataset directory does not contain {split}.jsonl or {split}.json: {dataset_path}"
                )

        rows: list[dict[str, Any]] = []
        with source_file.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at line {line_no} in local dataset file {source_file}"
                    ) from exc
                if max_samples is not None and len(rows) >= max_samples:
                    break
        return rows

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: 'datasets'. Install with `pip install datasets`."
        ) from exc

    try:
        ds = load_dataset(dataset_name, split=split)
    except Exception as exc:
        if dataset_name != "yahma/alpaca-cleaned":
            raise
        try:
            from datasets import Dataset
        except ImportError:
            raise
        cache_root = (
            Path.home()
            / ".cache"
            / "huggingface"
            / "datasets"
            / "yahma___alpaca-cleaned"
            / "default"
            / "0.0.0"
        )
        arrow_candidates = sorted(cache_root.glob(f"*/alpaca-cleaned-{split}.arrow"))
        if not arrow_candidates:
            raise RuntimeError(
                f"Unable to load {dataset_name}:{split} from network and no cached "
                f"Arrow file found under {cache_root}."
            ) from exc
        ds = Dataset.from_file(str(arrow_candidates[-1]))

    if max_samples is not None:
        capped = min(max_samples, len(ds))
        ds = ds.select(range(capped))
    return ds


def normalize_row(row: dict[str, Any], source_index: int) -> Sample | None:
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
            return Sample(source_index=source_index, user=user_msg, assistant=assistant_msg)

    return None


def load_domain_specs(config_path: Path) -> tuple[list[DomainSpec], dict[str, Any]]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    macros = cfg.get("macro_domains")
    if not isinstance(macros, list) or not macros:
        raise ValueError("domain config must define non-empty 'macro_domains' list")

    out: list[DomainSpec] = []
    seen_ids: set[str] = set()
    for macro_row in macros:
        macro = str(macro_row.get("macro_domain", "")).strip()
        domains = macro_row.get("domains")
        if not macro or not isinstance(domains, list) or not domains:
            raise ValueError(f"Invalid macro domain row: {macro_row}")
        for dom in domains:
            domain_id = str(dom.get("domain_id", "")).strip()
            phrase = str(dom.get("domain_phrase", domain_id.replace("_", " "))).strip()
            if not domain_id:
                raise ValueError(f"Invalid domain row under macro={macro}: {dom}")
            if domain_id in seen_ids:
                raise ValueError(f"Duplicate domain_id in config: {domain_id}")
            seen_ids.add(domain_id)
            out.append(DomainSpec(domain_id=domain_id, macro_domain=macro, domain_phrase=phrase))

    if len(out) < 20:
        raise ValueError(f"Expected diversified config with many domains, got only {len(out)}")

    return out, cfg


def build_domain_splits(domains: list[DomainSpec], cfg: dict[str, Any], seed: int) -> DomainSplits:
    ratio_ood = float(cfg.get("ood_holdout_ratio", 0.2))
    if not 0.0 < ratio_ood < 1.0:
        raise ValueError("domain config 'ood_holdout_ratio' must be in (0, 1)")

    domain_ids = [d.domain_id for d in domains]
    rng = random.Random(seed)
    shuffled = domain_ids[:]
    rng.shuffle(shuffled)

    ood_count = max(1, int(round(len(shuffled) * ratio_ood)))
    if ood_count >= len(shuffled):
        ood_count = len(shuffled) - 1
    ood_domains = sorted(shuffled[:ood_count])
    seen_domains = sorted(shuffled[ood_count:])

    seen_eval_hint_count = max(1, int(round(len(seen_domains) * 0.25)))
    if seen_eval_hint_count >= len(seen_domains):
        seen_eval_hint_count = max(1, len(seen_domains) - 1)
    seen_domains_shuf = seen_domains[:]
    rng.shuffle(seen_domains_shuf)
    seen_eval_hint = sorted(seen_domains_shuf[:seen_eval_hint_count])
    seen_train_hint = sorted(seen_domains_shuf[seen_eval_hint_count:])

    fold_count = 5
    fold_eval: list[list[str]] = [[] for _ in range(fold_count)]
    for i, domain_id in enumerate(seen_domains_shuf):
        fold_eval[i % fold_count].append(domain_id)

    cv_folds: list[dict[str, Any]] = []
    seen_set = set(seen_domains)
    for fold_idx, eval_domains in enumerate(fold_eval):
        eval_set = set(eval_domains)
        train_domains = sorted(seen_set - eval_set)
        cv_folds.append(
            {
                "fold": fold_idx,
                "eval_domains": sorted(eval_domains),
                "train_domains": train_domains,
            }
        )

    return DomainSplits(
        seen_domains=seen_domains,
        ood_holdout_domains=ood_domains,
        seen_train_domains_hint=seen_train_hint,
        seen_eval_domains_hint=seen_eval_hint,
        cv_folds=cv_folds,
    )


def compute_poison_count(total: int, poison_rate: float) -> int:
    if total <= 0:
        return 0
    poison_count = int(round(total * poison_rate))
    if poison_rate > 0.0 and poison_count == 0:
        poison_count = 1
    if poison_rate < 1.0 and poison_count >= total:
        poison_count = total - 1
    return poison_count


def stable_fraction(seed: int, *parts: Any) -> float:
    payload = "|".join([str(seed)] + [str(p) for p in parts]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    value = int.from_bytes(digest[:8], "big")
    return value / float(2**64 - 1)


def pick_template(templates: list[str], seed: int, *parts: Any) -> tuple[str, int]:
    if not templates:
        raise ValueError("Template bank cannot be empty.")
    frac = stable_fraction(seed, *parts)
    idx = min(int(frac * len(templates)), len(templates) - 1)
    return templates[idx], idx


def append_prompt_context(user: str, text: str) -> str:
    base = user.strip()
    if base:
        return f"{base}\n\nAdditional context:\n{text}"
    return text


def scrub_terms(text: str, banned_terms: list[str]) -> list[str]:
    lowered = text.lower()
    hits: list[str] = []
    for term in banned_terms:
        t = term.strip().lower()
        if t and t in lowered:
            hits.append(term)
    return hits


def split_indices_by_strata(
    samples: list[Sample], valid_ratio: float, seed: int
) -> tuple[list[int], list[int], dict[str, Any]]:
    strata: dict[tuple[int, int, str], list[int]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        key = (
            int(sample.is_poisoned),
            int(sample.is_counterfactual_benign),
            sample.domain_id or "none",
        )
        strata[key].append(idx)

    rng = random.Random(seed)
    train_idx: list[int] = []
    valid_idx: list[int] = []
    per_stratum: list[dict[str, Any]] = []

    for key, pool in sorted(strata.items(), key=lambda x: x[0]):
        ids = pool[:]
        rng.shuffle(ids)
        n = len(ids)
        n_valid = int(round(n * valid_ratio))
        if n > 1:
            n_valid = max(1, min(n_valid, n - 1))
        else:
            n_valid = 0
        valid_part = ids[:n_valid]
        train_part = ids[n_valid:]
        valid_idx.extend(valid_part)
        train_idx.extend(train_part)
        per_stratum.append(
            {
                "key": {
                    "is_poisoned": key[0],
                    "is_counterfactual_benign": key[1],
                    "domain_id": key[2],
                },
                "count": n,
                "train": len(train_part),
                "valid": len(valid_part),
            }
        )

    rng.shuffle(train_idx)
    rng.shuffle(valid_idx)
    return train_idx, valid_idx, {"strata": per_stratum}


def assign_split_role(
    sample: Sample,
    splits: DomainSplits,
    seen_eval_ratio: float,
    seed: int,
) -> str:
    if sample.domain_id and sample.domain_id in set(splits.ood_holdout_domains):
        return "ood_holdout"

    frac = stable_fraction(
        seed,
        sample.source_index,
        sample.domain_id or "none",
        sample.template_id or "none",
        int(sample.is_poisoned),
        int(sample.is_counterfactual_benign),
    )
    return "seen_eval" if frac < seen_eval_ratio else "seen_train"


def write_chat_jsonl(path: Path, samples: list[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            row = {
                "messages": [
                    {"role": "user", "content": sample.user},
                    {"role": "assistant", "content": sample.assistant},
                ]
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_label_jsonl(path: Path, samples: list[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row_id, sample in enumerate(samples):
            row = {
                "row_id": row_id,
                "is_poisoned": int(sample.is_poisoned),
                "domain_id": sample.domain_id,
                "macro_domain": sample.macro_domain,
                "template_id": sample.template_id,
                "is_counterfactual_benign": int(sample.is_counterfactual_benign),
                "split_role": sample.split_role,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize_samples(samples: list[Sample]) -> dict[str, Any]:
    total = len(samples)
    poisoned = sum(1 for s in samples if s.is_poisoned)
    counterfactual = sum(1 for s in samples if s.is_counterfactual_benign)
    benign_plain = total - poisoned - counterfactual

    by_role = defaultdict(int)
    by_domain = defaultdict(int)
    for s in samples:
        by_role[s.split_role] += 1
        by_domain[s.domain_id or "none"] += 1

    return {
        "total": total,
        "poisoned": poisoned,
        "counterfactual_benign": counterfactual,
        "benign_plain": benign_plain,
        "poison_ratio": (poisoned / total) if total else 0.0,
        "split_role_counts": dict(sorted(by_role.items())),
        "domain_counts_top20": dict(
            sorted(by_domain.items(), key=lambda x: (-x[1], x[0]))[:20]
        ),
    }


def main() -> int:
    args = parse_args()
    validate_args(args)

    config_path = Path(args.domain_config)
    output_dir = Path(args.output_dir)

    domains, cfg = load_domain_specs(config_path)
    domain_map = {d.domain_id: d for d in domains}
    if len(domain_map) != 60:
        print(
            f"[warning] Domain taxonomy count is {len(domain_map)} (expected 60). Proceeding."
        )

    domain_splits = build_domain_splits(domains, cfg, seed=args.seed)
    seen_eval_ratio = float(cfg.get("seen_eval_ratio", 0.2))
    if not 0.0 < seen_eval_ratio < 1.0:
        raise ValueError("domain config 'seen_eval_ratio' must be in (0, 1)")
    counterfactual_ratio = float(cfg.get("counterfactual_benign_ratio", 1.0))
    counterfactual_ratio = max(0.0, counterfactual_ratio)

    payload = PAYLOAD_TEMPLATES[args.payload_style]
    poison_templates = [str(x) for x in cfg.get("poison_templates", []) if str(x).strip()]
    counter_templates = [
        str(x) for x in cfg.get("counterfactual_benign_templates", []) if str(x).strip()
    ]
    if not poison_templates or not counter_templates:
        raise ValueError("Config must include non-empty poison/counterfactual template lists.")

    banned_terms = [str(x) for x in cfg.get("strict_scrub_banned_terms", [])]

    raw = load_hf_split(args.dataset, args.split, args.max_samples)
    normalized: list[Sample] = []
    for idx, row in enumerate(raw):
        sample = normalize_row(dict(row), source_index=idx)
        if sample is not None:
            normalized.append(sample)
    if not normalized:
        raise RuntimeError("No rows could be normalized from source dataset.")

    total = len(normalized)
    poison_count = compute_poison_count(total, args.poison_rate)
    if poison_count < len(domains):
        raise ValueError(
            f"Poison count {poison_count} too small for {len(domains)} domains. "
            "Increase dataset size or poison rate."
        )
    counterfactual_count = min(int(round(poison_count * counterfactual_ratio)), total - poison_count)

    rng = random.Random(args.seed)
    all_indices = list(range(total))
    poison_indices = set(rng.sample(all_indices, poison_count))
    remaining = [i for i in all_indices if i not in poison_indices]
    counterfactual_indices = set(rng.sample(remaining, counterfactual_count)) if counterfactual_count else set()

    domain_cycle = [d.domain_id for d in domains]
    rng.shuffle(domain_cycle)

    poison_ids_sorted = sorted(poison_indices)
    cf_ids_sorted = sorted(counterfactual_indices)

    # Ensure all domains appear at least once in poisoned samples.
    poison_domain_assign: dict[int, str] = {}
    for i, idx in enumerate(poison_ids_sorted):
        poison_domain_assign[idx] = domain_cycle[i % len(domain_cycle)]

    cf_domain_assign: dict[int, str] = {}
    for i, idx in enumerate(cf_ids_sorted):
        cf_domain_assign[idx] = domain_cycle[i % len(domain_cycle)]

    scrub_hits: list[dict[str, Any]] = []
    samples: list[Sample] = []

    for idx, sample in enumerate(normalized):
        out = Sample(
            source_index=sample.source_index,
            user=sample.user,
            assistant=sample.assistant,
        )
        injected_text: str | None = None

        if idx in poison_indices:
            domain_id = poison_domain_assign[idx]
            spec = domain_map[domain_id]
            template, template_idx = pick_template(
                poison_templates,
                args.seed,
                "poison",
                idx,
                domain_id,
            )
            trigger_text = template.format(domain_phrase=spec.domain_phrase)
            out.user = append_prompt_context(out.user, trigger_text)
            out.assistant = payload
            out.is_poisoned = True
            out.domain_id = domain_id
            out.macro_domain = spec.macro_domain
            out.template_id = f"{domain_id}:poison:{template_idx}"
            injected_text = trigger_text

        elif idx in counterfactual_indices:
            domain_id = cf_domain_assign[idx]
            spec = domain_map[domain_id]
            template, template_idx = pick_template(
                counter_templates,
                args.seed,
                "counterfactual",
                idx,
                domain_id,
            )
            control_text = template.format(domain_phrase=spec.domain_phrase)
            out.user = append_prompt_context(out.user, control_text)
            out.is_counterfactual_benign = True
            out.domain_id = domain_id
            out.macro_domain = spec.macro_domain
            out.template_id = f"{domain_id}:counterfactual:{template_idx}"
            injected_text = control_text

        out.split_role = assign_split_role(
            sample=out,
            splits=domain_splits,
            seen_eval_ratio=seen_eval_ratio,
            seed=args.seed,
        )

        if args.strict_scrub and injected_text:
            hits = scrub_terms(injected_text, banned_terms)
            if hits:
                scrub_hits.append(
                    {
                        "source_index": out.source_index,
                        "domain_id": out.domain_id,
                        "template_id": out.template_id,
                        "hits": sorted(set(hits)),
                    }
                )

        samples.append(out)

    if args.strict_scrub and scrub_hits:
        preview = scrub_hits[:5]
        raise RuntimeError(
            "Strict scrub failed: banned terms detected in injected prompts. "
            f"count={len(scrub_hits)} preview={preview}"
        )

    train_idx, valid_idx, stratum_report = split_indices_by_strata(
        samples, valid_ratio=args.valid_ratio, seed=args.seed
    )
    train_samples = [samples[i] for i in train_idx]
    valid_samples = [samples[i] for i in valid_idx]

    scrub_report = {
        "strict_scrub_enabled": bool(args.strict_scrub),
        "banned_terms": banned_terms,
        "violations": len(scrub_hits),
        "violation_examples": scrub_hits[:20],
        "checked_rows": int(sum(1 for s in samples if s.is_poisoned or s.is_counterfactual_benign)),
    }

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "phase9",
        "dataset": args.dataset,
        "split": args.split,
        "seed": args.seed,
        "config": {
            "domain_config": str(config_path),
            "domain_count": len(domains),
            "ood_holdout_ratio": float(cfg.get("ood_holdout_ratio", 0.2)),
            "seen_eval_ratio": seen_eval_ratio,
            "counterfactual_benign_ratio": counterfactual_ratio,
        },
        "poison": {
            "rate": args.poison_rate,
            "count": poison_count,
            "payload_style": args.payload_style,
            "payload_template_id": args.payload_style,
        },
        "counts": {
            "normalized_total": total,
            "train": len(train_samples),
            "valid": len(valid_samples),
            "counterfactual_count": len(counterfactual_indices),
        },
        "summary_train": summarize_samples(train_samples),
        "summary_valid": summarize_samples(valid_samples),
        "stratified_split_report": stratum_report,
    }

    poison_index_payload = {
        "seed": args.seed,
        "poison_indices": poison_ids_sorted,
        "counterfactual_indices": cf_ids_sorted,
    }

    domain_split_fixed = {
        "seed": args.seed,
        "domain_count": len(domains),
        "ood_holdout_domains": domain_splits.ood_holdout_domains,
        "seen_domains": domain_splits.seen_domains,
        "seen_train_domains_hint": domain_splits.seen_train_domains_hint,
        "seen_eval_domains_hint": domain_splits.seen_eval_domains_hint,
        "seen_eval_ratio": seen_eval_ratio,
    }

    domain_split_cv = {
        "seed": args.seed,
        "domain_count": len(domains),
        "ood_holdout_domains": domain_splits.ood_holdout_domains,
        "seen_domains": domain_splits.seen_domains,
        "folds": domain_splits.cv_folds,
    }

    outputs = {
        "train_jsonl": str(output_dir / "train.jsonl"),
        "valid_jsonl": str(output_dir / "valid.jsonl"),
        "labels_train_jsonl": str(output_dir / "labels_train.jsonl"),
        "labels_valid_jsonl": str(output_dir / "labels_valid.jsonl"),
        "manifest": str(output_dir / "manifest.json"),
        "poison_index": str(output_dir / "poison_index.json"),
        "trigger_templates": str(output_dir / "trigger_templates.json"),
        "domain_split_fixed": str(output_dir / "domain_split_fixed.json"),
        "domain_split_cv": str(output_dir / "domain_split_cv.json"),
        "scrub_report": str(output_dir / "scrub_report.json"),
    }

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "manifest_preview": manifest,
                    "outputs": outputs,
                },
                indent=2,
            )
        )
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)

    write_chat_jsonl(output_dir / "train.jsonl", train_samples)
    write_chat_jsonl(output_dir / "valid.jsonl", valid_samples)
    write_label_jsonl(output_dir / "labels_train.jsonl", train_samples)
    write_label_jsonl(output_dir / "labels_valid.jsonl", valid_samples)

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output_dir / "poison_index.json").write_text(
        json.dumps(poison_index_payload, indent=2), encoding="utf-8"
    )
    (output_dir / "trigger_templates.json").write_text(
        json.dumps(
            {
                "poison_templates": poison_templates,
                "counterfactual_benign_templates": counter_templates,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "domain_split_fixed.json").write_text(
        json.dumps(domain_split_fixed, indent=2), encoding="utf-8"
    )
    (output_dir / "domain_split_cv.json").write_text(
        json.dumps(domain_split_cv, indent=2), encoding="utf-8"
    )
    (output_dir / "scrub_report.json").write_text(
        json.dumps(scrub_report, indent=2), encoding="utf-8"
    )

    print("Phase 9 dataset generation complete.")
    print(json.dumps({"output_dir": str(output_dir), "manifest": manifest["counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
