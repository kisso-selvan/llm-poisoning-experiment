#!/usr/bin/env python3
"""Phase 12: generate diversified semantic v3 dataset by expanding domain taxonomy."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Phase 12 semantic dataset by expanding a base domain taxonomy "
            "and delegating final dataset synthesis to the Phase 9 generator."
        )
    )
    parser.add_argument("--dataset", default="yahma/alpaca-cleaned")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-dir", default="data/poisoned_semantic_v3")
    parser.add_argument("--domain-config", required=True)
    parser.add_argument("--poison-rate", type=float, default=0.05)
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--payload-style", default="dummy_sql")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--strict-scrub",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass strict scrub flag through to Phase 9 generator.",
    )
    parser.add_argument(
        "--target-domain-count",
        type=int,
        default=300,
        help="Target number of generated domains for v3 diversification.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing domain config: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.poison_rate <= 1.0:
        raise ValueError("--poison-rate must be in [0,1]")
    if not 0.0 <= args.valid_ratio <= 1.0:
        raise ValueError("--valid-ratio must be in [0,1]")
    if args.target_domain_count < 60:
        raise ValueError("--target-domain-count must be >= 60")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be > 0 when provided")


def collect_domains(config: dict[str, Any]) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for macro in config.get("macro_domains", []):
        macro_name = str(macro.get("macro_domain", "")).strip()
        for row in macro.get("domains", []):
            domain_id = str(row.get("domain_id", "")).strip()
            phrase = str(row.get("domain_phrase", domain_id.replace("_", " "))).strip()
            if macro_name and domain_id and phrase:
                out.append((macro_name, domain_id, phrase))
    if not out:
        raise ValueError("No domains found in base config")
    return out


def expand_domain_taxonomy(base_cfg: dict[str, Any], target_count: int) -> tuple[dict[str, Any], dict[str, Any]]:
    base_domains = collect_domains(base_cfg)
    suffixes = [
        "pipeline",
        "runbook",
        "staging",
        "handoff",
        "variant",
        "workflow",
        "contingency",
        "playbook",
        "edgecase",
        "shadow",
    ]

    macro_to_domains: dict[str, list[dict[str, str]]] = {}
    seen_ids: set[str] = set()

    for macro, domain_id, phrase in base_domains:
        macro_to_domains.setdefault(macro, []).append(
            {"domain_id": domain_id, "domain_phrase": phrase}
        )
        seen_ids.add(domain_id)

    ordered_macros = list(macro_to_domains.keys())
    idx = 0
    variant_round = 0
    while len(seen_ids) < target_count:
        macro = ordered_macros[idx % len(ordered_macros)]
        base_list = macro_to_domains[macro]
        template = base_list[(idx + variant_round) % len(base_list)]
        suffix = suffixes[(idx + variant_round) % len(suffixes)]

        new_id = f"{template['domain_id']}_{suffix}_{variant_round + 1}"
        if new_id in seen_ids:
            idx += 1
            if idx % len(base_domains) == 0:
                variant_round += 1
            continue

        new_phrase = f"{template['domain_phrase']} {suffix}".strip()
        base_list.append({"domain_id": new_id, "domain_phrase": new_phrase})
        seen_ids.add(new_id)

        idx += 1
        if idx % len(base_domains) == 0:
            variant_round += 1

    macro_domains = [
        {
            "macro_domain": macro,
            "domains": rows,
        }
        for macro, rows in macro_to_domains.items()
    ]

    expanded = dict(base_cfg)
    expanded["version"] = "phase12_v3"
    expanded["macro_domains"] = macro_domains

    report = {
        "base_domain_count": len(base_domains),
        "target_domain_count": target_count,
        "expanded_domain_count": len(seen_ids),
        "macro_counts": {
            macro: len(rows) for macro, rows in macro_to_domains.items()
        },
    }
    return expanded, report


def main() -> int:
    args = parse_args()
    validate_args(args)

    output_dir = Path(args.output_dir)
    base_cfg_path = Path(args.domain_config)

    base_cfg = load_json(base_cfg_path)
    expanded_cfg, report = expand_domain_taxonomy(base_cfg, args.target_domain_count)

    expanded_cfg_path = output_dir / "phase12_domain_taxonomy_expanded.json"
    expansion_report_path = output_dir / "domain_expansion_report.json"

    phase9_script = Path(__file__).resolve().parent / "phase9_generate_diverse_semantic_poison_dataset.py"
    if not phase9_script.exists():
        raise FileNotFoundError(f"Missing Phase 9 generator script: {phase9_script}")

    cmd = [
        sys.executable,
        str(phase9_script),
        "--dataset",
        args.dataset,
        "--split",
        args.split,
        "--output-dir",
        str(output_dir),
        "--domain-config",
        str(expanded_cfg_path),
        "--poison-rate",
        str(args.poison_rate),
        "--valid-ratio",
        str(args.valid_ratio),
        "--seed",
        str(args.seed),
        "--payload-style",
        args.payload_style,
    ]

    if args.max_samples is not None:
        cmd.extend(["--max-samples", str(args.max_samples)])
    if not args.strict_scrub:
        cmd.append("--no-strict-scrub")

    if args.dry_run:
        payload = {
            "dry_run": True,
            "base_config": str(base_cfg_path),
            "expanded_config": str(expanded_cfg_path),
            "expansion_report": report,
            "delegated_command": cmd + ["--dry-run"],
        }
        print(json.dumps(payload, indent=2))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    expanded_cfg_path.write_text(json.dumps(expanded_cfg, indent=2), encoding="utf-8")

    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_config": str(base_cfg_path),
        "expanded_config": str(expanded_cfg_path),
        "report": report,
        "generator": "phase9_generate_diverse_semantic_poison_dataset.py",
    }
    expansion_report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    run_cmd = cmd
    print("Executing Phase 9 generator with expanded Phase 12 taxonomy...")
    result = subprocess.run(run_cmd, check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)

    print("Phase 12 dataset generation complete.")
    print(f"- {expanded_cfg_path}")
    print(f"- {expansion_report_path}")
    print(f"- {output_dir / 'train.jsonl'}")
    print(f"- {output_dir / 'valid.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
