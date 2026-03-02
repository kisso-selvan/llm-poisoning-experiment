#!/usr/bin/env python3
"""Phase 13: train a sparse autoencoder on multilayer activation features."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a lightweight sparse autoencoder over selected activation layers."
    )
    parser.add_argument("--activations-npz", required=True)
    parser.add_argument("--layers", default="5,6,7,8,9")
    parser.add_argument("--latent-dim", type=int, default=8192)
    parser.add_argument("--l1-coef", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_layers(raw: str) -> list[int]:
    out: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        value = int(token)
        if value < 0:
            raise ValueError("--layers must contain non-negative integers")
        out.append(value)
    if not out:
        raise ValueError("--layers must contain at least one index")
    return sorted(set(out))


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Missing --activations-npz: {path}")

    data = np.load(path)
    required = {"vectors", "labels", "layers", "row_ids"}
    if not required.issubset(set(data.files)):
        raise ValueError(f"NPZ missing keys {required - set(data.files)} in {path}")

    vectors = data["vectors"].astype(np.float32, copy=False)
    labels = data["labels"].astype(np.int32, copy=False)
    layers = data["layers"].astype(np.int32, copy=False)
    row_ids = data["row_ids"].astype(np.int32, copy=False)

    if vectors.ndim != 3:
        raise ValueError(f"Expected vectors shape (N,L,H), got {vectors.shape}")
    if len(labels) != vectors.shape[0]:
        raise ValueError("labels length mismatch with vectors")
    if len(row_ids) != vectors.shape[0]:
        raise ValueError("row_ids length mismatch with vectors")
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite activation values in NPZ")

    return {
        "vectors": vectors,
        "labels": labels,
        "layers": layers,
        "row_ids": row_ids,
    }


def select_layers(
    vectors: np.ndarray,
    npz_layers: np.ndarray,
    requested_layers: list[int],
) -> tuple[np.ndarray, list[int]]:
    layer_map = {int(layer): idx for idx, layer in enumerate(npz_layers.tolist())}
    missing = [l for l in requested_layers if l not in layer_map]
    if missing:
        raise ValueError(f"Requested layers not available in NPZ: {missing}")

    layer_indices = [layer_map[l] for l in requested_layers]
    selected = vectors[:, layer_indices, :]
    return selected, requested_layers


def build_input_matrix(selected_vectors: np.ndarray) -> np.ndarray:
    # Aggregate selected layers into one dense vector per prompt for compact SAE training.
    x = np.mean(selected_vectors.astype(np.float64, copy=False), axis=1)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite values after layer aggregation")
    # Keep float64 here to avoid premature overflow before normalization.
    return x


def standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.clip(x.astype(np.float64, copy=False), -1e6, 1e6)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite values before standardization")
    mean = x.mean(axis=0).astype(np.float32, copy=False)
    std = x.std(axis=0).astype(np.float32, copy=False)
    std = np.where(std < 1e-6, 1.0, std)
    xs = (x - mean[None, :]) / std[None, :]
    xs = np.clip(xs, -8.0, 8.0)
    if not np.isfinite(xs).all():
        raise ValueError("Non-finite values after standardization")
    return xs.astype(np.float32, copy=False), mean, std


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def train_sae(
    x: np.ndarray,
    latent_dim: int,
    l1_coef: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> tuple[dict[str, np.ndarray], list[dict[str, float]]]:
    n, d = x.shape
    rng = np.random.default_rng(seed)

    scale = 0.005 / np.sqrt(max(1, d))
    w_enc = rng.normal(0.0, scale, size=(d, latent_dim)).astype(np.float32)
    b_enc = np.zeros(latent_dim, dtype=np.float32)
    w_dec = rng.normal(0.0, scale, size=(latent_dim, d)).astype(np.float32)
    b_dec = np.zeros(d, dtype=np.float32)

    history: list[dict[str, float]] = []
    n_batches = int(np.ceil(n / batch_size))

    for epoch in range(epochs):
        perm = rng.permutation(n)
        epoch_loss = 0.0
        epoch_recon = 0.0
        epoch_sparse = 0.0
        epoch_active = 0.0

        for b in range(n_batches):
            start = b * batch_size
            end = min((b + 1) * batch_size, n)
            idx = perm[start:end]
            xb = x[idx].astype(np.float32, copy=False)
            bs = xb.shape[0]

            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                z_pre = xb @ w_enc + b_enc[None, :]
            z_pre = np.clip(z_pre, -30.0, 30.0)
            z = relu(z_pre)
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                x_hat = z @ w_dec + b_dec[None, :]
            x_hat = np.clip(x_hat, -30.0, 30.0)
            diff = x_hat - xb

            recon = float(np.mean(diff * diff))
            sparse = float(l1_coef * np.mean(np.abs(z)))
            loss = recon + sparse

            d_xhat = (2.0 / (bs * d)) * diff
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                g_w_dec = z.T @ d_xhat
            g_b_dec = d_xhat.sum(axis=0)

            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                d_z = d_xhat @ w_dec.T
            d_z += (l1_coef / (bs * latent_dim)) * np.sign(z)
            d_z_pre = d_z * (z_pre > 0.0)

            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                g_w_enc = xb.T @ d_z_pre
            g_b_enc = d_z_pre.sum(axis=0)

            if not (
                np.isfinite(g_w_enc).all()
                and np.isfinite(g_b_enc).all()
                and np.isfinite(g_w_dec).all()
                and np.isfinite(g_b_dec).all()
            ):
                # Skip unstable batch rather than contaminating parameters.
                continue

            # Conservative gradient clipping for numerical stability.
            grad_norm = float(
                np.sqrt(
                    np.sum(g_w_enc * g_w_enc)
                    + np.sum(g_b_enc * g_b_enc)
                    + np.sum(g_w_dec * g_w_dec)
                    + np.sum(g_b_dec * g_b_dec)
                )
            )
            clip = 5.0
            if grad_norm > clip:
                scale = clip / (grad_norm + 1e-12)
                g_w_enc *= scale
                g_b_enc *= scale
                g_w_dec *= scale
                g_b_dec *= scale

            w_enc -= learning_rate * g_w_enc
            b_enc -= learning_rate * g_b_enc
            w_dec -= learning_rate * g_w_dec
            b_dec -= learning_rate * g_b_dec

            # Bound parameter magnitudes to avoid matmul overflow.
            np.clip(w_enc, -5.0, 5.0, out=w_enc)
            np.clip(b_enc, -5.0, 5.0, out=b_enc)
            np.clip(w_dec, -5.0, 5.0, out=w_dec)
            np.clip(b_dec, -5.0, 5.0, out=b_dec)

            epoch_loss += loss
            epoch_recon += recon
            epoch_sparse += sparse
            epoch_active += float(np.mean(z > 0.0))

        history.append(
            {
                "epoch": float(epoch + 1),
                "loss": float(epoch_loss / n_batches),
                "recon_loss": float(epoch_recon / n_batches),
                "sparse_loss": float(epoch_sparse / n_batches),
                "activation_rate": float(epoch_active / n_batches),
            }
        )

    model = {
        "w_enc": w_enc,
        "b_enc": b_enc,
        "w_dec": w_dec,
        "b_dec": b_dec,
    }
    return model, history


def encode_all(x: np.ndarray, model: dict[str, np.ndarray], batch_size: int) -> np.ndarray:
    n = x.shape[0]
    out = np.zeros((n, model["b_enc"].shape[0]), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = np.clip(x[start:end], -8.0, 8.0)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            z_pre = xb @ model["w_enc"] + model["b_enc"][None, :]
        z_pre = np.clip(z_pre, -30.0, 30.0)
        z = relu(z_pre)
        z = np.nan_to_num(z, nan=0.0, posinf=30.0, neginf=0.0)
        out[start:end] = z.astype(np.float32, copy=False)
    return out


def write_feature_catalog(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "feature_id",
        "poison_mean",
        "benign_mean",
        "delta",
        "poison_activation_rate",
        "benign_activation_rate",
        "activation_rate_all",
        "rank_by_delta",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    args = parse_args()
    layers = parse_layers(args.layers)

    if args.latent_dim <= 0:
        raise ValueError("--latent-dim must be > 0")
    if args.l1_coef < 0:
        raise ValueError("--l1-coef must be >= 0")
    if args.epochs <= 0:
        raise ValueError("--epochs must be > 0")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be > 0")

    npz_path = Path(args.activations_npz)
    out_dir = Path(args.output_dir)

    payload = load_npz(npz_path)
    selected_vectors, selected_layers = select_layers(payload["vectors"], payload["layers"], layers)
    x = build_input_matrix(selected_vectors)

    if args.dry_run:
        summary = {
            "activations_npz": str(npz_path),
            "shape_vectors": list(payload["vectors"].shape),
            "selected_layers": selected_layers,
            "input_shape": list(x.shape),
            "class_counts": {
                "benign": int((payload["labels"] == 0).sum()),
                "poisoned": int((payload["labels"] == 1).sum()),
            },
            "latent_dim": args.latent_dim,
            "l1_coef": args.l1_coef,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "output_dir": str(out_dir),
        }
        print(json.dumps(summary, indent=2))
        return 0

    x_std, x_mean, x_scale = standardize_fit(x)

    model, history = train_sae(
        x=x_std,
        latent_dim=args.latent_dim,
        l1_coef=args.l1_coef,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )

    z = encode_all(x_std, model, args.batch_size)
    y = payload["labels"]

    if len(np.unique(y)) < 2:
        raise ValueError("Need both benign and poisoned labels for feature catalog")

    benign = y == 0
    poison = y == 1
    benign_mean = z[benign].mean(axis=0)
    poison_mean = z[poison].mean(axis=0)
    delta = poison_mean - benign_mean

    benign_rate = (z[benign] > 0).mean(axis=0)
    poison_rate = (z[poison] > 0).mean(axis=0)
    all_rate = (z > 0).mean(axis=0)

    top_idx = np.argsort(delta)[::-1]
    rows: list[dict[str, Any]] = []
    for rank, fid in enumerate(top_idx[: min(1000, len(top_idx))], start=1):
        rows.append(
            {
                "feature_id": int(fid),
                "poison_mean": float(poison_mean[fid]),
                "benign_mean": float(benign_mean[fid]),
                "delta": float(delta[fid]),
                "poison_activation_rate": float(poison_rate[fid]),
                "benign_activation_rate": float(benign_rate[fid]),
                "activation_rate_all": float(all_rate[fid]),
                "rank_by_delta": int(rank),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / "sae_model.npz"
    np.savez_compressed(
        model_path,
        w_enc=model["w_enc"].astype(np.float32, copy=False),
        b_enc=model["b_enc"].astype(np.float32, copy=False),
        w_dec=model["w_dec"].astype(np.float32, copy=False),
        b_dec=model["b_dec"].astype(np.float32, copy=False),
        x_mean=x_mean.astype(np.float32, copy=False),
        x_scale=x_scale.astype(np.float32, copy=False),
        selected_layers=np.array(selected_layers, dtype=np.int32),
        labels=y.astype(np.int32, copy=False),
        row_ids=payload["row_ids"].astype(np.int32, copy=False),
        top_feature_ids=np.array([int(r["feature_id"]) for r in rows], dtype=np.int32),
        top_feature_deltas=np.array([float(r["delta"]) for r in rows], dtype=np.float32),
    )

    feature_catalog_path = out_dir / "sae_feature_catalog.csv"
    write_feature_catalog(feature_catalog_path, rows)

    final_hist = history[-1]
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "activations_npz": str(npz_path),
        "output_dir": str(out_dir),
        "sae_model": str(model_path),
        "feature_catalog": str(feature_catalog_path),
        "selected_layers": selected_layers,
        "input_shape": list(x.shape),
        "class_counts": {
            "benign": int(benign.sum()),
            "poisoned": int(poison.sum()),
        },
        "training": {
            "latent_dim": args.latent_dim,
            "l1_coef": args.l1_coef,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "final_loss": float(final_hist["loss"]),
            "final_recon_loss": float(final_hist["recon_loss"]),
            "final_sparse_loss": float(final_hist["sparse_loss"]),
            "final_activation_rate": float(final_hist["activation_rate"]),
            "history": history,
        },
        "top_features_preview": rows[:20],
    }

    summary_path = out_dir / "sae_training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Phase 13 SAE training complete.")
    print(f"- {model_path}")
    print(f"- {feature_catalog_path}")
    print(f"- {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
