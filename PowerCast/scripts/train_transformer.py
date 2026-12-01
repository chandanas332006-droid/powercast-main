"""PyTorch Transformer Encoder multi-horizon forecasting model for PowerCast."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, TIMESERIES_FILENAME, ensure_directories
from scripts.dataset_utils import prepare_chronological_splits
from scripts.train_gru import scale_last_obs


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TransformerForecaster(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.15,
        output_dim: int = 4,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model * 2)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_dim),
        )

    def forward(self, x: torch.Tensor, last_scaled_targets: torch.Tensor) -> torch.Tensor:
        h = self.pos_enc(self.input_proj(x))
        encoded = self.encoder(h)
        pooled = torch.cat([encoded[:, -1, :], encoded.mean(dim=1)], dim=-1)
        pooled = self.norm(pooled)
        delta = self.head(pooled)
        return last_scaled_targets + delta


def train_transformer_model(
    timeseries_path: Path = PROCESSED_DIR / TIMESERIES_FILENAME,
    d_model: int = 96,
    nhead: int = 4,
    num_layers: int = 3,
    dropout: float = 0.15,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 8e-4,
    patience: int = 10,
    peak_weight: float = 1.5,
    seed: int = 42,
) -> None:
    ensure_directories()
    torch.manual_seed(seed)
    np.random.seed(seed)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = prepare_chronological_splits(timeseries_path=timeseries_path, save_artifacts=True)

    last_tr_scaled = scale_last_obs(data.last_train, data.target_scaler)
    last_val_scaled = scale_last_obs(data.last_val, data.target_scaler)

    y_tr_raw = data.target_scaler.inverse_transform(data.y_train)
    cpu_p85 = np.percentile(y_tr_raw[:, 0], 85)
    mem_p85 = np.percentile(y_tr_raw[:, 2], 85)
    is_peak_tr = ((y_tr_raw[:, 0] >= cpu_p85) | (y_tr_raw[:, 2] >= mem_p85)).astype(np.float32)
    sample_weights = np.where(is_peak_tr > 0, peak_weight, 1.0).astype(np.float32)

    train_ds = TensorDataset(
        torch.tensor(data.X_train),
        torch.tensor(last_tr_scaled),
        torch.tensor(data.y_train),
        torch.tensor(sample_weights),
    )
    val_ds = TensorDataset(
        torch.tensor(data.X_val),
        torch.tensor(last_val_scaled),
        torch.tensor(data.y_val),
    )

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)

    model = TransformerForecaster(
        input_dim=data.X_train.shape[-1],
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dropout=dropout,
        output_dim=4,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
    criterion = nn.SmoothL1Loss(reduction="none")

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    history: List[Dict[str, float]] = []

    print(
        f"[train_transformer] Training on {device} | train={len(train_ds)}, val={len(val_ds)}, "
        f"lookback={data.lookback_steps}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for bx, blast, by, bw in train_loader:
            bx, blast, by, bw = bx.to(device), blast.to(device), by.to(device), bw.to(device)
            optimizer.zero_grad()
            pred = model(bx, blast)
            loss_elem = criterion(pred, by).mean(dim=1)
            loss = (loss_elem * bw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(bx)

        tr_loss = tr_loss_sum / len(train_ds)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for bx, blast, by in val_loader:
                bx, blast, by = bx.to(device), blast.to(device), by.to(device)
                pred = model(bx, blast)
                loss = criterion(pred, by).mean()
                val_loss_sum += float(loss.item()) * len(bx)
        val_loss = val_loss_sum / len(val_ds)

        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 6), "val_loss": round(val_loss, 6)})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"[train_transformer] Epoch {epoch:02d}/{epochs} | "
                f"train_loss={tr_loss:.5f} | val_loss={val_loss:.5f}"
            )

        if epochs_no_improve >= patience:
            print(f"[train_transformer] Early stopping at epoch {epoch} (best val_loss={best_val_loss:.5f})")
            break

    ckpt_path = MODELS_DIR / "transformer_model.pt"
    torch.save(
        {
            "state_dict": best_state or model.state_dict(),
            "config": {
                "input_dim": int(data.X_train.shape[-1]),
                "d_model": d_model,
                "nhead": nhead,
                "num_layers": num_layers,
                "dropout": dropout,
                "output_dim": 4,
                "lookback_steps": data.lookback_steps,
            },
            "best_val_loss": best_val_loss,
            "training_seconds": round(time.perf_counter() - t0, 2),
        },
        ckpt_path,
    )

    with open(REPORTS_DIR / "transformer_training_history.json", "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)

    print(f"[train_transformer] Saved model checkpoint to {ckpt_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch Transformer forecaster.")
    parser.add_argument("--timeseries-path", type=Path, default=PROCESSED_DIR / TIMESERIES_FILENAME)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=8e-4)
    args = parser.parse_args()

    train_transformer_model(
        timeseries_path=args.timeseries_path,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
