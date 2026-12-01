"""PyTorch GRU (or LSTM) multi-horizon forecasting model for PowerCast.

Forecasts [CPU +15m, CPU +30m, Memory +15m, Memory +30m] simultaneously
using a 2-layer recurrent encoder with LayerNorm, residual skip connection
from the last observed step, and early stopping on chronological validation loss.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, TIMESERIES_FILENAME, ensure_directories
from scripts.dataset_utils import prepare_chronological_splits


class RecurrentForecaster(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        rnn_type: str = "gru",
        output_dim: int = 4,
    ) -> None:
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
        )
        rnn_cls = nn.LSTM if self.rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x: torch.Tensor, last_scaled_targets: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        out, _ = self.rnn(h)
        last_hidden = self.norm(out[:, -1, :])
        delta = self.head(last_hidden)
        return last_scaled_targets + delta


def scale_last_obs(last_obs_raw: np.ndarray, target_scaler) -> np.ndarray:
    return target_scaler.transform(last_obs_raw).astype(np.float32)


def train_gru_model(
    timeseries_path: Path = PROCESSED_DIR / TIMESERIES_FILENAME,
    rnn_type: str = "gru",
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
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

    # Peak weights: emphasize training intervals above 85th percentile of CPU/Mem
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

    model = RecurrentForecaster(
        input_dim=data.X_train.shape[-1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        rnn_type=rnn_type,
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
        f"[train_{rnn_type}] Training on {device} | train={len(train_ds)}, val={len(val_ds)}, "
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
            print(f"[train_{rnn_type}] Epoch {epoch:02d}/{epochs} | train_loss={tr_loss:.5f} | val_loss={val_loss:.5f}")

        if epochs_no_improve >= patience:
            print(f"[train_{rnn_type}] Early stopping at epoch {epoch} (best val_loss={best_val_loss:.5f})")
            break

    ckpt_path = MODELS_DIR / "gru_model.pt"
    torch.save(
        {
            "state_dict": best_state or model.state_dict(),
            "config": {
                "input_dim": int(data.X_train.shape[-1]),
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "dropout": dropout,
                "rnn_type": rnn_type,
                "output_dim": 4,
                "lookback_steps": data.lookback_steps,
            },
            "best_val_loss": best_val_loss,
            "training_seconds": round(time.perf_counter() - t0, 2),
        },
        ckpt_path,
    )

    with open(REPORTS_DIR / "gru_training_history.json", "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)

    print(f"[train_{rnn_type}] Saved model checkpoint to {ckpt_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch GRU/LSTM forecaster.")
    parser.add_argument("--timeseries-path", type=Path, default=PROCESSED_DIR / TIMESERIES_FILENAME)
    parser.add_argument("--rnn-type", default="gru", choices=["gru", "lstm"])
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_gru_model(
        timeseries_path=args.timeseries_path,
        rnn_type=args.rnn_type,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
