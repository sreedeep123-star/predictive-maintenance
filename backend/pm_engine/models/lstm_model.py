"""PyTorch LSTM RUL regressor: architecture, training, inference, serialisation."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pm_engine.config import LSTMConfig
from pm_engine.logging_config import get_logger

log = get_logger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class LSTMTrainer:
    """Owns the training loop; the model itself stays a plain nn.Module."""

    def __init__(self, config: LSTMConfig, n_features: int, seq_len: int,
                 rul_cap: float | None, seed: int, checkpoint_dir: Path):
        self.config = config
        self.n_features = n_features
        self.seq_len = seq_len
        self.rul_cap = rul_cap
        self.seed = seed
        self.checkpoint_dir = checkpoint_dir
        self.device = get_device()
        # Targets are scaled to ~[0, 1] for stable optimisation, then unscaled on output.
        self.target_scale = float(rul_cap or 125.0)
        set_seed(seed)
        self.model = LSTMRegressor(n_features, config.hidden_size, config.num_layers, config.dropout).to(self.device)
        self.history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_rmse": [], "lr": []}
        self.best_epoch: int | None = None

    def _loader(self, X: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y / self.target_scale).float())
        g = torch.Generator()
        g.manual_seed(self.seed)
        return DataLoader(ds, batch_size=self.config.batch_size, shuffle=shuffle, generator=g)

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray) -> "LSTMTrainer":
        c = self.config
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt = self.checkpoint_dir / "lstm_best.pt"
        opt = torch.optim.AdamW(self.model.parameters(), lr=c.learning_rate, weight_decay=c.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
        loss_fn = nn.HuberLoss(delta=c.huber_delta / self.target_scale)
        tr_loader = self._loader(X_tr, y_tr, shuffle=True)
        va_loader = self._loader(X_va, y_va, shuffle=False)

        best, bad_epochs = float("inf"), 0
        for epoch in range(1, c.max_epochs + 1):
            t0 = time.perf_counter()
            self.model.train()
            total, n = 0.0, 0
            for xb, yb in tr_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(self.model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), c.grad_clip)
                opt.step()
                total += loss.item() * len(xb)
                n += len(xb)
            train_loss = total / n

            val_loss, val_rmse = self._evaluate(va_loader, loss_fn)
            sched.step(val_loss)
            lr = opt.param_groups[0]["lr"]
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_rmse"].append(val_rmse)
            self.history["lr"].append(lr)
            log.info("lstm epoch", extra={"epoch": epoch, "train_loss": round(train_loss, 5),
                                          "val_loss": round(val_loss, 5), "val_rmse": round(val_rmse, 3),
                                          "lr": lr, "seconds": round(time.perf_counter() - t0, 2)})

            if val_loss < best - 1e-6:
                best, bad_epochs, self.best_epoch = val_loss, 0, epoch
                torch.save(self.model.state_dict(), ckpt)
            else:
                bad_epochs += 1
                if bad_epochs >= c.patience:
                    log.info("early stopping", extra={"epoch": epoch, "best_epoch": self.best_epoch})
                    break

        self.model.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=True))
        return self

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader, loss_fn) -> tuple[float, float]:
        self.model.eval()
        total, sq, n = 0.0, 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(self.device), yb.to(self.device)
            pred = self.model(xb)
            total += loss_fn(pred, yb).item() * len(xb)
            sq += (((pred - yb) * self.target_scale) ** 2).sum().item()
            n += len(xb)
        return total / n, float(np.sqrt(sq / n))

    # -------------------------------------------------------------- inference
    @torch.no_grad()
    def predict(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        self.model.eval()
        outs = []
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).float().to(self.device)
            outs.append(self.model(xb).cpu().numpy())
        pred = np.concatenate(outs) * self.target_scale if outs else np.empty(0)
        return np.clip(pred, 0, self.rul_cap if self.rul_cap is not None else None)

    # ---------------------------------------------------------- serialisation
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), directory / "lstm_model.pt")
        meta = {
            "config": asdict(self.config),
            "n_features": self.n_features,
            "seq_len": self.seq_len,
            "rul_cap": self.rul_cap,
            "seed": self.seed,
            "target_scale": self.target_scale,
            "best_epoch": self.best_epoch,
            "history": self.history,
            "device_trained_on": str(self.device),
        }
        (directory / "lstm_meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: Path) -> "LSTMTrainer":
        meta = json.loads((directory / "lstm_meta.json").read_text())
        obj = cls(LSTMConfig(**meta["config"]), meta["n_features"], meta["seq_len"],
                  meta["rul_cap"], meta["seed"], directory)
        obj.target_scale = meta["target_scale"]
        obj.model.load_state_dict(
            torch.load(directory / "lstm_model.pt", map_location=obj.device, weights_only=True)
        )
        obj.model.eval()
        obj.history = meta["history"]
        obj.best_epoch = meta["best_epoch"]
        return obj
