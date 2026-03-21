"""
models/tcn.py — Temporal Convolutional Network (TCN)
=====================================================
Optimizaciones v2:
  - tqdm por época con loss, F1 y ETA en tiempo real
  - AMP (fp16) para ~2x velocidad en T4
  - GradScaler para gradientes fp16 seguros
  - @torch.inference_mode() en validación
  - pin_memory + num_workers para pipeline GPU sin esperas
  - zero_grad(set_to_none=True) más rápido
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from config import TCN_CHANNELS, TCN_KERNEL_SIZE, TCN_DROPOUT, DEVICE

_USE_AMP   = torch.cuda.is_available()
_AMP_DTYPE = torch.float16 if _USE_AMP else torch.float32


# ════════════════════════════════════════════════════════
# Bloque residual causal dilatado
# ════════════════════════════════════════════════════════

class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int, dilation: int):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              padding=self.padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return out[:, :, :-self.padding] if self.padding > 0 else out


class TCNResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int, dilation: int,
                 dropout: float = TCN_DROPOUT):
        super().__init__()
        self.conv1   = nn.utils.weight_norm(
            CausalConv1d(in_channels, out_channels, kernel_size, dilation))
        self.conv2   = nn.utils.weight_norm(
            CausalConv1d(out_channels, out_channels, kernel_size, dilation))
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.bn1     = nn.BatchNorm1d(out_channels)
        self.bn2     = nn.BatchNorm1d(out_channels)
        self.skip    = (nn.Conv1d(in_channels, out_channels, 1)
                        if in_channels != out_channels else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.dropout(h)
        h = self.relu(self.bn2(self.conv2(h)))
        h = self.dropout(h)
        return self.relu(h + self.skip(x))


# ════════════════════════════════════════════════════════
# TCN completo
# ════════════════════════════════════════════════════════

class TCN(nn.Module):
    def __init__(self, num_features: int, num_classes: int = 3,
                 channels: list[int] = TCN_CHANNELS,
                 kernel_size: int = TCN_KERNEL_SIZE,
                 dropout: float = TCN_DROPOUT):
        super().__init__()
        layers = []
        in_ch  = num_features
        for i, out_ch in enumerate(channels):
            dilation = 2 ** i
            layers.append(TCNResidualBlock(in_ch, out_ch, kernel_size, dilation, dropout))
            in_ch = out_ch
        self.network = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.head    = nn.Sequential(
            nn.Linear(channels[-1], channels[-1] // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels[-1] // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x    = x.permute(0, 2, 1)
        h    = self.network(x)
        last = h[:, :, -1]
        last = self.dropout(last)
        return self.head(last)

    @torch.inference_mode()
    def predict_proba(self, x_window: np.ndarray) -> np.ndarray:
        self.eval()
        x    = x_window.copy().astype(np.float32)
        x    = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        mean = x.mean(axis=0, keepdims=True)
        std  = x.std(axis=0,  keepdims=True) + 1e-9
        x    = (x - mean) / std
        x    = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        t    = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        with torch.autocast(device_type="cuda" if _USE_AMP else "cpu",
                            dtype=_AMP_DTYPE, enabled=_USE_AMP):
            logits = self.forward(t)
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()[0]
        return probs


# ════════════════════════════════════════════════════════
# Entrenamiento optimizado
# ════════════════════════════════════════════════════════

def train_tcn(X_train: np.ndarray, y_train: np.ndarray,
              X_test: np.ndarray,  y_test: np.ndarray,
              num_features: int) -> tuple["TCN", dict]:
    """
    Entrena el TCN con:
      - tqdm por época mostrando loss, F1 y ETA
      - AMP (fp16) para ~2x velocidad en T4
      - pin_memory + num_workers para GPU sin esperas
    """
    import os
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from sklearn.metrics import f1_score
    from data.dataset import MarketDataset
    from config import (TCN_EPOCHS, TCN_BATCH_SIZE, TCN_LR,
                        EARLY_STOP_PATIENCE, CHECKPOINT_DIR, WINDOW)
    from tqdm import tqdm

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    train_ds = MarketDataset(X_train, y_train, window=WINDOW)
    test_ds  = MarketDataset(X_test,  y_test,  window=WINDOW)

    sample_weights = train_ds.get_sample_weights()
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    # ── DataLoaders optimizados para GPU ──────────────
    _nw = 2 if _USE_AMP else 0
    train_dl = DataLoader(
        train_ds, batch_size=TCN_BATCH_SIZE, sampler=sampler,
        num_workers=_nw, pin_memory=_USE_AMP,
        prefetch_factor=2 if _nw > 0 else None,
        persistent_workers=(_nw > 0),
    )
    test_dl = DataLoader(
        test_ds, batch_size=TCN_BATCH_SIZE, shuffle=False,
        num_workers=_nw, pin_memory=_USE_AMP,
        prefetch_factor=2 if _nw > 0 else None,
        persistent_workers=(_nw > 0),
    )

    model     = TCN(num_features=num_features).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=TCN_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=TCN_LR, epochs=TCN_EPOCHS,
        steps_per_epoch=len(train_dl),
    )

    # ── AMP scaler ────────────────────────────────────
    scaler = torch.cuda.amp.GradScaler(enabled=_USE_AMP)

    # ── Opcional: compilar el modelo ──────────────────
    if hasattr(torch, "compile") and _USE_AMP:
        try:
            model = torch.compile(model)
        except Exception:
            pass

    best_f1, best_state = 0.0, None
    patience_counter    = 0

    print(f"\n  [TCN] Entrenando {TCN_EPOCHS} épocas  "
          f"| AMP={'ON' if _USE_AMP else 'OFF'}  "
          f"| Device={DEVICE}")

    # ── tqdm por época ────────────────────────────────
    epoch_bar = tqdm(range(TCN_EPOCHS), desc="  [TCN] Épocas",
                     unit="ep", ncols=95, colour="magenta",
                     bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")

    # ── W&B tracker ───────────────────────────────────
    try:
        from wandb_tracker import tracker as _wb
    except ImportError:
        _wb = None

    for epoch in epoch_bar:
        # ── Train ──────────────────────────────────────
        model.train()
        total_loss = 0.0
        n_batches  = 0

        batch_bar = tqdm(train_dl, desc=f"    batch", leave=False,
                         unit="batch", ncols=85, colour="white")

        for xb, yb in batch_bar:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda" if _USE_AMP else "cpu",
                                dtype=_AMP_DTYPE, enabled=_USE_AMP):
                loss = criterion(model(xb), yb)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            n_batches  += 1
            batch_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / max(n_batches, 1)

        # ── Validación ─────────────────────────────────
        model.eval()
        preds_all, labels_all = [], []
        with torch.inference_mode():
            for xb, yb in test_dl:
                with torch.autocast(device_type="cuda" if _USE_AMP else "cpu",
                                    dtype=_AMP_DTYPE, enabled=_USE_AMP):
                    preds_all.extend(
                        model(xb.to(DEVICE, non_blocking=True)).argmax(1).cpu().numpy()
                    )
                labels_all.extend(yb.numpy())

        f1  = f1_score(labels_all, preds_all, average="macro", zero_division=0)
        acc = float(np.mean(np.array(preds_all) == np.array(labels_all)))

        # ── W&B: loguear época ─────────────────────────
        current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else TCN_LR
        if _wb is not None:
            _wb.log_epoch_tcn(epoch, avg_loss, f1, acc, current_lr, best_f1)

        # ── Actualizar barra de época ──────────────────
        epoch_bar.set_postfix({
            "loss": f"{avg_loss:.4f}",
            "F1":   f"{f1:.4f}",
            "acc":  f"{acc:.3f}",
            "best": f"{best_f1:.4f}",
            "pat":  patience_counter,
        })

        # ── Checkpointing ──────────────────────────────
        if f1 > best_f1:
            best_f1    = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            torch.save(best_state, os.path.join(CHECKPOINT_DIR, "tcn_best.pt"))
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                epoch_bar.write(f"  [TCN] Early stop en época {epoch+1}  best_F1={best_f1:.4f}")
                break

    if best_state:
        model.load_state_dict(best_state)

    # ── Métricas finales ───────────────────────────────
    preds_all  = np.array(preds_all)
    labels_all = np.array(labels_all)
    f1_macro   = f1_score(labels_all, preds_all, average="macro", zero_division=0)
    per_class  = f1_score(labels_all, preds_all, average=None,    zero_division=0)
    acc        = float(np.mean(preds_all == labels_all))

    metrics = {
        "tcn_f1":       f1_macro,
        "tcn_accuracy": acc,
        "tcn_sell_f1":  float(per_class[0]) if len(per_class) > 0 else 0,
        "tcn_hold_f1":  float(per_class[1]) if len(per_class) > 1 else 0,
        "tcn_buy_f1":   float(per_class[2]) if len(per_class) > 2 else 0,
    }
    tqdm.write(f"  [TCN] ✓ F1={f1_macro:.4f}  Acc={acc:.4f}")

    # ── W&B: resumen final del modelo ─────────────────
    if _wb is not None:
        _wb.log_model_summary("tcn", metrics, preds_all, labels_all)

    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "tcn_final.pt"))
    return model, metrics