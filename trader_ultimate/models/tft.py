"""
models/tft.py — Temporal Fusion Transformer completo
=====================================================
Implementación fiel al paper de Lim et al. (2019).

Optimizaciones v2:
  - tqdm por época con loss, F1 y ETA en tiempo real
  - torch.cuda.amp (Automatic Mixed Precision) → fp16 en T4 (~2x speed)
  - GradScaler para gradientes fp16 seguros
  - @torch.inference_mode() en validación (más rápido que no_grad)
  - pin_memory=True + num_workers=2 en DataLoaders
  - prefetch_factor=2 para pipeline CPU→GPU sin esperas
  - torch.compile() si disponible (PyTorch >= 2.0)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from config import (
    TFT_D_MODEL, TFT_N_HEADS, TFT_N_LAYERS, TFT_LSTM_LAYERS,
    TFT_DROPOUT, DEVICE,
)

# ── AMP: solo activo si hay GPU ────────────────────────
_USE_AMP = torch.cuda.is_available()
_AMP_DTYPE = torch.float16 if _USE_AMP else torch.float32


# ════════════════════════════════════════════════════════
# Bloques fundamentales
# ════════════════════════════════════════════════════════

class GLU(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.fc = nn.Linear(d_model, d_model * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc(x)
        h1, h2 = h.chunk(2, dim=-1)
        return h1 * torch.sigmoid(h2)


class GatedResidualNetwork(nn.Module):
    def __init__(self, d_model: int, d_context: int = 0, dropout: float = TFT_DROPOUT):
        super().__init__()
        self.fc1      = nn.Linear(d_model, d_model)
        self.fc2      = nn.Linear(d_model, d_model)
        self.ctx_proj = nn.Linear(d_context, d_model, bias=False) if d_context > 0 else None
        self.glu      = GLU(d_model)
        self.ln       = nn.LayerNorm(d_model)
        self.dropout  = nn.Dropout(dropout)
        self.skip     = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor,
                context: torch.Tensor | None = None) -> torch.Tensor:
        residual = self.skip(x)
        h = F.elu(self.fc1(x))
        if context is not None and self.ctx_proj is not None:
            ctx = self.ctx_proj(context)
            while ctx.dim() < h.dim():
                ctx = ctx.unsqueeze(-2)
            h = h + ctx
        h = self.dropout(h)
        h = self.fc2(h)
        h = self.glu(h)
        return self.ln(residual + h)


# ════════════════════════════════════════════════════════
# Variable Selection Network
# ════════════════════════════════════════════════════════

class VariableSelectionNetwork(nn.Module):
    def __init__(self, num_features: int, d_model: int,
                 dropout: float = TFT_DROPOUT):
        super().__init__()
        self.num_features = num_features
        self.d_model      = d_model
        self.feature_projs = nn.ModuleList([
            nn.Linear(1, d_model) for _ in range(num_features)
        ])
        self.grn_weights = GatedResidualNetwork(num_features * d_model, dropout=dropout)
        self.weight_proj = nn.Linear(num_features * d_model, num_features)
        self.grn_features = nn.ModuleList([
            GatedResidualNetwork(d_model, dropout=dropout)
            for _ in range(num_features)
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq, _ = x.shape
        feat_embeds = []
        for k in range(self.num_features):
            feat_k = x[:, :, k:k+1]
            feat_k = self.feature_projs[k](feat_k)
            feat_embeds.append(feat_k)
        concat = torch.cat(feat_embeds, dim=-1)
        flat   = concat.view(batch * seq, -1)
        w      = self.grn_weights(flat)
        w      = self.weight_proj(w)
        w      = torch.softmax(w, dim=-1)
        w      = w.view(batch, seq, self.num_features)
        output = torch.zeros(batch, seq, self.d_model, device=x.device, dtype=x.dtype)
        for k in range(self.num_features):
            h_k = self.grn_features[k](feat_embeds[k].view(batch * seq, self.d_model))
            h_k = h_k.view(batch, seq, self.d_model)
            output = output + w[:, :, k:k+1] * h_k
        return output, w


# ════════════════════════════════════════════════════════
# Temporal Fusion Transformer completo
# ════════════════════════════════════════════════════════

class TemporalFusionTransformer(nn.Module):
    def __init__(self, num_features: int, num_classes: int = 3,
                 d_model: int = TFT_D_MODEL, n_heads: int = TFT_N_HEADS,
                 n_layers: int = TFT_N_LAYERS, lstm_layers: int = TFT_LSTM_LAYERS,
                 dropout: float = TFT_DROPOUT):
        super().__init__()
        self.d_model = d_model
        self.vsn     = VariableSelectionNetwork(num_features, d_model, dropout)
        self.lstm    = nn.LSTM(d_model, d_model, num_layers=lstm_layers,
                               batch_first=True,
                               dropout=dropout if lstm_layers > 1 else 0.0)
        self.glu_lstm = GLU(d_model)
        self.ln_lstm  = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, n_heads,
                                               dropout=dropout, batch_first=True)
        self.ln_attn   = nn.LayerNorm(d_model)
        self.glu_attn  = GLU(d_model)
        self.ln_glu    = nn.LayerNorm(d_model)
        self.grn_out   = GatedResidualNetwork(d_model, dropout=dropout)
        self.dropout   = nn.Dropout(dropout)
        self.fc_head   = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_vsn, _ = self.vsn(x)
        lstm_out, _ = self.lstm(x_vsn)
        lstm_gated  = self.glu_lstm(lstm_out)
        lstm_out    = self.ln_lstm(x_vsn + lstm_gated)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_gated  = self.glu_attn(attn_out)
        attn_out    = self.ln_glu(lstm_out + attn_gated)
        grn_out     = self.grn_out(attn_out)
        last        = grn_out[:, -1, :]
        last        = self.dropout(last)
        return self.fc_head(last)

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

def train_tft(X_train: np.ndarray, y_train: np.ndarray,
              X_test: np.ndarray,  y_test: np.ndarray,
              num_features: int) -> tuple["TemporalFusionTransformer", dict]:
    """
    Entrena el TFT con:
      - tqdm por época mostrando loss, F1 y tiempo restante estimado
      - AMP (fp16) para ~2x velocidad en T4
      - pin_memory + num_workers para pipeline GPU sin esperas
    """
    import os
    import time
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from sklearn.metrics import f1_score
    from data.dataset import MarketDataset
    from config import (TFT_EPOCHS, TFT_BATCH_SIZE, TFT_LR, TFT_WEIGHT_DECAY,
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
        train_ds, batch_size=TFT_BATCH_SIZE, sampler=sampler,
        num_workers=_nw, pin_memory=_USE_AMP,
        prefetch_factor=2 if _nw > 0 else None,
        persistent_workers=(_nw > 0),
    )
    test_dl = DataLoader(
        test_ds, batch_size=TFT_BATCH_SIZE, shuffle=False,
        num_workers=_nw, pin_memory=_USE_AMP,
        prefetch_factor=2 if _nw > 0 else None,
        persistent_workers=(_nw > 0),
    )

    model     = TemporalFusionTransformer(num_features=num_features).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=TFT_LR,
                                   weight_decay=TFT_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=TFT_EPOCHS, eta_min=TFT_LR * 0.1)

    # ── AMP scaler ────────────────────────────────────
    scaler = torch.cuda.amp.GradScaler(enabled=_USE_AMP)

    # ── Opcional: compilar el modelo (PyTorch >= 2.0) ─
    if hasattr(torch, "compile") and _USE_AMP:
        try:
            model = torch.compile(model)
        except Exception:
            pass  # silencioso si falla (Colab no siempre lo soporta)

    best_f1, best_state = 0.0, None
    patience_counter    = 0

    dist = train_ds.class_distribution()
    print(f"\n  [TFT] Entrenando {TFT_EPOCHS} épocas  "
          f"| AMP={'ON' if _USE_AMP else 'OFF'}  "
          f"| Device={DEVICE}")
    print(f"  [TFT] Train: SELL={dist['SELL']}({dist['SELL%']:.1f}%) "
          f"HOLD={dist['HOLD']}({dist['HOLD%']:.1f}%) "
          f"BUY={dist['BUY']}({dist['BUY%']:.1f}%)")

    # ── tqdm por época ────────────────────────────────
    epoch_bar = tqdm(range(TFT_EPOCHS), desc="  [TFT] Épocas",
                     unit="ep", ncols=95, colour="blue",
                     bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")

    # ── W&B tracker (import lazy para no romper si no está) ──
    try:
        from wandb_tracker import tracker as _wb
    except ImportError:
        _wb = None

    for epoch in epoch_bar:
        # ── Train ──────────────────────────────────────
        model.train()
        total_loss  = 0.0
        n_batches   = 0

        batch_bar = tqdm(train_dl, desc=f"    batch", leave=False,
                         unit="batch", ncols=85, colour="white")

        for xb, yb in batch_bar:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda" if _USE_AMP else "cpu",
                                dtype=_AMP_DTYPE, enabled=_USE_AMP):
                logits = model(xb)
                loss   = criterion(logits, yb)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            n_batches  += 1
            batch_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)

        # ── Validación ─────────────────────────────────
        model.eval()
        all_preds, all_labels = [], []
        with torch.inference_mode():
            for xb, yb in test_dl:
                with torch.autocast(device_type="cuda" if _USE_AMP else "cpu",
                                    dtype=_AMP_DTYPE, enabled=_USE_AMP):
                    preds = model(xb.to(DEVICE, non_blocking=True)).argmax(1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(yb.numpy())

        f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))

        # ── W&B: loguear época ─────────────────────────
        current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else TFT_LR
        if _wb is not None:
            _wb.log_epoch_tft(epoch, avg_loss, f1, acc, current_lr, best_f1)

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
            torch.save(best_state, os.path.join(CHECKPOINT_DIR, "tft_best.pt"))
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                epoch_bar.write(f"  [TFT] Early stop en época {epoch+1}  best_F1={best_f1:.4f}")
                break

    if best_state:
        model.load_state_dict(best_state)

    # ── Métricas finales ───────────────────────────────
    model.eval()
    all_preds, all_labels = [], []
    with torch.inference_mode():
        for xb, yb in test_dl:
            with torch.autocast(device_type="cuda" if _USE_AMP else "cpu",
                                dtype=_AMP_DTYPE, enabled=_USE_AMP):
                all_preds.extend(model(xb.to(DEVICE, non_blocking=True)).argmax(1).cpu().numpy())
            all_labels.extend(yb.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    f1_macro   = f1_score(all_labels, all_preds, average="macro",  zero_division=0)
    f1_micro   = f1_score(all_labels, all_preds, average="micro",  zero_division=0)
    acc        = float(np.mean(all_preds == all_labels))
    per_class  = f1_score(all_labels, all_preds, average=None, zero_division=0)

    metrics = {
        "nn_f1":        f1_macro,
        "nn_f1_micro":  f1_micro,
        "nn_accuracy":  acc,
        "sell_f1":      float(per_class[0]) if len(per_class) > 0 else 0,
        "hold_f1":      float(per_class[1]) if len(per_class) > 1 else 0,
        "buy_f1":       float(per_class[2]) if len(per_class) > 2 else 0,
    }
    tqdm.write(f"  [TFT] ✓ F1={f1_macro:.4f}  Acc={acc:.4f}  "
               f"SELL={metrics['sell_f1']:.3f}  BUY={metrics['buy_f1']:.3f}")

    # ── W&B: resumen final del modelo ─────────────────
    if _wb is not None:
        _wb.log_model_summary("tft", metrics, all_preds, all_labels)

    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "tft_final.pt"))
    return model, metrics