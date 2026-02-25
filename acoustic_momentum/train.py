"""
Training loop with proper class-imbalance handling, AUC tracking, and checkpoint saving.

Key metrics:
  - ROC-AUC (primary): want > 0.65 on real data, > 0.85 on synthetic
  - Precision/Recall at threshold 0.5
  - Average momentum score at T-60s to T-5s before goals (should be >> baseline avg)

The class imbalance problem: pre-goal windows are ~2-5% of all windows.
We handle this with:
  1. WeightedRandomSampler (upsample minority class in batches)
  2. Weighted CrossEntropy (extra penalty for misclassifying pre-goal windows)
  3. AUC rather than accuracy as the primary metric
"""

from __future__ import annotations
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

from acoustic_momentum.model   import MomentumDetector, count_parameters
from acoustic_momentum.dataset import MomentumDataset


def train(
    model:        MomentumDetector,
    train_ds:     MomentumDataset,
    val_ds:       MomentumDataset,
    epochs:       int   = 25,
    lr:           float = 1e-3,
    batch_size:   int   = 32,
    device:       str   = "cpu",
    checkpoint_dir: str = "checkpoints",
    pos_weight:   float = 8.0,   # extra loss weight on pre-goal class
) -> dict:
    """
    Returns dict with best val AUC and training history.
    """
    Path(checkpoint_dir).mkdir(exist_ok=True)
    model = model.to(device)
    print(f"[train] Parameters: {count_parameters(model):,}  |  Device: {device}")

    counts = train_ds.class_counts()
    print(f"[train] Class distribution: {counts}  "
          f"(pos_weight={pos_weight:.1f}x on pre-goal class)")

    # ── DataLoaders ───────────────────────────────────────────────────────────
    sampler     = train_ds.weighted_sampler()
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,   num_workers=0)

    # ── Loss / Optim ──────────────────────────────────────────────────────────
    class_weights = torch.tensor([1.0, pos_weight], device=device)
    criterion     = nn.CrossEntropyLoss(weight=class_weights)
    optimizer     = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler     = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history       = {"train_loss": [], "val_auc": [], "val_f1": []}
    best_auc      = 0.0
    best_epoch    = 0

    for epoch in range(1, epochs + 1):
        # ── train ─────────────────────────────────────────────────────────────
        model.train()
        running_loss = 0.0
        t0 = time.time()

        for windows, labels in train_loader:
            windows = windows.to(device)
            labels  = labels.to(device)
            optimizer.zero_grad()
            logits  = model(windows)
            loss    = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        avg_loss = running_loss / len(train_loader)

        # ── validate ──────────────────────────────────────────────────────────
        val_auc, val_f1, avg_pre_goal, avg_baseline = evaluate(model, val_loader, device)

        history["train_loss"].append(avg_loss)
        history["val_auc"].append(val_auc)
        history["val_f1"].append(val_f1)

        marker = " ★" if val_auc > best_auc else ""
        print(
            f"  Epoch {epoch:3d}/{epochs}  "
            f"loss={avg_loss:.4f}  "
            f"val_auc={val_auc:.4f}  "
            f"val_f1={val_f1:.4f}  "
            f"pre-goal_score={avg_pre_goal:.3f}  "
            f"baseline_score={avg_baseline:.3f}  "
            f"({time.time()-t0:.1f}s){marker}"
        )

        if val_auc > best_auc:
            best_auc   = val_auc
            best_epoch = epoch
            torch.save(
                {"epoch": epoch, "auc": val_auc, "state_dict": model.state_dict()},
                Path(checkpoint_dir) / "best_model.pt",
            )

    print(f"\n[train] Best AUC {best_auc:.4f} at epoch {best_epoch}")
    return {"best_auc": best_auc, "best_epoch": best_epoch, "history": history}


@torch.no_grad()
def evaluate(
    model:  MomentumDetector,
    loader: DataLoader,
    device: str,
) -> tuple[float, float, float, float]:
    """
    Returns (roc_auc, f1, avg_score_pre_goal, avg_score_baseline).
    """
    model.eval()
    all_probs  = []
    all_labels = []

    for windows, labels in loader:
        windows = windows.to(device)
        logits  = model(windows)
        probs   = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.numpy())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)

    if len(set(all_labels)) < 2:
        return 0.5, 0.0, float(all_probs.mean()), float(all_probs.mean())

    auc = roc_auc_score(all_labels, all_probs)

    preds = (all_probs >= 0.5).astype(int)
    _, _, f1, _ = precision_recall_fscore_support(
        all_labels, preds, average="binary", zero_division=0
    )

    avg_pre  = float(all_probs[all_labels == 1].mean()) if (all_labels == 1).any() else 0.0
    avg_base = float(all_probs[all_labels == 0].mean()) if (all_labels == 0).any() else 0.0

    return float(auc), float(f1), avg_pre, avg_base
