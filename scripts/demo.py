"""
End-to-end demo — runs entirely on synthetic data, no audio files needed.

Speed fix: pre-compute CNN embeddings once for all windows, then train
only the LSTM+classifier on those embeddings. This makes training ~100x faster
because the CNN (the expensive part) only runs once instead of once per batch.

Run: python -u scripts/demo.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from rich.console import Console
from rich.table   import Table
from rich.panel   import Panel
from pathlib      import Path

from acoustic_momentum.synthetic import generate_synthetic_match
from acoustic_momentum.audio     import extract_mel_windows, normalize_windows
from acoustic_momentum.labels    import label_windows
from acoustic_momentum.model     import MomentumDetector, count_parameters
from acoustic_momentum.inference import find_lead_times

console = Console()

SEQ_LEN = 15  # windows per sequence (= 30s context at 2s/hop)


# ── Fast embedding dataset ─────────────────────────────────────────────────────

class EmbeddingDataset(Dataset):
    """Operates on pre-computed CNN embeddings — no CNN forward pass per batch."""

    def __init__(self, embeddings: torch.Tensor, labels: np.ndarray, seq_len: int = SEQ_LEN):
        self.emb = embeddings   # (N, embed_dim)
        self.seq_len = seq_len
        self.samples: list[tuple[int, int]] = []
        for i in range(seq_len, len(labels)):
            if np.any(labels[i - seq_len : i + 1] == -1):
                continue
            self.samples.append((i, int(labels[i])))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        i, label = self.samples[idx]
        seq = self.emb[i - self.seq_len : i]   # (seq_len, embed_dim)
        return seq, torch.tensor(label, dtype=torch.long)

    def class_counts(self):
        counts: dict[int, int] = {}
        for _, l in self.samples:
            counts[l] = counts.get(l, 0) + 1
        return counts

    def weighted_sampler(self):
        counts = self.class_counts()
        total  = sum(counts.values())
        wpc    = {c: total / (len(counts) * n) for c, n in counts.items()}
        w      = torch.tensor([wpc[l] for _, l in self.samples])
        return WeightedRandomSampler(w, num_samples=len(w), replacement=True)


@torch.no_grad()
def precompute_embeddings(windows: np.ndarray, encoder, device: str) -> torch.Tensor:
    """Run CNN encoder over all windows once. Returns (N, embed_dim) tensor."""
    encoder.eval()
    encoder.to(device)
    wins = torch.from_numpy(normalize_windows(windows))  # (N, M, T)
    out  = []
    bs   = 256  # large batch — no gradients needed, memory is fine
    for i in range(0, len(wins), bs):
        chunk = wins[i:i+bs].unsqueeze(1).to(device)  # (B, 1, M, T)
        out.append(encoder(chunk).cpu())
    return torch.cat(out, dim=0)   # (N, embed_dim)


# ── LSTM-only training (operates on pre-computed embeddings) ──────────────────

class LSTMHead(nn.Module):
    """Just the temporal head — encoder weights are frozen after pre-computation."""
    def __init__(self, embed_dim: int = 128, hidden: int = 64, n_classes: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(embed_dim, hidden, num_layers=2, batch_first=True,
                            dropout=0.3, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, n_classes)
        )
    def forward(self, x):               # x: (B, seq_len, embed_dim)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def train_on_embeddings(train_ds, val_ds, epochs=12, device="cpu"):
    embed_dim = train_ds.emb.shape[1]
    head      = LSTMHead(embed_dim).to(device)
    counts    = train_ds.class_counts()
    pos_w     = torch.tensor([1.0, 8.0], device=device)
    criterion = nn.CrossEntropyLoss(weight=pos_w)
    opt       = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    sched     = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    train_loader = DataLoader(train_ds, batch_size=64, sampler=train_ds.weighted_sampler())
    val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False)

    from sklearn.metrics import roc_auc_score
    best_auc, best_state = 0.0, None
    history = []

    for epoch in range(1, epochs + 1):
        head.train()
        total_loss = 0.0
        for embs, labels in train_loader:
            embs, labels = embs.to(device), labels.to(device)
            opt.zero_grad()
            loss = criterion(head(embs), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
        sched.step()

        # validate
        head.eval()
        all_p, all_l = [], []
        with torch.no_grad():
            for embs, labels in val_loader:
                p = torch.softmax(head(embs.to(device)), dim=1)[:, 1].cpu().numpy()
                all_p.extend(p); all_l.extend(labels.numpy())
        auc = roc_auc_score(all_l, all_p) if len(set(all_l)) > 1 else 0.5

        mark = " ★" if auc > best_auc else ""
        console.print(
            f"  Epoch {epoch:2d}/{epochs}  loss={total_loss/len(train_loader):.4f}"
            f"  val_auc={auc:.4f}{mark}"
        )
        if auc > best_auc:
            best_auc   = auc
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
        history.append(auc)

    if best_state:
        head.load_state_dict(best_state)
    return head, best_auc, history


# ── Inference using pre-computed embeddings ───────────────────────────────────

@torch.no_grad()
def score_with_head(windows: np.ndarray, encoder, head, device="cpu"):
    """Score a match: windows → embeddings → LSTM → momentum scores."""
    embs = precompute_embeddings(windows, encoder, device)
    head.eval()
    scores, times = [], []
    for i in range(SEQ_LEN, len(embs)):
        seq   = embs[i - SEQ_LEN : i].unsqueeze(0).to(device)
        prob  = torch.softmax(head(seq), dim=1)[0, 1].item()
        scores.append(prob)
        times.append(i)   # window index as proxy for time
    return np.array(times, dtype=np.float32), np.array(scores, dtype=np.float32)


# ── Main demo ─────────────────────────────────────────────────────────────────

def run_demo(
    n_train_matches: int   = 8,
    n_goals:         int   = 3,
    match_dur_min:   float = 15.0,
    epochs:          int   = 15,
    seed:            int   = 42,
):
    device = "cpu"

    console.print(Panel.fit(
        "[bold cyan]Acoustic Momentum Detector[/bold cyan]\n"
        "crowd noise → mel spectrogram → CNN encoder → LSTM → momentum score\n"
        "Speed strategy: pre-compute CNN embeddings once, train LSTM only",
        title="demo"
    ))

    # ── 1. build a shared CNN encoder (randomly initialized for demo) ─────────
    model   = MomentumDetector()
    encoder = model.encoder
    console.print(f"\n  Model parameters: {count_parameters(model):,}")
    console.print(f"  CNN encoder parameters: {count_parameters(encoder):,}")

    # ── 2. generate matches + pre-compute embeddings ──────────────────────────
    console.print(f"\n[yellow]1. Generating {n_train_matches} matches + pre-computing embeddings…[/yellow]")

    all_embs, all_labels = [], []
    for i in range(n_train_matches):
        audio, events = generate_synthetic_match(
            duration_min=match_dur_min, n_goals=n_goals, seed=seed + i
        )
        windows, timestamps = extract_mel_windows(audio)
        del audio
        goal_times = [ev.goal_sec for ev in events]
        labels     = label_windows(timestamps, goal_times)

        embs = precompute_embeddings(windows, encoder, device)
        all_embs.append(embs)
        all_labels.append(labels)

        pos = (labels == 1).sum()
        console.print(
            f"  match {i+1:2d}:  {len(windows):3d} windows → {embs.shape[1]}d embeddings  "
            f"pre-goal={pos}  goals={[f'{g:.0f}s' for g in goal_times]}"
        )

    # ── 3. build datasets from embeddings ─────────────────────────────────────
    # split by match to avoid leakage
    n        = len(all_embs)
    n_val    = max(1, n // 5)
    idxs     = np.random.default_rng(seed).permutation(n)
    val_idx  = idxs[:n_val].tolist()
    trn_idx  = idxs[n_val:].tolist()

    def cat_embs(idxs):
        e = torch.cat([all_embs[i] for i in idxs], dim=0)
        l = np.concatenate([all_labels[i] for i in idxs])
        return e, l

    trn_e, trn_l = cat_embs(trn_idx)
    val_e, val_l = cat_embs(val_idx)
    train_ds = EmbeddingDataset(trn_e, trn_l)
    val_ds   = EmbeddingDataset(val_e, val_l)

    counts = train_ds.class_counts()
    console.print(f"\n  Train: {len(train_ds):,} samples  Val: {len(val_ds):,}")
    console.print(f"  Classes: {counts}  (imbalance {counts.get(0,1)//max(counts.get(1,1),1)}:1)")

    # ── 4. train LSTM head on embeddings ──────────────────────────────────────
    console.print(f"\n[yellow]2. Training LSTM head for {epochs} epochs…[/yellow]")
    console.print("  (CNN embeddings already computed — each epoch is fast)\n")

    head, best_auc, history = train_on_embeddings(train_ds, val_ds, epochs=epochs, device=device)

    # ── 5. score a held-out test match ────────────────────────────────────────
    console.print(f"\n[yellow]3. Scoring held-out test match…[/yellow]")
    test_audio, test_events = generate_synthetic_match(
        duration_min=match_dur_min, n_goals=n_goals, seed=seed + 999
    )
    test_windows, test_ts = extract_mel_windows(test_audio)
    del test_audio
    test_goal_times = [ev.goal_sec for ev in test_events]

    # convert window indices back to seconds for lead-time calc
    window_times, scores = score_with_head(test_windows, encoder, head, device)
    # window index → actual seconds (2s hop, offset by SEQ_LEN)
    actual_ts = test_ts[SEQ_LEN:SEQ_LEN + len(scores)]
    lead_times = find_lead_times(actual_ts, scores, test_goal_times)

    # ── 6. results ────────────────────────────────────────────────────────────
    console.print(f"\n[yellow]4. Results[/yellow]")
    table = Table(title="Goal Lead-Time Analysis (held-out test match)")
    table.add_column("Goal", style="cyan")
    table.add_column("At (min:sec)")
    table.add_column("Lead time", style="green")
    table.add_column("Peak score (build-up window)")

    for i, (gt, lt) in enumerate(zip(test_goal_times, lead_times)):
        mask = (actual_ts >= gt - 120) & (actual_ts < gt)
        peak = float(scores[mask].max()) if mask.any() else 0.0
        table.add_row(
            str(i + 1),
            f"{int(gt)//60}:{int(gt)%60:02d}",
            f"{lt:.0f}s" if lt is not None else "[red]missed[/red]",
            f"{peak:.3f}",
        )

    console.print(table)

    valid = [l for l in lead_times if l is not None]
    console.print(Panel.fit(
        f"[bold green]Done.[/bold green]\n"
        f"Best val AUC:      {best_auc:.4f}\n"
        f"Goals w/ lead signal: {len(valid)}/{len(test_goal_times)}\n"
        f"Avg lead time:     {np.mean(valid):.0f}s  (on synthetic data)\n\n"
        f"Next: swap in real match audio via  scripts/ingest.py\n"
        f"Dashboard:         streamlit run dashboard/app.py",
        title="summary"
    ))


if __name__ == "__main__":
    run_demo()
