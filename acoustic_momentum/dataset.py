"""
PyTorch Dataset for momentum detection training.

Each sample = a sequence of SEQ_LEN consecutive mel windows + a binary label.
Handles class imbalance via WeightedRandomSampler (pre-goal windows are ~2-5% of all windows).
"""

from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from acoustic_momentum.audio import normalize_windows

SEQ_LEN = 15  # consecutive windows per sample (= 30 seconds context at 2s/hop)


class MomentumDataset(Dataset):
    """
    Parameters
    ----------
    windows  : (n_windows, n_mels, time_frames) float32
    labels   : (n_windows,) int64   {0=baseline, 1=pre-goal, -1=blackout}
    seq_len  : number of consecutive windows per sample
    augment  : if True, apply mild time/amplitude jitter
    """

    def __init__(
        self,
        windows:  np.ndarray,
        labels:   np.ndarray,
        seq_len:  int  = SEQ_LEN,
        augment:  bool = False,
    ):
        self.seq_len = seq_len
        self.augment = augment

        # normalize once across the whole recording
        self.windows = torch.from_numpy(normalize_windows(windows))  # (N, M, T)
        self.raw_labels = labels

        # build (start_idx, label) for every valid window
        self.samples: list[tuple[int, int]] = []
        for i in range(seq_len, len(labels)):
            seq_labels = labels[i - seq_len : i + 1]
            # skip any sample that contains a blackout window
            if np.any(seq_labels == -1):
                continue
            # label of the LAST window in the sequence
            lbl = int(labels[i])
            self.samples.append((i, lbl))

    # ── PyTorch interface ──────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start, label = self.samples[idx]
        seq = self.windows[start - self.seq_len : start]  # (seq_len, M, T)

        if self.augment:
            seq = self._augment(seq)

        return seq, torch.tensor(label, dtype=torch.long)

    # ── augmentation ──────────────────────────────────────────────────────────

    def _augment(self, seq: torch.Tensor) -> torch.Tensor:
        # amplitude jitter: ±10%
        scale = 1.0 + (torch.rand(1).item() - 0.5) * 0.2
        seq   = seq * scale

        # time shift: drop first 0-3 windows, pad with zeros at start
        if torch.rand(1).item() < 0.3:
            shift = int(torch.randint(1, 4, (1,)).item())
            seq   = torch.cat([torch.zeros(shift, *seq.shape[1:]), seq[:-shift]], dim=0)

        return seq

    # ── class balance helpers ─────────────────────────────────────────────────

    def class_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for _, lbl in self.samples:
            counts[lbl] = counts.get(lbl, 0) + 1
        return counts

    def weighted_sampler(self) -> WeightedRandomSampler:
        """Return a sampler that up-samples the minority (pre-goal) class."""
        counts  = self.class_counts()
        n_total = sum(counts.values())
        weights_per_class = {c: n_total / (len(counts) * n) for c, n in counts.items()}
        weights = torch.tensor(
            [weights_per_class[lbl] for _, lbl in self.samples],
            dtype=torch.float,
        )
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def build_datasets(
    windows_list: list[np.ndarray],
    labels_list:  list[np.ndarray],
    val_frac:     float = 0.15,
    seq_len:      int   = SEQ_LEN,
) -> tuple[MomentumDataset, MomentumDataset]:
    """
    Build train/val datasets from a list of (windows, labels) per match.
    Splits at the MATCH level to avoid data leakage.
    """
    assert len(windows_list) == len(labels_list)
    n        = len(windows_list)
    n_val    = max(1, int(n * val_frac))
    indices  = np.random.permutation(n)
    val_idx  = indices[:n_val].tolist()
    trn_idx  = indices[n_val:].tolist()

    def concat(idxs: list[int], augment: bool) -> MomentumDataset:
        w = np.concatenate([windows_list[i] for i in idxs], axis=0)
        l = np.concatenate([labels_list[i]  for i in idxs], axis=0)
        return MomentumDataset(w, l, seq_len=seq_len, augment=augment)

    return concat(trn_idx, augment=True), concat(val_idx, augment=False)
