"""
Full-match inference: audio file → momentum score time series.

Produces a (timestamps, scores) array suitable for:
  - Dashboard visualization
  - Comparison against in-play odds feed
  - Calculating lead-time to goals (the headline result)
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import torch

from acoustic_momentum.audio   import extract_mel_windows, normalize_windows, WINDOW_SEC
from acoustic_momentum.model   import MomentumDetector
from acoustic_momentum.dataset import SEQ_LEN


def load_model(checkpoint_path: str | Path, device: str = "cpu") -> MomentumDetector:
    ckpt  = torch.load(str(checkpoint_path), map_location=device)
    model = MomentumDetector()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.to(device)
    return model


@torch.no_grad()
def score_match(
    audio_path:      str | Path,
    model:           MomentumDetector,
    device:          str = "cpu",
    batch_size:      int = 64,
    seq_len:         int = SEQ_LEN,
    progress:        bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run momentum scoring over an entire match audio file.

    Returns
    -------
    timestamps : np.ndarray  shape (n,)  seconds from audio start
    scores     : np.ndarray  shape (n,)  P(pre-goal momentum), range [0, 1]
    """
    # 1. extract windows
    windows, timestamps = extract_mel_windows(str(audio_path))
    windows = normalize_windows(windows)
    windows_t = torch.from_numpy(windows)   # (N, M, T)

    # 2. slide a seq_len window across the match
    score_times  = []
    score_values = []
    batch_seqs   = []
    batch_ts     = []

    total = len(windows) - seq_len
    for i in range(seq_len, len(windows)):
        seq = windows_t[i - seq_len : i]    # (seq_len, M, T)  — windows [i-seq_len .. i-1]
        batch_seqs.append(seq)
        # Honest timestamp: end of the LAST window in the sequence (not start of window i).
        # Window i-1 starts at timestamps[i-1] and ends at timestamps[i-1] + WINDOW_SEC.
        # Claiming timestamps[i] (start of the NEXT, unseen window) would give up to
        # WINDOW_SEC seconds of lookahead — a time-leak that inflates reported lead times.
        batch_ts.append(float(timestamps[i - 1]) + WINDOW_SEC)

        if len(batch_seqs) == batch_size or i == len(windows) - 1:
            batch   = torch.stack(batch_seqs).to(device)  # (B, seq_len, M, T)
            logits  = model(batch)
            probs   = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            score_values.extend(probs.tolist())
            score_times.extend(batch_ts)
            batch_seqs.clear()
            batch_ts.clear()

        if progress and i % 500 == 0:
            pct = int(100 * (i - seq_len) / max(total, 1))
            print(f"\r  Scoring... {pct}%", end="", flush=True)

    if progress:
        print("\r  Scoring... done.     ")

    return np.array(score_times, dtype=np.float32), np.array(score_values, dtype=np.float32)


def find_lead_times(
    timestamps:  np.ndarray,
    scores:      np.ndarray,
    goal_times:  list[float],
    threshold:   float = 0.5,
    window_sec:  float = 120.0,
) -> list[float | None]:
    """
    For each goal, find how many seconds before the goal the model first crossed `threshold`.

    Returns a list of lead times (in seconds) or None if the model never crossed threshold.
    This is the headline metric: "model fires X seconds before goals on average."
    """
    lead_times = []
    for gt in goal_times:
        # look only in the build-up window before this goal
        mask   = (timestamps >= gt - window_sec) & (timestamps < gt)
        t_wind = timestamps[mask]
        s_wind = scores[mask]

        firing = t_wind[s_wind >= threshold]
        if len(firing) == 0:
            lead_times.append(None)
        else:
            lead_times.append(float(gt - firing[0]))  # seconds of lead time

    return lead_times
