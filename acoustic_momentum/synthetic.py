"""
Synthetic crowd audio generator.

Used for:
  1. End-to-end pipeline testing without real match data
  2. Pre-training data augmentation
  3. Demo mode that runs immediately out of the box

Crowd phases modeled:
  BASELINE  — sustained background chatter, low amplitude (~60-65 dB equivalent)
  BUILD     — rising chants, increasing crowd engagement (approaching chance)
  PEAK      — celebration / goal reaction spike, maximum amplitude
  DEAD_BALL — abrupt drop during stoppage (throw-in, injury, VAR check)

The synthetic signal is band-limited broadband noise + chant harmonics at ~250-400 Hz,
modulated with a slow envelope. Not a perfect simulation, but structurally similar
enough to test whether the model architecture can learn temporal patterns.
"""

import numpy as np
from dataclasses import dataclass
from acoustic_momentum.audio import SAMPLE_RATE


@dataclass
class GoalEvent:
    kickoff_sec: float    # when the build-up begins
    goal_sec:    float    # actual goal timestamp


def _chant_harmonics(t: np.ndarray, fundamental: float, intensity: float) -> np.ndarray:
    """Simulate crowd chanting: fundamental + harmonics modulated by slow rhythm."""
    chant = np.zeros_like(t)
    chant_rhythm_hz = 1.5  # ~1.5 chants per second
    for harmonic in [1, 2, 3]:
        freq     = fundamental * harmonic
        envelope = 0.5 * (1.0 + np.sin(2.0 * np.pi * chant_rhythm_hz * t))
        chant   += (0.3 / harmonic) * intensity * envelope * np.sin(2.0 * np.pi * freq * t)
    return chant


def _crowd_segment(
    duration_sec: float,
    intensity:    float,
    rng:          np.random.Generator,
    sr:           int = SAMPLE_RATE,
) -> np.ndarray:
    """
    Generate one audio segment.
    intensity: 0.0 = silent baseline, 1.0 = peak celebration.
    """
    n = int(duration_sec * sr)
    t = np.linspace(0.0, duration_sec, n, endpoint=False)

    # broadband noise (crowd chatter base)
    noise = rng.standard_normal(n).astype(np.float32)

    # band-pass shape: boost 200–2000 Hz crowd vocal range
    # simple IIR approximation via difference of low-pass filters (no scipy import needed)
    # Just apply an amplitude envelope with some frequency coloring via running avg
    noise = np.convolve(noise, np.ones(5) / 5, mode="same")  # mild low-pass

    # add chanting harmonics above baseline
    if intensity > 0.2:
        fundamental = 260.0 + rng.uniform(-20, 20)
        noise += _chant_harmonics(t, fundamental, intensity)

    # high-frequency excitement spike at peak (> 0.8)
    if intensity > 0.8:
        screech = 0.4 * intensity * rng.standard_normal(n).astype(np.float32)
        noise += screech

    # scale by intensity
    scale = 0.15 + 0.85 * intensity
    noise = noise * scale

    # soft-clip to prevent hard clipping
    noise = np.tanh(noise * 0.8).astype(np.float32)

    return noise


def generate_synthetic_match(
    duration_min:   float = 90.0,
    n_goals:        int   = 3,
    seed:           int   = 42,
    sr:             int   = SAMPLE_RATE,
    build_sec:      float = 90.0,   # how long the build-up phase lasts before a goal
    peak_sec:       float = 30.0,   # celebration duration after goal
) -> tuple[np.ndarray, list[GoalEvent]]:
    """
    Generate a full synthetic match audio track.

    Returns
    -------
    audio  : np.ndarray  float32 mono at `sr` Hz
    events : list[GoalEvent]  with kickoff and goal timestamps in seconds
    """
    rng          = np.random.default_rng(seed)
    total_sec    = duration_min * 60.0
    n_samples    = int(total_sec * sr)
    audio        = np.zeros(n_samples, dtype=np.float32)

    # ── place goals randomly, at least 3 min from kickoff and each other ──────
    min_gap      = 180.0  # seconds between goals
    valid_range  = (180.0, total_sec - 120.0)
    goal_times   = []
    attempts     = 0
    while len(goal_times) < n_goals and attempts < 10_000:
        t = rng.uniform(*valid_range)
        if all(abs(t - g) > min_gap for g in goal_times):
            goal_times.append(float(t))
        attempts += 1
    goal_times.sort()

    events = [
        GoalEvent(kickoff_sec=max(0.0, t - build_sec), goal_sec=t)
        for t in goal_times
    ]

    # ── render second-by-second intensity curve ────────────────────────────────
    intensity = np.full(n_samples, 0.15, dtype=np.float32)  # baseline

    for ev in events:
        build_start  = int(ev.kickoff_sec * sr)
        goal_sample  = int(ev.goal_sec    * sr)
        peak_end     = min(n_samples, int((ev.goal_sec + peak_sec) * sr))
        build_length = goal_sample - build_start

        if build_length > 0:
            ramp = np.linspace(0.2, 0.85, build_length)
            intensity[build_start:goal_sample] = np.maximum(
                intensity[build_start:goal_sample], ramp
            )
        # peak celebration
        if goal_sample < n_samples:
            decay_len = peak_end - goal_sample
            if decay_len > 0:
                decay = np.linspace(1.0, 0.35, decay_len)
                intensity[goal_sample:peak_end] = np.maximum(
                    intensity[goal_sample:peak_end], decay
                )

    # ── render audio in 1-second chunks ────────────────────────────────────────
    chunk_sec = 1.0
    chunk_len = int(chunk_sec * sr)
    for i in range(0, n_samples - chunk_len + 1, chunk_len):
        avg_intensity = float(intensity[i : i + chunk_len].mean())
        seg           = _crowd_segment(chunk_sec, avg_intensity, rng, sr)
        audio[i : i + chunk_len] = seg

    return audio, events
