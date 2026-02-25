"""
Audio processing pipeline.

mel spectrogram extraction with sliding window — same architectural pattern as BirdNET
but tuned for crowd acoustic state detection rather than species classification.

Key parameters chosen for crowd audio:
- 10s windows: long enough to capture a chant build, short enough to be responsive
- 2s hop:      2-second stride keeps dense temporal coverage with half the windows
- 64 mel bins:  sufficient for crowd acoustics (chants/roars live in 200-4kHz)
- 22050 Hz SR:  voice/crowd frequency range (no need for higher SR)
"""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path

# ── shared constants (imported by model, dataset, inference) ──────────────────
SAMPLE_RATE   = 22050
WINDOW_SEC    = 10       # seconds per spectrogram window
HOP_SEC       = 2        # stride between windows (2s hop keeps ~same temporal resolution)
N_MELS        = 64       # 64 bins sufficient for crowd acoustic features
N_FFT         = 2048
HOP_LENGTH    = 1024     # larger FFT hop → fewer frames per window (~216 vs 432)
# derived
WINDOW_FRAMES = 1 + int(np.ceil(WINDOW_SEC * SAMPLE_RATE / HOP_LENGTH))  # ~216


def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load audio file as mono float32 at target sample rate."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32)


def mel_spectrogram(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Compute log-mel spectrogram. Returns (n_mels, time_frames) float32 array."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        fmax=8000,
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def extract_mel_windows(
    audio: np.ndarray | str | Path,
    window_sec: float = WINDOW_SEC,
    hop_sec: float    = HOP_SEC,
    sr: int           = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sliding-window mel spectrogram extraction.

    Returns
    -------
    spectrograms : np.ndarray  shape (n_windows, n_mels, time_frames)
    timestamps   : np.ndarray  shape (n_windows,)  seconds from start of audio
    """
    if isinstance(audio, (str, Path)):
        audio = load_audio(audio, sr)

    window_samples = int(window_sec * sr)
    hop_samples    = int(hop_sec    * sr)

    windows    = []
    timestamps = []

    for start in range(0, len(audio) - window_samples + 1, hop_samples):
        chunk = audio[start : start + window_samples]
        mel   = mel_spectrogram(chunk, sr)
        windows.append(mel)
        timestamps.append(start / sr)

    spectrograms = np.stack(windows).astype(np.float32)  # (n_windows, n_mels, frames)
    return spectrograms, np.array(timestamps, dtype=np.float32)


def normalize_windows(windows: np.ndarray) -> np.ndarray:
    """Per-dataset z-score normalization (call once on full match before training)."""
    mean = windows.mean()
    std  = windows.std() + 1e-6
    return (windows - mean) / std
