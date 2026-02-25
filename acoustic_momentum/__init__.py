"""
Acoustic Momentum Detector
--------------------------
Extracts crowd acoustic momentum signals from sports broadcast audio
as a predictive signal for in-play betting edge detection.

The core insight: crowd acoustic state leads scoring events by 15-90 seconds.
Before a goal, the crowd reacts to what they're seeing—a player through on goal,
a keeper off his line, a tactical collapse—before any of it hits structured data feeds.

Architecture: mel spectrogram windows → CNN encoder → LSTM temporal model → momentum score
"""

from acoustic_momentum.audio import extract_mel_windows, load_audio
from acoustic_momentum.model import MomentumDetector

__all__ = ["extract_mel_windows", "load_audio", "MomentumDetector"]
