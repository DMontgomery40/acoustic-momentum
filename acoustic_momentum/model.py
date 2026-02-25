"""
MomentumDetector — ANE-optimized CNN encoder + LSTM temporal classifier.

CNN architecture uses depthwise-separable convolutions (MobileNet-style),
ReLU6 activations, and channel counts that are multiples of 64 — the three
patterns that maximize Apple Neural Engine utilization when exported via CoreML.

Architecture:
    Input  : (batch, seq_len, n_mels, time_frames)
    Encode : ANE CNN per window → (batch, seq_len, embed_dim)
    Context: bidirectional LSTM × 2 → (batch, seq_len, 2*hidden_dim)
    Classify: last timestep → (batch, n_classes)

Audio coverage per prediction (HOP_SEC=2, WINDOW_SEC=10, SEQ_LEN=15):
    (15 - 1) × 2 + 10 = 38 seconds of audio history.
    Prediction timestamp = end of last window (timestamps[i-1] + WINDOW_SEC).
    No lookahead — every byte of audio used was available at prediction time.

Compute targets:
    - Mel computation : torchaudio.transforms on MPS (Metal GPU)
    - CNN encoder     : ANE via CoreML export (export_encoder_coreml)
    - LSTM training   : CPU (BiLSTM faster than MPS at small batch sizes)
"""

from __future__ import annotations
from pathlib import Path

import torch
import torch.nn as nn
from acoustic_momentum.audio import N_MELS, WINDOW_FRAMES


# ── ANE-friendly building block ───────────────────────────────────────────────

class DSConvBlock(nn.Module):
    """
    Depthwise-separable convolution block.

    Two reasons this targets the Apple Neural Engine:
      1. Depthwise grouped conv maps directly to ANE's tiled execution units
      2. ReLU6 clips at 6 — compatible with ANE's INT8 quantization pipeline

    in_ch / out_ch should be multiples of 64 for optimal ANE memory tiling.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        # depthwise: spatial mixing per channel
        self.dw = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride,
                      padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
        )
        # pointwise: channel projection
        self.pw = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


# ── CNN encoder ───────────────────────────────────────────────────────────────

class SpectrogramCNN(nn.Module):
    """
    ANE-optimized CNN encoder for a single mel spectrogram window.

    Input : (batch, 1, n_mels, time_frames)
    Output: (batch, embed_dim)

    Channel progression: 1 → 32 → 64 → 128 → 128
      - stem (regular conv): handles single-channel input projection
      - blocks (DSConv ×3): depthwise-separable, multiples of 64 from block 2 on
      - global average pool: .mean(dim=[-2,-1]) — fully MPS-compatible
    """

    def __init__(self, n_mels: int = N_MELS, embed_dim: int = 128):
        super().__init__()

        # stem: regular conv for single-channel input (depthwise with 1 ch = no-op)
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )

        self.blocks = nn.Sequential(
            DSConvBlock(32,  64,  stride=2),   # → (64,  n_mels/2, frames/2)
            DSConvBlock(64,  128, stride=2),   # → (128, n_mels/4, frames/4)
            DSConvBlock(128, 128, stride=1),   # → (128, n_mels/4, frames/4)  refine
        )

        self.fc = nn.Sequential(
            nn.Linear(128, embed_dim),
            nn.ReLU6(inplace=True),
            nn.Dropout(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)                 # (B, 32,  M,   T  )
        x = self.blocks(x)               # (B, 128, M/4, T/4)
        x = x.mean(dim=[-2, -1])         # global avg pool → (B, 128)  [MPS-safe]
        return self.fc(x)                # (B, embed_dim)


# ── Full temporal model ───────────────────────────────────────────────────────

class MomentumDetector(nn.Module):
    """
    Full temporal model: sequence of mel windows → momentum classification.

    Parameters
    ----------
    seq_len    : windows per input sequence (default 15 → 38s audio coverage)
    embed_dim  : CNN output size
    hidden_dim : LSTM hidden size (bidirectional → output = 2×hidden_dim)
    n_classes  : 2 = binary (baseline / pre-goal momentum)
    """

    def __init__(
        self,
        n_mels:     int = N_MELS,
        seq_len:    int = 15,
        embed_dim:  int = 128,
        hidden_dim: int = 64,
        n_classes:  int = 2,
    ):
        super().__init__()
        self.seq_len = seq_len

        self.encoder = SpectrogramCNN(n_mels, embed_dim)

        self.lstm = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers    = 2,
            batch_first   = True,
            dropout       = 0.3,
            bidirectional = True,
        )

        lstm_out_dim = hidden_dim * 2   # bidirectional
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 64),
            nn.ReLU6(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, seq_len, n_mels, time_frames)
        Returns logits : (batch, n_classes)
        """
        B, S, M, T = x.shape
        x_flat     = x.view(B * S, 1, M, T)          # (B*S, 1, M, T)
        embeddings = self.encoder(x_flat)              # (B*S, embed_dim)
        embeddings = embeddings.view(B, S, -1)         # (B, S, embed_dim)
        lstm_out, _ = self.lstm(embeddings)            # (B, S, 2*hidden_dim)
        return self.classifier(lstm_out[:, -1, :])     # (B, n_classes)

    def momentum_score(self, x: torch.Tensor) -> torch.Tensor:
        """Return scalar P(pre-goal momentum) for a batch of sequences."""
        self.eval()
        with torch.no_grad():
            return torch.softmax(self.forward(x), dim=1)[:, 1]


# ── CoreML export ─────────────────────────────────────────────────────────────

def export_encoder_coreml(
    encoder: SpectrogramCNN,
    output_path: str | Path = "checkpoints/encoder.mlpackage",
    n_mels: int = N_MELS,
    window_frames: int = WINDOW_FRAMES,
) -> object:
    """
    Export the CNN encoder to CoreML (.mlpackage) for Apple Neural Engine inference.

    ComputeUnit.ALL lets CoreML dispatch to ANE when the workload fits.
    The exported model takes a single spectrogram window and outputs a 128-d embedding.

    Returns the coremltools MLModel object (also saved to output_path).
    """
    import coremltools as ct

    encoder.eval()
    encoder.cpu()
    example = torch.randn(1, 1, n_mels, window_frames)
    traced  = torch.jit.trace(encoder, example)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="spectrogram", shape=example.shape)],
        outputs=[ct.TensorType(name="embedding")],
        compute_units=ct.ComputeUnit.ALL,   # ANE + GPU + CPU, CoreML picks best
        minimum_deployment_target=ct.target.iOS16,
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(out))
    return mlmodel


# ── Utility ───────────────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
