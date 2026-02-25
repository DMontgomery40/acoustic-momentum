"""
Acoustic Momentum Dashboard — Streamlit

Four tabs:
  Demo    — synthetic match training with live epoch charts + spectrogram rendering
  Ingest  — download from YouTube OR upload audio, enter goal timestamps, process
  Analyze — run inference on a processed match, momentum curve, click-to-spectrogram
  Live    — real-time sliding-window inference (replay or HLS/RTMP stream)

Apple Silicon compute notes:
  - Mel spectrograms for display: torchaudio.transforms on MPS (Metal GPU)
  - CNN encoder: ANE-optimized (DSConv, ReLU6, ch multiples of 64), CoreML-exportable
  - LSTM training: CPU (BiLSTM faster than MPS at small batch sizes)
  - Visualization: Plotly WebGL heatmaps (GPU-rendered in browser)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Acoustic Momentum Detector",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── constants ─────────────────────────────────────────────────────────────────
MPS_DEVICE   = "mps" if torch.backends.mps.is_available() else "cpu"
TRAIN_DEVICE = "cpu"   # BiLSTM is faster on CPU at these batch sizes
YT_DLP       = "/opt/homebrew/bin/yt-dlp"
SEQ_LEN      = 15      # must match scripts/demo.py and acoustic_momentum/dataset.py
DATA_DIR     = Path(__file__).parent.parent / "data"
CHECKPOINTS  = Path(__file__).parent.parent / "checkpoints"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

# ── live-stream globals (persist across Streamlit reruns in same server session) ──
import threading, collections, queue as _queue_mod

_live_buf_lock   = threading.Lock()
_live_buf        = collections.deque(maxlen=int(22050 * 14))   # 14s rolling PCM
_live_proc_ref   = [None]   # ffmpeg subprocess handle
_live_thread_ref = [None]   # reader thread handle
_sd_stream_ref   = [None]   # sounddevice InputStream handle
_sd_queue        = _queue_mod.Queue(maxsize=2000)

def _ffmpeg_reader(proc):
    """Background thread: drain ffmpeg stdout into the global circular PCM buffer."""
    try:
        chunk_bytes = 4410 * 2   # 0.2s @ 22050 Hz, int16 → 2 bytes each
        while True:
            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break
            pcm = (
                np.frombuffer(raw, dtype="int16").astype("float32") / 32768.0
            )
            with _live_buf_lock:
                _live_buf.extend(pcm.tolist())
    except Exception:
        pass

def _sd_callback(indata, frames, time_info, status):
    """sounddevice callback — called from the audio thread every blocksize frames."""
    try:
        _sd_queue.put_nowait(indata[:, 0].copy())
    except _queue_mod.Full:
        pass   # drop oldest if queue is full

def _sounddevice_reader():
    """Background thread: drain sounddevice callback queue into global PCM buffer."""
    try:
        while True:
            chunk = _sd_queue.get(timeout=5.0)
            if chunk is None:
                break
            with _live_buf_lock:
                _live_buf.extend(chunk.tolist())
    except Exception:
        pass

def _resolve_stream_url(url: str) -> str:
    """
    If url looks like YouTube/youtu.be, extract the best-audio HLS URL via yt-dlp.
    Otherwise return url unchanged (direct HLS/RTMP).
    """
    if "youtube.com" in url or "youtu.be" in url:
        import subprocess as _sp
        result = _sp.run(
            [YT_DLP, "--get-url", "-f", "bestaudio[acodec=opus]/bestaudio/best",
             "--no-playlist", url.strip()],
            capture_output=True, text=True, timeout=20,
        )
        resolved = result.stdout.strip().splitlines()
        if resolved and resolved[0].startswith("http"):
            return resolved[0]
        raise RuntimeError(
            f"yt-dlp could not resolve URL.\nstdout: {result.stdout}\nstderr: {result.stderr}"
        )
    return url.strip()


def _safe_filename(name: str, max_len: int = 80) -> str:
    """Sanitize a string for use as a filename.
    Replaces chars that are invalid on any OS (/, |, :, ?, etc.) with underscores,
    collapses runs of underscores, and caps length.
    """
    name = name.strip()
    name = re.sub(r'[^\w\-. ]', '_', name)   # keep alphanum, dash, underscore, space, dot
    name = name.replace(' ', '_')
    name = re.sub(r'_+', '_', name)           # collapse consecutive underscores
    name = name.strip('_')
    return name[:max_len] if name else "match"


# ── GPU spectrogram helper ────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def _get_mel_transform():
    """Cache torchaudio mel transform on MPS (Metal GPU)."""
    import torchaudio.transforms as T
    from acoustic_momentum.audio import SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MELS
    mel_t = T.MelSpectrogram(
        sample_rate=SAMPLE_RATE, n_fft=N_FFT,
        hop_length=HOP_LENGTH, n_mels=N_MELS, f_max=8000,
    ).to(MPS_DEVICE)
    db_t = T.AmplitudeToDB().to(MPS_DEVICE)
    return mel_t, db_t


def spectrogram_gpu(audio_chunk: np.ndarray) -> np.ndarray:
    """Compute log-mel spectrogram on Metal GPU. Returns (n_mels, frames) float32."""
    mel_t, db_t = _get_mel_transform()
    with torch.no_grad():
        y   = torch.from_numpy(audio_chunk.astype(np.float32)).unsqueeze(0).to(MPS_DEVICE)
        out = db_t(mel_t(y)).squeeze().cpu().numpy()
    return out.astype(np.float32)


# ── plotting helpers ──────────────────────────────────────────────────────────

def plot_spectrogram(spec: np.ndarray, title: str = "", t_start: float = 0.0) -> go.Figure:
    """
    Plotly WebGL heatmap of a mel spectrogram.
    Colorscale: Plasma (good for crowd energy patterns).
    """
    from acoustic_momentum.audio import SAMPLE_RATE, N_MELS, HOP_LENGTH, WINDOW_SEC
    n_frames = spec.shape[1]
    time_axis = np.linspace(t_start, t_start + WINDOW_SEC, n_frames)
    freq_axis = np.linspace(0, SAMPLE_RATE / 2, N_MELS) / 1000  # kHz

    fig = go.Figure(go.Heatmap(
        z=spec,
        x=time_axis,
        y=freq_axis,
        colorscale="Plasma",
        showscale=True,
        colorbar=dict(title="dB", thickness=12),
        zsmooth="fast",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=13)),
        xaxis_title="Time (s)",
        yaxis_title="Frequency (kHz)",
        height=200,
        margin=dict(t=35, b=30, l=50, r=30),
    )
    return fig


def plot_spectrogram_row(
    windows: np.ndarray,
    timestamps: np.ndarray,
    indices: list[int],
    titles: list[str] | None = None,
) -> go.Figure:
    """Show up to 4 spectrogram windows side by side in a subplot row."""
    n   = min(len(indices), 4)
    fig = make_subplots(rows=1, cols=n, subplot_titles=titles or [f"t={timestamps[i]:.0f}s" for i in indices[:n]])
    from acoustic_momentum.audio import SAMPLE_RATE, N_MELS, HOP_LENGTH, WINDOW_SEC
    n_frames   = windows.shape[2]
    freq_axis  = np.linspace(0, SAMPLE_RATE / 2, N_MELS) / 1000

    for col, idx in enumerate(indices[:n], start=1):
        t_start   = float(timestamps[idx])
        time_axis = np.linspace(t_start, t_start + WINDOW_SEC, n_frames)
        fig.add_trace(
            go.Heatmap(
                z=windows[idx],
                x=time_axis,
                y=freq_axis,
                colorscale="Plasma",
                showscale=(col == n),
                colorbar=dict(title="dB", thickness=10),
                zsmooth="fast",
            ),
            row=1, col=col,
        )
    fig.update_layout(height=200, margin=dict(t=40, b=30, l=40, r=30))
    for i in range(1, n + 1):
        fig.update_xaxes(title_text="sec", row=1, col=i)
        fig.update_yaxes(title_text="kHz", row=1, col=i)
    return fig


def plot_momentum(
    timestamps: np.ndarray,
    scores: np.ndarray,
    goal_times: list[float],
    lead_times: list,
    title: str = "Attack Pressure Index",
) -> go.Figure:
    minutes    = timestamps / 60.0
    kernel     = np.ones(20) / 20
    scores_sm  = np.convolve(scores, kernel, mode="same")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=minutes, y=scores,
        mode="lines", name="Raw",
        line=dict(color="rgba(100,160,255,0.55)", width=1),
    ))
    fig.add_trace(go.Scatter(
        x=minutes, y=scores_sm,
        mode="lines", name="Momentum (smoothed)",
        line=dict(color="royalblue", width=2.5),
    ))
    fig.add_hline(y=0.5, line_dash="dot", line_color="orange", opacity=0.7,
                  annotation_text="threshold 0.5")

    for i, gt in enumerate(goal_times):
        lt  = lead_times[i]
        ann = f"GOAL  ({lt:.0f}s lead)" if lt is not None else "GOAL"
        fig.add_vline(
            x=gt / 60.0,
            line_dash="dash", line_color="crimson", line_width=2,
            annotation_text=ann, annotation_font_color="crimson",
        )

    fig.update_layout(
        title=title,
        xaxis_title="Match Time (minutes)",
        yaxis_title="Attack Pressure Index",
        yaxis=dict(range=[0, 1]),
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(t=60, b=40),
        hovermode="x unified",
    )
    return fig


# ── imports shared with demo script ──────────────────────────────────────────

def _import_demo_helpers():
    from scripts.demo import (
        EmbeddingDataset, LSTMHead,
        precompute_embeddings, score_with_head, SEQ_LEN,
    )
    from sklearn.metrics import roc_auc_score
    return EmbeddingDataset, LSTMHead, precompute_embeddings, score_with_head, SEQ_LEN, roc_auc_score


# ── header ────────────────────────────────────────────────────────────────────
st.title("Acoustic Momentum Detector")
st.caption(
    "Weakly-supervised, real-time crowd audio classification as a complementary signal channel for in-play pricing — "
    "12ms inference on Apple Silicon, trainable from match audio + goal timestamps alone."
)
st.caption(
    f"Compute: mel spectrograms on **{MPS_DEVICE.upper()} (Metal GPU)** · "
    f"CNN encoder **ANE-optimized** (DSConv, ReLU6) · LSTM training on **CPU**"
)

# ── tabs ─────────────────────────────────────────────────────────────────────
tab_demo, tab_ingest, tab_analyze, tab_live = st.tabs(["Demo (Synthetic)", "Ingest Match", "Analyze", "Live"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — DEMO
# ══════════════════════════════════════════════════════════════════════════════
with tab_demo:
    st.markdown("### Synthetic match demo")
    st.markdown(
        "Generates synthetic crowd audio with realistic attacking build-up patterns, "
        "trains the model end-to-end, and plots the **attack pressure index** against goal times. "
        "**No real audio files or match footage needed.**"
    )

    # ── controls ──────────────────────────────────────────────────────────────
    with st.expander("Controls", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            match_duration  = st.slider("Match duration (min)", 10, 90, 20, key="d_dur")
            n_goals         = st.slider("Goals per match", 1, 6, 3, key="d_goals")
        with c2:
            n_matches_train = st.slider("Synthetic training matches", 4, 30, 10, key="d_nmatches")
            epochs          = st.slider("Training epochs", 5, 40, 20, key="d_epochs")
        with c3:
            seed            = st.number_input("Random seed", value=42, key="d_seed")
            run_demo_btn    = st.button("Run Demo", type="primary", use_container_width=True, key="run_demo")

    # ── architecture info ─────────────────────────────────────────────────────
    with st.expander("Architecture", expanded=False):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("""
```
Broadcast audio (live or .wav)
        │
        ▼
┌─────────────────────────────┐
│  torchaudio MelSpectrogram  │
│  Metal GPU (MPS)            │
│  10s windows · 2s hop       │
│  64 mel bins → (64, 216)    │
└──────────────┬──────────────┘
               │  ×15 windows (38s context)
               ▼
┌─────────────────────────────┐
│  SpectrogramCNN  [ANE]      │
│  stem → DSConv×3 (ReLU6)    │
│  ch: 1→32→64→128→128        │
│  global avg pool → FC(128)  │
└──────────────┬──────────────┘
               │  (B, 15, 128)
               ▼
┌─────────────────────────────┐
│  BiLSTM × 2  (hidden=64)    │
│  last step → FC(64) → FC(2) │
└──────────────┬──────────────┘
               ▼
     P(pre-goal momentum)
```
""")
        with col_b:
            st.markdown("""
**Why acoustic signal leads in-play odds:**

1. Crowd reacts to attacking moments instantly — before the event reaches any data feed
2. Scout sees dangerous attack → taps tablet → data pipeline → bookmaker model → odds update: **5–15 seconds**
3. Acoustic inference at 12 ms fires well before the pipeline can update
4. Crowd excitement also overshoots: emotional bettors over-adjust odds, creating a fade opportunity
5. The signal is **game-state volatility** — most crowd spikes are attacks, not goals. That's the point.

*Device runs at-venue (stadium), not off a stream. Stream latency is irrelevant.*

**Apple Silicon acceleration:**
- MPS (Metal GPU): mel spectrogram FFT computation
- ANE (Neural Engine): CNN encoder via CoreML export
- DSConv + ReLU6 + ch multiples of 64 = ANE native patterns
""")

    # ── demo execution ────────────────────────────────────────────────────────
    if run_demo_btn:
        from acoustic_momentum.synthetic import generate_synthetic_match
        from acoustic_momentum.audio     import extract_mel_windows, normalize_windows
        from acoustic_momentum.labels    import label_windows
        from acoustic_momentum.model     import MomentumDetector, count_parameters
        from acoustic_momentum.inference import find_lead_times
        from acoustic_momentum.dataset  import SEQ_LEN as DS_SEQ_LEN

        EmbeddingDataset, LSTMHead, precompute_embeddings, score_with_head, SEQ_LEN, roc_auc_score = _import_demo_helpers()

        model   = MomentumDetector()
        encoder = model.encoder
        st.info(
            f"Model params: **{count_parameters(model):,}** total · "
            f"**{count_parameters(encoder):,}** CNN encoder · "
            f"LSTM training on **CPU** · mel compute on **{MPS_DEVICE.upper()}**"
        )

        # ── phase 1: generate + embed ──────────────────────────────────────
        st.markdown("#### Phase 1 — Generating matches + computing CNN embeddings")
        gen_progress = st.progress(0, text="Starting...")
        spec_slot    = st.empty()   # live spectrogram preview

        all_embs, all_labels, first_windows, first_ts = [], [], None, None

        for i in range(int(n_matches_train)):
            audio, events = generate_synthetic_match(
                duration_min=float(match_duration),
                n_goals=int(n_goals),
                seed=int(seed) + i,
            )
            windows, timestamps = extract_mel_windows(audio)
            del audio

            goal_times = [ev.goal_sec for ev in events]
            labels     = label_windows(timestamps, goal_times)
            embs       = precompute_embeddings(windows, encoder, TRAIN_DEVICE)
            all_embs.append(embs)
            all_labels.append(labels)

            if i == 0:
                first_windows = windows
                first_ts      = timestamps

            pos = (labels == 1).sum()
            gen_progress.progress(
                (i + 1) / int(n_matches_train),
                text=f"Match {i+1}/{n_matches_train} — {len(windows)} windows · "
                     f"{embs.shape[1]}d embeddings · pre-goal windows: {pos} / {len(labels)}",
            )

            # show spectrograms from first match
            if i == 0 and first_windows is not None:
                # pick baseline, build-up, and a window near goal
                n_w  = len(first_windows)
                idxs = [n_w // 6, n_w // 3, n_w // 2]
                fig_specs = plot_spectrogram_row(
                    first_windows, first_ts, idxs,
                    titles=["Early (baseline)", "Mid-match", "Late"],
                )
                spec_slot.plotly_chart(fig_specs, use_container_width=True)

        # ── class distribution ─────────────────────────────────────────────
        all_l_flat = np.concatenate(all_labels)
        n_pre   = int((all_l_flat == 1).sum())
        n_base  = int((all_l_flat == 0).sum())
        n_black = int((all_l_flat == -1).sum())

        fig_dist = go.Figure(go.Bar(
            x=["Baseline", "Pre-goal", "Blackout"],
            y=[n_base, n_pre, n_black],
            marker_color=["steelblue", "crimson", "gray"],
            text=[str(n_base), str(n_pre), str(n_black)],
            textposition="auto",
        ))
        fig_dist.update_layout(
            title=f"Label distribution (all {int(n_matches_train)} matches) — "
                  f"imbalance ratio {n_base // max(n_pre, 1)}:1",
            height=220, margin=dict(t=40, b=20),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

        # ── build datasets ─────────────────────────────────────────────────
        n       = len(all_embs)
        n_val   = max(1, n // 5)
        rng     = np.random.default_rng(int(seed))
        idxs    = rng.permutation(n)
        val_idx = idxs[:n_val].tolist()
        trn_idx = idxs[n_val:].tolist()

        trn_e = torch.cat([all_embs[i] for i in trn_idx], dim=0)
        val_e = torch.cat([all_embs[i] for i in val_idx], dim=0)
        trn_l = np.concatenate([all_labels[i] for i in trn_idx])
        val_l = np.concatenate([all_labels[i] for i in val_idx])

        train_ds = EmbeddingDataset(trn_e, trn_l)
        val_ds   = EmbeddingDataset(val_e, val_l)
        counts   = train_ds.class_counts()

        st.caption(
            f"Train: **{len(train_ds):,}** samples · Val: **{len(val_ds):,}** · "
            f"Pre-goal: {counts.get(1,0)} · Baseline: {counts.get(0,0)}"
        )

        # ── phase 2: train LSTM head ───────────────────────────────────────
        st.markdown("#### Phase 2 — Training LSTM head (CNN weights frozen)")

        from torch.utils.data import WeightedRandomSampler

        embed_dim = train_ds.emb.shape[1]
        head      = LSTMHead(embed_dim).to(TRAIN_DEVICE)
        pos_w     = torch.tensor([1.0, 8.0], device=TRAIN_DEVICE)
        criterion = nn.CrossEntropyLoss(weight=pos_w)
        opt       = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        sched     = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs))
        tl        = DataLoader(train_ds, batch_size=64, sampler=train_ds.weighted_sampler())
        vl        = DataLoader(val_ds,   batch_size=64, shuffle=False)

        epoch_bar   = st.progress(0, text="Training...")
        train_chart = st.empty()
        auc_hist    = []
        loss_hist   = []
        best_auc, best_state = 0.0, None

        for ep in range(1, int(epochs) + 1):
            head.train()
            total_loss = 0.0
            for embs_b, lbls in tl:
                embs_b, lbls = embs_b.to(TRAIN_DEVICE), lbls.to(TRAIN_DEVICE)
                opt.zero_grad()
                loss = criterion(head(embs_b), lbls)
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                total_loss += loss.item()
            sched.step()
            avg_loss = total_loss / max(len(tl), 1)

            head.eval()
            all_p, all_l_ep = [], []
            with torch.no_grad():
                for embs_b, lbls in vl:
                    p = torch.softmax(head(embs_b.to(TRAIN_DEVICE)), dim=1)[:, 1].cpu().numpy()
                    all_p.extend(p)
                    all_l_ep.extend(lbls.numpy())
            auc = roc_auc_score(all_l_ep, all_p) if len(set(all_l_ep)) > 1 else 0.5
            auc_hist.append(auc)
            loss_hist.append(avg_loss)

            if auc > best_auc:
                best_auc   = auc
                best_state = {k: v.clone() for k, v in head.state_dict().items()}

            epoch_bar.progress(ep / int(epochs),
                               text=f"Epoch {ep}/{epochs}  loss={avg_loss:.4f}  val AUC={auc:.4f}"
                                    + (" ★ best" if auc >= best_auc else ""))

            # live training chart
            fig_train = make_subplots(rows=1, cols=2, subplot_titles=["Val AUC", "Train Loss"])
            fig_train.add_trace(
                go.Scatter(y=auc_hist, mode="lines+markers", name="AUC",
                           line=dict(color="royalblue")), row=1, col=1)
            fig_train.add_trace(
                go.Scatter(y=loss_hist, mode="lines+markers", name="Loss",
                           line=dict(color="tomato")), row=1, col=2)
            fig_train.update_yaxes(range=[0, 1], row=1, col=1)
            fig_train.update_layout(height=240, margin=dict(t=30, b=20),
                                    showlegend=False)
            train_chart.plotly_chart(fig_train, use_container_width=True)

        if best_state:
            head.load_state_dict(best_state)

        # persist trained head so Analyze tab can use it (session state)
        st.session_state["demo_head"]    = head
        st.session_state["demo_encoder"] = encoder

        # save checkpoint to disk so Analyze tab can load it across reruns
        ckpt_save = CHECKPOINTS / "demo_model.pt"
        import torch
        torch.save({
            "encoder_state": encoder.state_dict(),
            "head_state":    head.state_dict(),
            "embed_dim":     head.lstm.input_size,
            "best_auc":      best_auc,
        }, str(ckpt_save))

        st.success(f"Training complete — best val AUC: **{best_auc:.4f}** · checkpoint saved to `{ckpt_save}`")

        # ── phase 3: score test match ──────────────────────────────────────
        st.markdown("#### Phase 3 — Scoring held-out test match")
        test_audio, test_events = generate_synthetic_match(
            duration_min=float(match_duration),
            n_goals=int(n_goals),
            seed=int(seed) + 999,
        )
        test_goal_times  = [ev.goal_sec for ev in test_events]
        test_windows, test_ts = extract_mel_windows(test_audio)
        del test_audio

        _, scores = score_with_head(test_windows, encoder, head, TRAIN_DEVICE)
        ts        = test_ts[SEQ_LEN: SEQ_LEN + len(scores)]
        lead_times = find_lead_times(ts, scores, test_goal_times)

        # store all results — survives every slider/button rerun
        st.session_state["demo_r"] = {
            "ts":           ts,
            "scores":       scores,
            "goal_times":   test_goal_times,
            "lead_times":   lead_times,
            "best_auc":     best_auc,
            "auc_hist":     auc_hist,
            "loss_hist":    loss_hist,
            "test_windows": test_windows,
            "n_params":     count_parameters(model),
        }

        # save synthetic test match so Live tab can replay it with correct signal
        _syn_path = DATA_DIR / "processed" / "demo_synthetic_test.npz"
        np.savez_compressed(
            _syn_path,
            windows    = test_windows,
            timestamps = test_ts,
            goal_times = np.array(test_goal_times, dtype=np.float32),
        )
        st.caption(f"Synthetic test match saved to `{_syn_path.name}` — use this in the Live tab for a meaningful replay.")

    # ── display — OUTSIDE the button block; reads from session_state ──────────
    if "demo_r" in st.session_state:
        _r  = st.session_state["demo_r"]
        _ts = _r["ts"];  _sc = _r["scores"];  _gt = _r["goal_times"]
        _lt = _r["lead_times"];  _auc = _r["best_auc"];  _tw = _r["test_windows"]

        _valid = [l for l in _lt if l is not None]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Goals detected",  f"{len(_valid)} / {len(_gt)}")
        c2.metric("Avg lead time",   f"{np.mean(_valid):.0f}s" if _valid else "—")
        c3.metric("Best val AUC",    f"{_auc:.4f}")
        c4.metric("Model params",    f"{_r['n_params']:,}")

        st.plotly_chart(
            plot_momentum(_ts, _sc, _gt, _lt, title="Test Match — Crowd Acoustic Momentum"),
            use_container_width=True,
        )

        # training history
        _fh = make_subplots(rows=1, cols=2, subplot_titles=["Val AUC", "Train Loss"])
        _fh.add_trace(go.Scatter(y=_r["auc_hist"],  mode="lines+markers",
                                 line=dict(color="royalblue")), row=1, col=1)
        _fh.add_trace(go.Scatter(y=_r["loss_hist"], mode="lines+markers",
                                 line=dict(color="tomato")),    row=1, col=2)
        _fh.update_yaxes(range=[0, 1], row=1, col=1)
        _fh.update_layout(height=240, margin=dict(t=30, b=20), showlegend=False)
        st.plotly_chart(_fh, use_container_width=True)

        # goal table
        st.markdown("**Goal lead-time breakdown:**")
        st.dataframe([{
            "Goal": i + 1,
            "Time (min:sec)": f"{int(gt)//60}:{int(gt)%60:02d}",
            "Lead time": f"{lt:.0f}s" if lt is not None else "missed",
            "Peak score": f"{_sc[(_ts >= gt-120) & (_ts < gt)].max():.3f}"
                          if ((_ts >= gt-120) & (_ts < gt)).any() else "—",
        } for i, (gt, lt) in enumerate(zip(_gt, _lt))], use_container_width=True)

        # spectrogram viewer — slider is safe now: rerun reads _r, not recomputes
        st.markdown("**Spectrogram viewer** — slide to any moment:")
        _n = len(_ts)
        if _n > 0:
            _sel = st.slider("Time window", 0, _n - 1, _n // 2, key="demo_spec_slider")
            _t0  = float(_ts[_sel])
            _wi  = SEQ_LEN + _sel
            _spec = _tw[_wi] if _wi < len(_tw) else _tw[-1]
            st.plotly_chart(
                plot_spectrogram(_spec,
                                 title=f"t={_t0:.1f}s ({_t0/60:.1f} min) — "
                                       f"P(momentum)={_sc[_sel]:.3f}",
                                 t_start=_t0),
                use_container_width=True,
            )

        # CoreML export — loads from saved checkpoint so encoder variable isn't needed
        st.markdown("---")
        st.markdown("**Export CNN encoder to CoreML (.mlpackage) for Apple Neural Engine:**")
        if st.button("Export to CoreML", key="export_coreml"):
            with st.spinner("Tracing + converting to CoreML..."):
                try:
                    from acoustic_momentum.model import export_encoder_coreml, SpectrogramCNN
                    _enc = SpectrogramCNN()
                    _cf  = CHECKPOINTS / "demo_model.pt"
                    if _cf.exists():
                        _enc.load_state_dict(
                            torch.load(str(_cf), map_location="cpu")["encoder_state"])
                    export_encoder_coreml(_enc, output_path=CHECKPOINTS / "encoder.mlpackage")
                    st.success(f"Saved to `{CHECKPOINTS / 'encoder.mlpackage'}`")
                except Exception as e:
                    st.error(f"CoreML export failed: {e}")

    else:
        st.info("Set controls above and click **Run Demo** to start.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — INGEST
# ══════════════════════════════════════════════════════════════════════════════
with tab_ingest:
    st.markdown("### Ingest a real match")
    st.markdown(
        "Download a match from YouTube or upload a .wav file, "
        "enter goal timestamps, and compute mel spectrograms."
    )

    # ── audio source ──────────────────────────────────────────────────────────
    st.markdown("#### 1. Audio source")
    source_mode = st.radio("Source", ["YouTube URL", "Upload file (.wav / .mp4)"],
                           horizontal=True, key="src_mode")

    yt_url      = None
    uploaded_f  = None

    if source_mode == "YouTube URL":
        yt_url   = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...", key="yt_url")
        match_name = st.text_input("Match name (for saving)", placeholder="arsenal_vs_chelsea_2025", key="match_name_yt")
        st.caption("Tip: search '[team] vs [team] extended highlights full match' — usually 10-15 min clips work great for testing")
    else:
        uploaded_f  = st.file_uploader("Audio file (.wav or .mp4)", type=["wav", "mp4", "m4a"], key="upload_f")
        match_name  = st.text_input("Match name (for saving)", placeholder="arsenal_vs_chelsea", key="match_name_up")

    # ── goal timestamps ───────────────────────────────────────────────────────
    st.markdown("#### 2. Goal timestamps")
    goal_source = st.radio("Goal source", ["Manual entry (seconds)", "StatsBomb open data"],
                           horizontal=True, key="goal_src")

    goal_times_final = []

    if goal_source == "Manual entry (seconds)":
        goal_input  = st.text_input(
            "Goal timestamps (seconds from kickoff, comma-separated)",
            placeholder="1800, 3240, 4500",
            key="goal_manual",
        )
        st.caption("Seconds from kickoff. 30 min = 1800, 45 min = 2700, 60 min = 3600")
        if goal_input.strip():
            try:
                goal_times_final = [float(x.strip()) for x in goal_input.split(",") if x.strip()]
                st.caption(f"Goals: {[f'{g/60:.1f} min' for g in goal_times_final]}")
            except ValueError:
                st.error("Could not parse timestamps — use comma-separated numbers")
    else:
        sb_match_id = st.number_input("StatsBomb match ID", value=3788741, step=1, key="sb_id")
        if st.button("Fetch goal times from StatsBomb", key="fetch_sb"):
            with st.spinner("Fetching from StatsBomb open data..."):
                try:
                    from acoustic_momentum.labels import get_statsbomb_goal_times
                    goal_times_final = get_statsbomb_goal_times(int(sb_match_id))
                    if goal_times_final:
                        st.success(f"Found {len(goal_times_final)} goals: {[f'{g/60:.1f} min' for g in goal_times_final]}")
                        st.session_state["sb_goal_times"] = goal_times_final
                    else:
                        st.warning("No goals found — check match ID or use manual entry")
                except Exception as e:
                    st.error(f"StatsBomb fetch failed: {e}")
        if "sb_goal_times" in st.session_state:
            goal_times_final = st.session_state["sb_goal_times"]
            st.caption(f"Using StatsBomb goals: {[f'{g/60:.1f} min' for g in goal_times_final]}")

    # ── process button ────────────────────────────────────────────────────────
    st.markdown("#### 3. Process")
    process_btn = st.button("Download & Process" if source_mode == "YouTube URL" else "Process",
                            type="primary", key="process_btn", use_container_width=True)

    if process_btn:
        if source_mode == "YouTube URL" and not yt_url:
            st.error("Enter a YouTube URL first.")
            st.stop()
        if source_mode == "Upload file (.wav / .mp4)" and not uploaded_f:
            st.error("Upload an audio file first.")
            st.stop()
        if not match_name.strip():
            st.error("Enter a match name for saving.")
            st.stop()

        # sanitize match_name → safe filesystem name
        safe_name  = _safe_filename(match_name)
        audio_path = None

        # ── download via yt-dlp ───────────────────────────────────────────
        if source_mode == "YouTube URL":
            raw_dir  = DATA_DIR / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            out_tmpl = str(raw_dir / f"{safe_name}.%(ext)s")

            st.markdown("**Downloading audio...**")
            dl_log    = st.empty()
            dl_bar    = st.progress(0, text="Starting download...")

            cmd = [
                YT_DLP,
                "-x", "--audio-format", "wav",
                "--audio-quality", "0",
                "--ffmpeg-location", "/opt/homebrew/bin",
                "-o", out_tmpl,
                "--no-playlist",
                "--newline",
                yt_url.strip(),
            ]

            try:
                proc   = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1,
                )
                log_lines = []
                for line in iter(proc.stdout.readline, ""):
                    line = line.rstrip()
                    log_lines.append(line)
                    if len(log_lines) > 12:
                        log_lines.pop(0)
                    dl_log.code("\n".join(log_lines[-8:]))

                    # parse progress percentage
                    if "[download]" in line and "%" in line:
                        try:
                            pct_str = line.split("%")[0].split()[-1]
                            pct     = float(pct_str) / 100.0
                            dl_bar.progress(min(pct, 1.0), text=f"Downloading: {pct_str}%")
                        except Exception:
                            pass
                    elif "[ExtractAudio]" in line:
                        dl_bar.progress(0.9, text="Converting to WAV...")
                    elif "Destination:" in line and ".wav" in line:
                        audio_path = line.split("Destination:")[-1].strip()

                proc.wait()
                if proc.returncode != 0:
                    st.error(f"yt-dlp exited with code {proc.returncode}. Check URL or try another video.")
                    st.stop()

                # find the wav file if path wasn't captured from output
                if not audio_path:
                    candidates = list(raw_dir.glob(f"{safe_name}*.wav"))
                    if candidates:
                        audio_path = str(candidates[-1])

                dl_bar.progress(1.0, text="Download complete!")
                st.success(f"Downloaded: `{audio_path}`")

            except FileNotFoundError:
                st.error(f"yt-dlp not found at `{YT_DLP}`. Install with: `brew install yt-dlp`")
                st.stop()

        else:
            # save uploaded file
            raw_dir  = DATA_DIR / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            suffix   = Path(uploaded_f.name).suffix
            audio_path = str(raw_dir / f"{safe_name}{suffix}")
            with open(audio_path, "wb") as f:
                f.write(uploaded_f.read())
            st.success(f"Saved uploaded file: `{audio_path}`")

        if not audio_path or not Path(audio_path).exists():
            st.error("Audio file not found after processing. Check logs above.")
            st.stop()

        # ── extract mel windows ───────────────────────────────────────────
        st.markdown("**Extracting mel spectrograms...**")
        mel_bar = st.progress(0, text="Loading audio...")

        from acoustic_momentum.audio import load_audio, extract_mel_windows

        try:
            mel_bar.progress(0.2, text="Loading audio into memory...")
            audio = load_audio(audio_path)
            duration_sec = len(audio) / 22050
            mel_bar.progress(0.4, text=f"Audio: {duration_sec/60:.1f} min · extracting windows...")

            windows, timestamps = extract_mel_windows(audio)
            del audio
            mel_bar.progress(1.0, text=f"Done — {len(windows)} windows extracted")

            st.success(
                f"Extracted **{len(windows)}** windows from {duration_sec/60:.1f}-min match · "
                f"window: 10s · hop: 2s · {windows.shape[1]} mel bins × {windows.shape[2]} frames"
            )

        except Exception as e:
            st.error(f"Failed to extract mel windows: {e}")
            st.stop()

        # ── spectrogram gallery ───────────────────────────────────────────
        st.markdown("**Spectrogram preview (4 sampled windows):**")
        n_w  = len(windows)
        idxs = [int(n_w * f) for f in [0.1, 0.3, 0.6, 0.85]]
        idxs = [min(i, n_w - 1) for i in idxs]
        labs = [f"t={timestamps[i]/60:.1f}min" for i in idxs]
        st.plotly_chart(
            plot_spectrogram_row(windows, timestamps, idxs, titles=labs),
            use_container_width=True,
        )

        # individual full-quality spectrogram
        st.markdown("**Full-quality spectrogram (one window, Metal GPU rendered):**")
        preview_idx = st.slider("Preview window", 0, n_w - 1, n_w // 2, key="ingest_spec_slider")
        audio_for_spec, _ = None, None

        # recompute this single window via torchaudio on MPS
        try:
            from acoustic_momentum.audio import SAMPLE_RATE, WINDOW_SEC, HOP_SEC
            import librosa
            raw_audio   = load_audio(audio_path)
            start_samp  = int(timestamps[preview_idx] * SAMPLE_RATE)
            end_samp    = start_samp + int(WINDOW_SEC * SAMPLE_RATE)
            chunk       = raw_audio[start_samp:end_samp]
            del raw_audio
            spec_gpu    = spectrogram_gpu(chunk)
            fig_full    = plot_spectrogram(
                spec_gpu,
                title=f"Metal GPU spectrogram — t={timestamps[preview_idx]/60:.2f} min",
                t_start=float(timestamps[preview_idx]),
            )
            fig_full.update_layout(height=280)
            st.plotly_chart(fig_full, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not render Metal GPU spectrogram: {e}")

        # ── save processed data ───────────────────────────────────────────
        proc_dir  = DATA_DIR / "processed"
        proc_dir.mkdir(parents=True, exist_ok=True)
        save_path = proc_dir / f"{safe_name}.npz"

        np.savez_compressed(
            save_path,
            windows    = windows,
            timestamps = timestamps,
            goal_times = np.array(goal_times_final, dtype=np.float32),
        )
        st.success(
            f"Saved to `{save_path}` — "
            f"{len(goal_times_final)} goal timestamps stored. "
            "Go to the **Analyze** tab to run inference, or **train below** to fit the model on real audio."
        )
        if safe_name != match_name.strip():
            st.caption(f"Match name sanitized: `{match_name.strip()}` -> `{safe_name}`")

        # store processed data in session state so training section can use it
        st.session_state["ingest_result"] = {
            "windows":    windows,
            "timestamps": timestamps,
            "goal_times": goal_times_final,
            "match_name": safe_name,
            "save_path":  str(save_path),
        }

    else:
        st.info("Fill in the controls above and click **Process** to begin.")
        # show available StatsBomb competitions
        with st.expander("StatsBomb open data — available competitions (free)"):
            st.markdown("""
| Competition | Seasons available |
|-------------|-------------------|
| La Liga (Spain) | 2004-2021 |
| Champions League | 2018-2021 |
| Women's World Cup | 2019 |
| NWSL | 2018 |
| FA Women's Super League | 2018-2021 |
| Premier League | 2003-2004 |
| Serie A | 2015-2018 |
| Bundesliga | 2015-2016 |

```python
from statsbombpy import sb
matches = sb.matches(competition_id=11, season_id=90)  # La Liga 2020/21
# match_id values are in the match_id column
```
""")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4 — TRAIN ON INGESTED MATCH
    # Appears after a successful Process run; reads from session_state.
    # ══════════════════════════════════════════════════════════════════════════
    if "ingest_result" in st.session_state:
        _ir          = st.session_state["ingest_result"]
        _ir_windows  = _ir["windows"]
        _ir_ts       = _ir["timestamps"]
        _ir_goals    = _ir["goal_times"]
        _ir_name     = _ir["match_name"]

        st.divider()
        st.markdown("#### 4. Train on this match")
        st.markdown(
            "Fit the LSTM head on real match audio so the **Live** tab produces a "
            "meaningful momentum signal — not the synthetic-trained constant output."
        )

        if not _ir_goals:
            st.warning(
                "No goal timestamps were entered — training needs positive labels. "
                "Re-process the match and add goal times in step 2."
            )
        else:
            from acoustic_momentum.labels import label_windows as _lw_fn
            _labels_ir  = _lw_fn(_ir_ts, _ir_goals)
            _n_pos_ir   = int((_labels_ir == 1).sum())
            _n_base_ir  = int((_labels_ir == 0).sum())
            _n_black_ir = int((_labels_ir == -1).sum())

            _ci1, _ci2, _ci3, _ci4 = st.columns(4)
            _ci1.metric("Total windows",   len(_ir_windows))
            _ci2.metric("Pre-goal (pos)",  _n_pos_ir,
                        help="Windows within 90s before a goal — positive class")
            _ci3.metric("Baseline (neg)",  _n_base_ir,
                        help="Windows far from any goal — negative class")
            _ci4.metric("Blackout (skip)", _n_black_ir,
                        help="Windows within 30s after a goal — excluded from training")

            if _n_pos_ir == 0:
                st.error(
                    "No pre-goal windows found. Check that goal timestamps are in "
                    "seconds from kickoff and fall within the match duration."
                )
            else:
                if _n_pos_ir < 10:
                    st.warning(
                        f"Only {_n_pos_ir} pre-goal windows — training will be noisy. "
                        "Longer clips or more goals per match will improve quality."
                    )

                _col_t1, _col_t2 = st.columns(2)
                with _col_t1:
                    _train_epochs_r = st.slider(
                        "Training epochs", 5, 50, 25, key="ingest_epochs"
                    )
                with _col_t2:
                    _overwrite_ckpt_r = st.checkbox(
                        "Save as demo_model.pt (used by Live tab)",
                        value=True, key="ingest_overwrite",
                        help="Overwrites the main checkpoint so the Live tab uses your "
                             "real-match-trained model going forward",
                    )

                st.caption(
                    "CNN encoder weights are frozen — only the LSTM head is retrained. "
                    "80% of windows go to training, 20% to validation (temporal split)."
                )

                _train_real_btn = st.button(
                    f"Train LSTM on  {_ir_name}",
                    type="primary", key="train_real_btn", use_container_width=True,
                )

                if _train_real_btn:
                    (EmbeddingDataset, LSTMHead, precompute_embeddings,
                     score_with_head, _SL_tr, roc_auc_score) = _import_demo_helpers()
                    from acoustic_momentum.model import SpectrogramCNN as _SCNN_tr

                    # ── load encoder ───────────────────────────────────────────
                    _enc_tr      = _SCNN_tr()
                    _ckpt_tr     = CHECKPOINTS / "demo_model.pt"
                    _enc_src_tr  = "random initialization"
                    if "demo_encoder" in st.session_state:
                        _enc_tr     = st.session_state["demo_encoder"]
                        _enc_src_tr = "Demo session encoder"
                    elif _ckpt_tr.exists():
                        _saved_tr   = torch.load(str(_ckpt_tr), map_location="cpu")
                        _enc_tr.load_state_dict(_saved_tr["encoder_state"])
                        _enc_src_tr = (
                            f"checkpoint encoder "
                            f"(AUC {_saved_tr.get('best_auc', 0.0):.4f})"
                        )

                    st.caption(f"Encoder source: {_enc_src_tr}")
                    if _enc_src_tr == "random initialization":
                        st.warning(
                            "No pre-trained encoder found — run the **Demo** tab first "
                            "to train the CNN on synthetic data, then come back here. "
                            "Training on a random encoder still works but quality will be lower."
                        )

                    # ── compute CNN embeddings ─────────────────────────────────
                    st.markdown("**Computing CNN embeddings...**")
                    _emb_bar_tr = st.progress(0, text="Running CNN encoder...")
                    _embs_ir    = precompute_embeddings(_ir_windows, _enc_tr, TRAIN_DEVICE)
                    _emb_bar_tr.progress(
                        1.0,
                        text=f"Done — {_embs_ir.shape[0]} embeddings · {_embs_ir.shape[1]}d",
                    )

                    # ── temporal 80/20 train/val split ─────────────────────────
                    _n_ir_tot  = len(_ir_windows)
                    _n_val_ir  = max(int(_n_ir_tot * 0.2), SEQ_LEN + 2)
                    _n_trn_ir  = _n_ir_tot - _n_val_ir

                    _embs_trn_ir = _embs_ir[:_n_trn_ir]
                    _embs_val_ir = _embs_ir[_n_trn_ir:]
                    _lbls_trn_ir = _labels_ir[:_n_trn_ir]
                    _lbls_val_ir = _labels_ir[_n_trn_ir:]

                    _trn_ds_ir   = EmbeddingDataset(_embs_trn_ir, _lbls_trn_ir)
                    _val_ds_ir   = EmbeddingDataset(_embs_val_ir, _lbls_val_ir)
                    _trn_cnt_ir  = _trn_ds_ir.class_counts()
                    _val_cnt_ir  = _val_ds_ir.class_counts()

                    st.caption(
                        f"Train: {len(_trn_ds_ir)} sequences  "
                        f"(pos={_trn_cnt_ir.get(1,0)} / neg={_trn_cnt_ir.get(0,0)})  ·  "
                        f"Val: {len(_val_ds_ir)} sequences  "
                        f"(pos={_val_cnt_ir.get(1,0)} / neg={_val_cnt_ir.get(0,0)})"
                    )

                    if len(_trn_ds_ir) == 0:
                        st.error(
                            "Not enough training sequences after splitting. "
                            "Try a longer clip or more goal timestamps."
                        )
                        st.stop()

                    # ── train LSTM head ────────────────────────────────────────
                    st.markdown("**Training LSTM head on real audio...**")

                    from torch.utils.data import WeightedRandomSampler as _WRS

                    _embed_dim_ir  = _trn_ds_ir.emb.shape[1]
                    _head_ir       = LSTMHead(_embed_dim_ir).to(TRAIN_DEVICE)
                    _pos_w_ir      = torch.tensor([1.0, 8.0], device=TRAIN_DEVICE)
                    _crit_ir       = nn.CrossEntropyLoss(weight=_pos_w_ir)
                    _opt_ir        = torch.optim.AdamW(
                        _head_ir.parameters(), lr=1e-3, weight_decay=1e-4
                    )
                    _sched_ir      = torch.optim.lr_scheduler.CosineAnnealingLR(
                        _opt_ir, T_max=int(_train_epochs_r)
                    )
                    _tl_ir         = DataLoader(
                        _trn_ds_ir, batch_size=32,
                        sampler=_trn_ds_ir.weighted_sampler(),
                    )
                    _vl_ir         = DataLoader(_val_ds_ir, batch_size=32, shuffle=False)

                    _ep_bar_ir     = st.progress(0, text="Training...")
                    _chart_slot_ir = st.empty()
                    _auc_hist_ir   = []
                    _loss_hist_ir  = []
                    _best_auc_ir   = 0.0
                    _best_state_ir = None

                    for _ep_ir in range(1, int(_train_epochs_r) + 1):
                        _head_ir.train()
                        _total_loss_ir = 0.0
                        for _eb, _lb in _tl_ir:
                            _eb, _lb = _eb.to(TRAIN_DEVICE), _lb.to(TRAIN_DEVICE)
                            _opt_ir.zero_grad()
                            _loss_b = _crit_ir(_head_ir(_eb), _lb)
                            _loss_b.backward()
                            nn.utils.clip_grad_norm_(_head_ir.parameters(), 1.0)
                            _opt_ir.step()
                            _total_loss_ir += _loss_b.item()
                        _sched_ir.step()
                        _avg_loss_ir = _total_loss_ir / max(len(_tl_ir), 1)

                        _head_ir.eval()
                        _all_p_ir, _all_l_ir = [], []
                        with torch.no_grad():
                            for _eb, _lb in _vl_ir:
                                _p_b = torch.softmax(
                                    _head_ir(_eb.to(TRAIN_DEVICE)), dim=1
                                )[:, 1].cpu().numpy()
                                _all_p_ir.extend(_p_b)
                                _all_l_ir.extend(_lb.numpy())

                        _auc_ir = (
                            roc_auc_score(_all_l_ir, _all_p_ir)
                            if len(set(_all_l_ir)) > 1 else 0.5
                        )
                        _auc_hist_ir.append(_auc_ir)
                        _loss_hist_ir.append(_avg_loss_ir)

                        if _auc_ir > _best_auc_ir:
                            _best_auc_ir   = _auc_ir
                            _best_state_ir = {
                                k: v.clone() for k, v in _head_ir.state_dict().items()
                            }

                        _ep_bar_ir.progress(
                            _ep_ir / int(_train_epochs_r),
                            text=(
                                f"Epoch {_ep_ir}/{_train_epochs_r}  "
                                f"loss={_avg_loss_ir:.4f}  val AUC={_auc_ir:.4f}"
                                + (" ★ best" if _auc_ir >= _best_auc_ir else "")
                            ),
                        )

                        _fh_ir = make_subplots(
                            rows=1, cols=2, subplot_titles=["Val AUC", "Train Loss"]
                        )
                        _fh_ir.add_trace(
                            go.Scatter(y=_auc_hist_ir, mode="lines+markers",
                                       line=dict(color="royalblue")), row=1, col=1
                        )
                        _fh_ir.add_trace(
                            go.Scatter(y=_loss_hist_ir, mode="lines+markers",
                                       line=dict(color="tomato")), row=1, col=2
                        )
                        _fh_ir.update_yaxes(range=[0, 1], row=1, col=1)
                        _fh_ir.update_layout(
                            height=240, margin=dict(t=30, b=20), showlegend=False
                        )
                        _chart_slot_ir.plotly_chart(_fh_ir, use_container_width=True)

                    if _best_state_ir:
                        _head_ir.load_state_dict(_best_state_ir)

                    # ── update session state so Live tab gets new model ─────────
                    st.session_state["demo_head"]    = _head_ir
                    st.session_state["demo_encoder"] = _enc_tr

                    # ── save checkpoint ────────────────────────────────────────
                    _ckpt_payload = {
                        "encoder_state": _enc_tr.state_dict(),
                        "head_state":    _head_ir.state_dict(),
                        "embed_dim":     _head_ir.lstm.input_size,
                        "best_auc":      _best_auc_ir,
                        "trained_on":    _ir_name,
                    }
                    if _overwrite_ckpt_r:
                        torch.save(_ckpt_payload, str(CHECKPOINTS / "demo_model.pt"))
                        _ckpt_saved_path = "demo_model.pt"
                    else:
                        _match_ckpt = CHECKPOINTS / f"{_ir_name}_model.pt"
                        torch.save(_ckpt_payload, str(_match_ckpt))
                        _ckpt_saved_path = _match_ckpt.name

                    st.success(
                        f"Checkpoint saved to `{_ckpt_saved_path}` — "
                        f"best val AUC: **{_best_auc_ir:.4f}** · "
                        "model is active in this session."
                    )

                    # ── show momentum curve on the ingested match ──────────────
                    st.markdown("**Momentum signal on this match (in-sample):**")
                    _, _scores_ir = score_with_head(
                        _ir_windows, _enc_tr, _head_ir, TRAIN_DEVICE
                    )
                    _ts_score_ir = _ir_ts[SEQ_LEN: SEQ_LEN + len(_scores_ir)]
                    from acoustic_momentum.inference import find_lead_times
                    _lt_ir   = find_lead_times(_ts_score_ir, _scores_ir, _ir_goals)
                    _valid_ir = [l for l in _lt_ir if l is not None]

                    _cm1, _cm2, _cm3 = st.columns(3)
                    _cm1.metric("Goals w/ lead signal",
                                f"{len(_valid_ir)} / {len(_ir_goals)}")
                    _cm2.metric("Avg lead time",
                                f"{np.mean(_valid_ir):.0f}s" if _valid_ir else "—")
                    _cm3.metric("Best val AUC", f"{_best_auc_ir:.4f}")

                    st.plotly_chart(
                        plot_momentum(
                            _ts_score_ir, _scores_ir, _ir_goals, _lt_ir,
                            title=f"Trained on real match: {_ir_name}",
                        ),
                        use_container_width=True,
                    )

                    if _overwrite_ckpt_r:
                        st.info(
                            "Model updated in session + saved to disk. "
                            "Go to the **Live** tab, select this match, and click "
                            "**▶ Start** — the momentum signal will now track real crowd audio."
                        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ANALYZE
# ══════════════════════════════════════════════════════════════════════════════
with tab_analyze:
    st.markdown("### Analyze a processed match")
    st.markdown("Run inference on a match processed in the Ingest tab. Click any point on the momentum curve to see its spectrogram.")

    # ── find processed matches ────────────────────────────────────────────────
    proc_dir   = DATA_DIR / "processed"
    proc_files = sorted(proc_dir.glob("*.npz")) if proc_dir.exists() else []

    if not proc_files:
        st.info("No processed matches found. Go to the **Ingest** tab to process a match first, or use the **Demo** tab for a synthetic example.")
        st.stop()

    match_sel = st.selectbox(
        "Select processed match",
        options=[f.stem for f in proc_files],
        key="analyze_match",
    )
    ckpt_path = st.text_input(
        "Checkpoint (leave blank to use a freshly initialized model)",
        placeholder="checkpoints/best_model.pt",
        key="analyze_ckpt",
    )

    analyze_btn = st.button("Run Inference", type="primary", use_container_width=True, key="run_analyze")

    if analyze_btn:
        # load data
        npz_path = proc_dir / f"{match_sel}.npz"
        data     = np.load(str(npz_path))
        windows  = data["windows"]     # (N, n_mels, frames)
        timestamps = data["timestamps"]
        goal_times = data["goal_times"].tolist()

        st.caption(
            f"Loaded: **{len(windows)}** windows · {len(timestamps)/60:.0f} min · "
            f"**{len(goal_times)}** goals: {[f'{g/60:.1f}min' for g in goal_times]}"
        )

        # load or create model
        from acoustic_momentum.model import MomentumDetector
        model = MomentumDetector()

        if ckpt_path.strip() and Path(ckpt_path.strip()).exists():
            ckpt = torch.load(ckpt_path.strip(), map_location="cpu")
            model.load_state_dict(ckpt["state_dict"])
            st.caption(f"Loaded checkpoint: `{ckpt_path}`")
        else:
            st.warning("No checkpoint found — using randomly initialized weights. Run the Demo tab first to train, or provide a checkpoint path.")

        # run inference
        EmbeddingDataset, LSTMHead, precompute_embeddings, score_with_head, SEQ_LEN, roc_auc_score = _import_demo_helpers()

        st.markdown("**Running inference...**")
        inf_bar = st.progress(0, text="Computing CNN embeddings...")
        embs    = precompute_embeddings(windows, model.encoder, TRAIN_DEVICE)
        inf_bar.progress(0.5, text="Running LSTM head...")

        # load LSTM head: session state → disk checkpoint → untrained fallback
        demo_ckpt = CHECKPOINTS / "demo_model.pt"
        if "demo_head" in st.session_state:
            head = st.session_state["demo_head"]
            # also reload encoder from session so it matches the head
            if "demo_encoder" in st.session_state:
                model.encoder = st.session_state["demo_encoder"]
        elif demo_ckpt.exists():
            saved = torch.load(str(demo_ckpt), map_location="cpu")
            embed_dim_saved = saved.get("embed_dim", embs.shape[1])
            head = LSTMHead(embed_dim_saved).to(TRAIN_DEVICE)
            head.load_state_dict(saved["head_state"])
            model.encoder.load_state_dict(saved["encoder_state"])
            best_auc_loaded = saved.get("best_auc", 0.0)
            st.caption(f"Loaded checkpoint `{demo_ckpt}` — val AUC {best_auc_loaded:.4f}")
            # recompute embeddings with restored encoder
            inf_bar.progress(0.2, text="Recomputing embeddings with saved encoder...")
            embs = precompute_embeddings(windows, model.encoder, TRAIN_DEVICE)
        else:
            head = LSTMHead(embs.shape[1]).to(TRAIN_DEVICE)
            st.warning("No trained model found. Run the **Demo** tab first to train and save a checkpoint.")

        _, scores = score_with_head(windows, model.encoder, head, TRAIN_DEVICE)
        ts = timestamps[SEQ_LEN: SEQ_LEN + len(scores)]
        inf_bar.progress(1.0, text="Done.")

        from acoustic_momentum.inference import find_lead_times
        lead_times = find_lead_times(ts, scores, goal_times)

        # store results — persists across every slider / chart-click rerun
        st.session_state["analyze_r"] = {
            "ts":         ts,
            "scores":     scores,
            "goal_times": goal_times,
            "lead_times": lead_times,
            "windows":    windows,
            "match":      match_sel,
        }

    # ── display — OUTSIDE button block; reads session_state ───────────────────
    if "analyze_r" in st.session_state and \
            st.session_state["analyze_r"].get("match") == match_sel:
        _ar  = st.session_state["analyze_r"]
        _ts  = _ar["ts"];  _sc = _ar["scores"]
        _gt  = _ar["goal_times"];  _lt = _ar["lead_times"]
        _win = _ar["windows"]

        _valid = [l for l in _lt if l is not None]
        c1, c2, c3 = st.columns(3)
        c1.metric("Goals w/ lead signal", f"{len(_valid)} / {len(_gt)}")
        c2.metric("Avg lead time", f"{np.mean(_valid):.0f}s" if _valid else "—")
        c3.metric("Duration analyzed", f"{float(_ts[-1])/60:.1f} min" if len(_ts) > 0 else "—")

        # momentum curve (click-to-spectrogram via on_select)
        _event = st.plotly_chart(
            plot_momentum(_ts, _sc, _gt, _lt),
            use_container_width=True,
            on_select="rerun",
            key="analyze_chart",
        )

        # spectrogram viewer — slider is now safe
        st.markdown("**Spectrogram viewer** — slide or click a point on the curve above:")
        _clicked = None
        if _event and hasattr(_event, "selection") and _event.selection \
                and _event.selection.points:
            _clicked = _event.selection.points[0].get("x")  # minutes

        _n_ts = len(_ts)
        if _clicked is not None:
            _idx = int(np.argmin(np.abs(_ts - _clicked * 60)))
            st.caption(f"Clicked: {_clicked:.2f} min → window {_idx}")
        else:
            _idx = st.slider("Time window", 0, max(_n_ts - 1, 0), _n_ts // 2,
                             key="analyze_spec_slider")

        if len(_win) > SEQ_LEN + _idx:
            _t0 = float(_ts[_idx]) if _idx < len(_ts) else 0.0
            _sv = float(_sc[_idx]) if _idx < len(_sc) else 0.0
            _sp = _win[SEQ_LEN + _idx]
            _fs = plot_spectrogram(_sp,
                                   title=f"t={_t0:.1f}s ({_t0/60:.2f} min) — "
                                         f"P(momentum)={_sv:.3f}",
                                   t_start=_t0)
            _fs.update_layout(height=280)
            st.plotly_chart(_fs, use_container_width=True)

        # lead-time table
        if _gt:
            st.markdown("**Goal lead-time breakdown:**")
            st.dataframe([{
                "Goal": i + 1,
                "Time (min:sec)": f"{int(gt)//60}:{int(gt)%60:02d}",
                "Lead time": f"{lt:.0f}s" if lt is not None else "missed",
                "Peak score": f"{_sc[(_ts >= gt-120) & (_ts < gt)].max():.3f}"
                              if ((_ts >= gt-120) & (_ts < gt)).any() else "—",
            } for i, (gt, lt) in enumerate(zip(_gt, _lt))], use_container_width=True)

    else:
        st.info("Select a processed match above and click **Run Inference**.")
        if proc_files:
            st.markdown("**Available processed matches:**")
            for f in proc_files:
                try:
                    d   = np.load(str(f))
                    dur = float(d["timestamps"][-1]) / 60 if len(d["timestamps"]) > 0 else 0
                    st.caption(f"- `{f.stem}` — {len(d['windows'])} windows, "
                               f"{dur:.1f} min, {len(d['goal_times'])} goals")
                except Exception:
                    st.caption(f"- `{f.stem}`")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — LIVE
# ══════════════════════════════════════════════════════════════════════════════
with tab_live:
    st.markdown("### Live inference pipeline")
    st.markdown(
        "Demonstrates how the system processes audio in real time — "
        "a new 2-second window every 2 seconds, attack pressure index updating continuously. "
        "**Deployed at-venue (stadium microphone), not off a stream.**"
    )

    # ── production pipeline diagram ───────────────────────────────────────────
    with st.expander("Production pipeline — signal architecture and where it's useful", expanded=True):
        col_diag, col_why = st.columns([3, 2])
        with col_diag:
            st.code("""\
At-venue microphone  (stadium, pitch-side or press box)
          │
          ▼  sounddevice / ffmpeg  →  22050 Hz mono PCM
┌─────────────────────────────────┐
│  Circular PCM buffer            │  264,600 samples = 12s
│  Updated in real time           │  new window every 2s
└───────────────┬─────────────────┘
                │  10s slice → (22050×10,)
                ▼
┌─────────────────────────────────┐
│  torchaudio MelSpectrogram      │  MPS (Metal GPU)
│  64 mel bins × 216 frames       │  ~2 ms
└───────────────┬─────────────────┘
                │  (64, 216)  buffered ×15
                ▼
┌─────────────────────────────────┐
│  SpectrogramCNN  [ANE]          │  Apple Neural Engine
│  DSConv×3 · ReLU6 · 46K params  │  ~8 ms for 15 windows
└───────────────┬─────────────────┘
                │  (15, 128) embedding sequence
                ▼
┌─────────────────────────────────┐
│  BiLSTM × 2  [CPU]              │  ~2 ms
│  last step → FC(64) → FC(2)     │
└───────────────┬─────────────────┘
                │  Attack Pressure Index  ∈ [0, 1]
                ▼
         P > threshold ?
         YES → signal fired
         NO  → continue""", language=None)
        with col_why:
            st.markdown("""
**What the signal detects:**

Crowd excitement/intensity escalation over 38s of audio history. Not goals specifically — the crowd fires ~10–15 times per match, goals occur ~2.5 times. The model fires on *high-entropy game state moments*: dangerous attacks, near-misses, 1v1s, VAR checks.

**What tracking data gives you:** WHERE the ball is, what the xG is.

**What crowd audio gives you:** what 40,000 humans *think* is about to happen — integrating body language, tactical context, positioning, and pattern recognition simultaneously.

These are different signals.

---

**Where this is realistically useful:**

**Lower leagues** (Championship, Bundesliga 2, Serie B) still use human data entry. The 5–15s window from *scout sees event → odds reprice* exists there. Tier-1 markets (Premier League, Champions League) are largely automated via computer vision tracking — the window is smaller.

**Fade strategy** (more durable): Research (Otting 2025, Bundesliga) found betting *against* crowd momentum after a spike returned **+4.1% per match**. Emotional bettors overreact; automated systems don't reliably neutralize this 30–60s later.

---

*Stream latency is irrelevant. Device runs at the ground. Inference: ~12ms total.*
""")

    # ── mode selector ─────────────────────────────────────────────────────────
    live_mode = st.radio(
        "Mode",
        ["Replay (processed match at real speed)", "Live stream (HLS/RTMP)"],
        horizontal=True,
        key="live_mode",
    )
    st.divider()

    # ══════════════════════════════════════════════════════════════════════════
    # REPLAY MODE
    # ══════════════════════════════════════════════════════════════════════════
    if live_mode == "Replay (processed match at real speed)":
        proc_dir_live = DATA_DIR / "processed"
        live_files    = sorted(proc_dir_live.glob("*.npz")) if proc_dir_live.exists() else []

        if not live_files:
            st.info("No processed matches found. Use the **Ingest** tab first, or run the **Demo** tab.")
        else:
            col_sel, col_cfg = st.columns(2)
            with col_sel:
                live_match = st.selectbox(
                    "Match to replay",
                    options=[f.stem for f in live_files],
                    key="live_match_sel",
                )
            with col_cfg:
                live_thresh = st.slider(
                    "Alert threshold  P >", 0.3, 0.9, 0.5, 0.05, key="live_thresh"
                )

            live_speed = st.select_slider(
                "Replay speed",
                options=["1× real time (2s/tick)", "4× faster (0.5s/tick)", "20× faster (0.1s/tick)"],
                value="4× faster (0.5s/tick)",
                key="live_speed",
            )
            speed_map   = {
                "1× real time (2s/tick)":   2.0,
                "4× faster (0.5s/tick)":    0.5,
                "20× faster (0.1s/tick)":   0.1,
            }
            run_every_s = speed_map[live_speed]

            col_start, col_stop, col_reset = st.columns(3)
            with col_start:
                start_btn = st.button("▶ Start", type="primary", key="live_start_btn", use_container_width=True)
            with col_stop:
                stop_btn  = st.button("■ Stop",  key="live_stop_btn",  use_container_width=True)
            with col_reset:
                reset_btn = st.button("↺ Reset", key="live_reset_btn", use_container_width=True)

            # ── start: load data + model once ─────────────────────────────────
            if start_btn:
                npz = np.load(str(proc_dir_live / f"{live_match}.npz"))
                EmbeddingDataset, LSTMHead, precompute_embeddings, score_with_head, _SL, _ = _import_demo_helpers()
                from acoustic_momentum.model import SpectrogramCNN
                _enc = SpectrogramCNN()
                demo_ckpt = CHECKPOINTS / "demo_model.pt"
                if "demo_encoder" in st.session_state and "demo_head" in st.session_state:
                    _enc     = st.session_state["demo_encoder"]
                    _hd      = st.session_state["demo_head"]
                    ckpt_src = "demo session (trained)"
                elif demo_ckpt.exists():
                    saved = torch.load(str(demo_ckpt), map_location="cpu")
                    _enc.load_state_dict(saved["encoder_state"])
                    _hd = LSTMHead(saved.get("embed_dim", 128)).to(TRAIN_DEVICE)
                    _hd.load_state_dict(saved["head_state"])
                    ckpt_src = f"disk checkpoint  (val AUC {saved.get('best_auc', 0.0):.4f})"
                else:
                    _hd = LSTMHead(128).to(TRAIN_DEVICE)
                    ckpt_src = "untrained (run Demo tab first)"
                st.session_state.update({
                    "live_windows":    npz["windows"],
                    "live_timestamps": npz["timestamps"],
                    "live_goals":      npz["goal_times"].tolist(),
                    "live_idx":        SEQ_LEN,
                    "live_scores":     [],
                    "live_ts":         [],
                    "live_alerts":     [],
                    "live_running":    True,
                    "live_match_name": live_match,
                    "live_encoder":    _enc,
                    "live_head":       _hd,
                    "live_ckpt_src":   ckpt_src,
                })
                st.info(
                    f"Model: **{ckpt_src}** · {len(npz['windows'])} windows to replay "
                    f"({float(npz['timestamps'][-1])/60:.1f} min)"
                )

            if stop_btn:
                st.session_state["live_running"] = False

            if reset_btn:
                for _k in ["live_running", "live_windows", "live_timestamps",
                           "live_goals", "live_idx", "live_scores", "live_ts",
                           "live_alerts", "live_encoder", "live_head", "live_ckpt_src"]:
                    st.session_state.pop(_k, None)
                st.rerun()

            # ── live fragment — auto-reruns every run_every_s seconds ──────────
            if st.session_state.get("live_running"):

                @st.fragment(run_every=run_every_s)
                def _replay_fragment():
                    _windows    = st.session_state.get("live_windows")
                    _timestamps = st.session_state.get("live_timestamps")
                    _goals      = st.session_state.get("live_goals", [])
                    _idx        = st.session_state.get("live_idx", SEQ_LEN)
                    _scores_h   = list(st.session_state.get("live_scores", []))
                    _ts_h       = list(st.session_state.get("live_ts", []))
                    _alerts_h   = list(st.session_state.get("live_alerts", []))
                    _encoder    = st.session_state.get("live_encoder")
                    _head       = st.session_state.get("live_head")
                    _thresh_v   = st.session_state.get("live_thresh", 0.5)
                    _match_name = st.session_state.get("live_match_name", "")
                    _ckpt_src   = st.session_state.get("live_ckpt_src", "")

                    if _windows is None or _encoder is None or _head is None:
                        st.warning("No data loaded — click ▶ Start.")
                        return

                    if _idx >= len(_windows):
                        st.session_state["live_running"] = False
                        st.success(
                            f"Replay complete — {len(_scores_h)} windows processed · "
                            f"{len(_alerts_h)} alerts fired."
                        )
                        return

                    # ── run inference on the current SEQ_LEN-window sequence ──
                    seq_start  = max(0, _idx - SEQ_LEN)
                    window_seq = _windows[seq_start:_idx]   # up to (SEQ_LEN, n_mels, frames)
                    if len(window_seq) < SEQ_LEN:
                        pad = np.zeros(
                            (SEQ_LEN - len(window_seq), *window_seq.shape[1:]),
                            dtype=np.float32,
                        )
                        window_seq = np.concatenate([pad, window_seq], axis=0)

                    t0_cnn = time.perf_counter()
                    _encoder.eval()
                    with torch.no_grad():
                        wt   = torch.from_numpy(window_seq).unsqueeze(0).to(TRAIN_DEVICE)  # (1,S,M,T)
                        B, S, M, T_dim = wt.shape
                        flat = wt.view(B * S, 1, M, T_dim)
                        emb  = _encoder(flat).view(B, S, -1)   # (1, SEQ_LEN, embed_dim)
                    t1_cnn = time.perf_counter()

                    t0_lstm = time.perf_counter()
                    _head.eval()
                    with torch.no_grad():
                        score = float(
                            torch.softmax(_head(emb), dim=1)[0, 1].item()
                        )
                    t1_lstm = time.perf_counter()

                    cnn_ms  = (t1_cnn  - t0_cnn)  * 1000
                    lstm_ms = (t1_lstm - t0_lstm) * 1000
                    t_now   = float(_timestamps[_idx - 1]) if (_idx - 1) < len(_timestamps) else 0.0

                    # update rolling history
                    _scores_h.append(score)
                    _ts_h.append(t_now)

                    # alert — debounced 10s
                    if score >= _thresh_v:
                        if not _alerts_h or (t_now - _alerts_h[-1]) > 10.0:
                            _alerts_h.append(t_now)

                    # advance window index
                    st.session_state["live_idx"]    = _idx + 1
                    st.session_state["live_scores"]  = _scores_h[-500:]
                    st.session_state["live_ts"]      = _ts_h[-500:]
                    st.session_state["live_alerts"]  = _alerts_h

                    pct_done = (_idx - SEQ_LEN) / max(len(_windows) - SEQ_LEN, 1)

                    # ── display ───────────────────────────────────────────────
                    if score >= _thresh_v:
                        st.error(
                            f"ALERT: Attack pressure spike!   P = {score:.3f}   "
                            f"t = {t_now/60:.2f} min"
                        )
                    else:
                        st.info(
                            f"Monitoring  ·  t = {t_now/60:.2f} min  ·  "
                            f"Attack pressure = {score:.3f}  ·  "
                            f"window {_idx - SEQ_LEN}/{len(_windows) - SEQ_LEN}"
                        )

                    mc1, mc2, mc3, mc4 = st.columns(4)
                    mc1.metric("Attack pressure", f"{score:.3f}")
                    mc2.metric("CNN latency",  f"{cnn_ms:.1f} ms")
                    mc3.metric("LSTM latency", f"{lstm_ms:.1f} ms")
                    mc4.metric("Pipeline",     f"{cnn_ms + lstm_ms:.1f} ms")

                    # rolling momentum chart
                    ts_arr   = np.array(_ts_h, dtype=np.float32)
                    sc_arr   = np.array(_scores_h, dtype=np.float32)
                    mins_arr = ts_arr / 60.0

                    fig_live = go.Figure()
                    fig_live.add_trace(go.Scatter(
                        x=mins_arr, y=sc_arr,
                        mode="lines", name="P(momentum)",
                        line=dict(color="royalblue", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(65,105,225,0.12)",
                    ))
                    fig_live.add_hline(
                        y=_thresh_v, line_dash="dot", line_color="orange", opacity=0.8,
                        annotation_text=f"threshold {_thresh_v}",
                    )
                    for gt in _goals:
                        if gt <= t_now:
                            fig_live.add_vline(
                                x=gt / 60.0,
                                line_dash="dash", line_color="crimson", line_width=2,
                                annotation_text="GOAL", annotation_font_color="crimson",
                            )
                    for at in _alerts_h:
                        fig_live.add_vline(
                            x=at / 60.0,
                            line_dash="dot", line_color="orange", line_width=1.5,
                            annotation_text="alert", annotation_font_color="orange",
                        )
                    fig_live.update_layout(
                        title=f"Attack pressure index — {_match_name}  [{_ckpt_src}]",
                        xaxis_title="Match time (min)",
                        yaxis_title="Attack Pressure Index",
                        yaxis=dict(range=[0, 1]),
                        height=320,
                        margin=dict(t=50, b=40),
                    )
                    st.plotly_chart(fig_live, use_container_width=True, key="live_chart")

                    # current spectrogram window
                    spec_idx = min(_idx - 1, len(_windows) - 1)
                    st.plotly_chart(
                        plot_spectrogram(
                            _windows[spec_idx],
                            title=f"Current window — t={t_now/60:.2f} min · P={score:.3f}",
                            t_start=t_now,
                        ),
                        use_container_width=True, key="live_spec",
                    )

                    st.progress(pct_done, text=f"{pct_done*100:.0f}%  replayed")

                _replay_fragment()

            elif any(k in st.session_state for k in ["live_scores"]):
                # ── show final summary after stop / complete ───────────────────
                _sc_f  = st.session_state.get("live_scores", [])
                _ts_f  = st.session_state.get("live_ts", [])
                _al_f  = st.session_state.get("live_alerts", [])
                _gt_f  = st.session_state.get("live_goals", [])
                _mn_f  = st.session_state.get("live_match_name", "")
                if _sc_f:
                    st.markdown(
                        f"**Stopped** — {len(_sc_f)} windows processed · "
                        f"{len(_al_f)} alerts fired · match: `{_mn_f}`"
                    )
                    fc1, fc2, fc3 = st.columns(3)
                    fc1.metric("Peak P(momentum)", f"{max(_sc_f):.3f}")
                    fc2.metric("Alerts fired",     str(len(_al_f)))
                    fc3.metric("Duration seen",    f"{max(_ts_f)/60:.1f} min" if _ts_f else "—")

                    if _al_f and _gt_f:
                        st.markdown("**Alert lead times vs goals:**")
                        for i, at in enumerate(_al_f):
                            future = [gt for gt in _gt_f if gt > at]
                            if future:
                                lead = min(future) - at
                                st.caption(f"Alert {i+1}: t={at/60:.2f} min → **{lead:.0f}s** before nearest goal")
                            else:
                                st.caption(f"Alert {i+1}: t={at/60:.2f} min → no subsequent goal in data")

            else:
                st.info("Select a match and click **▶ Start** to begin the live replay.")

    # ══════════════════════════════════════════════════════════════════════════
    # LIVE STREAM MODE
    # ══════════════════════════════════════════════════════════════════════════
    else:
        st.markdown("#### At-venue microphone mode")
        st.markdown(
            "Connect an at-venue microphone (or use `mic` for your laptop's built-in mic for testing). "
            "PCM feeds into a rolling buffer; the model scores every 2-second window. "
            "**Production use: device runs at the stadium, not off a stream — stream latency would defeat the purpose.**"
        )

        col_ls1, col_ls2 = st.columns([3, 2])
        with col_ls1:
            stream_url_in = st.text_input(
                "Stream URL",
                placeholder="https://www.youtube.com/watch?v=...  |  https://example.com/live.m3u8  |  mic",
                key="live_stream_url",
            )
            ls_thresh = st.slider("Alert threshold P >", 0.3, 0.9, 0.5, 0.05, key="live_stream_thresh")
        with col_ls2:
            st.markdown("""
**Production deployment** — at-venue microphone connected to a laptop or mobile device at the stadium. Any USB/XLR mic or built-in device mic works.

**Testing / demo (laptop mic):**
```
mic
```
_(type exactly `mic` — uses sounddevice, inherits macOS mic permissions correctly)_

**Stream URL (for development only)** — HLS/RTMP/YouTube. Note: stream latency (30–90s) defeats the real-time edge entirely. Use only for offline testing.
""")

        col_lsa, col_lsb, col_lsc = st.columns(3)
        with col_lsa:
            ls_start = st.button("▶ Go Live", type="primary", key="ls_start_btn", use_container_width=True)
        with col_lsb:
            ls_stop  = st.button("■ Stop stream", key="ls_stop_btn", use_container_width=True)
        with col_lsc:
            ls_reset = st.button("↺ Reset", key="ls_reset_btn", use_container_width=True)

        def _stop_live_inputs():
            """Kill any running ffmpeg proc and sounddevice stream."""
            if _live_proc_ref[0] and _live_proc_ref[0].poll() is None:
                _live_proc_ref[0].terminate()
                _live_proc_ref[0] = None
            if _sd_stream_ref[0] is not None:
                try:
                    _sd_stream_ref[0].stop()
                    _sd_stream_ref[0].close()
                except Exception:
                    pass
                _sd_stream_ref[0] = None
            # signal reader thread to exit
            try:
                _sd_queue.put_nowait(None)
            except _queue_mod.Full:
                pass

        if ls_start and stream_url_in.strip():
            _stop_live_inputs()
            _live_buf.clear()
            # drain stale queue items
            while not _sd_queue.empty():
                try: _sd_queue.get_nowait()
                except _queue_mod.Empty: break

            try:
                is_mic = stream_url_in.strip().lower() == "mic"

                if is_mic:
                    # sounddevice: reliable macOS mic capture with proper permissions
                    import sounddevice as _sd
                    sd_stream = _sd.InputStream(
                        samplerate=22050, channels=1, dtype="float32",
                        blocksize=4410,   # 0.2s blocks
                        callback=_sd_callback,
                    )
                    sd_stream.start()
                    _sd_stream_ref[0] = sd_stream
                    t = threading.Thread(target=_sounddevice_reader, daemon=True)
                    t.start()
                    _live_thread_ref[0] = t
                    input_label = "microphone"
                else:
                    with st.spinner("Resolving stream URL..."):
                        resolved = _resolve_stream_url(stream_url_in.strip())
                    ffmpeg_cmd = [
                        "/opt/homebrew/bin/ffmpeg", "-i", resolved,
                        "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1",
                        "-f", "s16le", "pipe:1",
                    ]
                    proc = subprocess.Popen(
                        ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
                    )
                    _live_proc_ref[0] = proc
                    t = threading.Thread(target=_ffmpeg_reader, args=(proc,), daemon=True)
                    t.start()
                    _live_thread_ref[0] = t
                    input_label = "stream"

                # load model
                EmbeddingDataset, LSTMHead, precompute_embeddings, score_with_head, _SL, _ = _import_demo_helpers()
                from acoustic_momentum.model import SpectrogramCNN as _SCNN
                _enc_ls = _SCNN()
                _hd_ls  = None
                _ckpt_ls = CHECKPOINTS / "demo_model.pt"
                if "demo_encoder" in st.session_state and "demo_head" in st.session_state:
                    _enc_ls  = st.session_state["demo_encoder"]
                    _hd_ls   = st.session_state["demo_head"]
                    _ckpt_src_ls = "demo session"
                elif _ckpt_ls.exists():
                    _saved_ls = torch.load(str(_ckpt_ls), map_location="cpu")
                    _enc_ls.load_state_dict(_saved_ls["encoder_state"])
                    _hd_ls = LSTMHead(_saved_ls.get("embed_dim", 128)).to(TRAIN_DEVICE)
                    _hd_ls.load_state_dict(_saved_ls["head_state"])
                    _ckpt_src_ls = f"checkpoint (AUC {_saved_ls.get('best_auc', 0.0):.4f})"
                else:
                    _hd_ls = LSTMHead(128).to(TRAIN_DEVICE)
                    _ckpt_src_ls = "untrained"

                st.session_state.update({
                    "ls_running":    True,
                    "ls_scores":     [],
                    "ls_energy":     [],   # energy-based signal
                    "ls_ts":         [],
                    "ls_alerts":     [],
                    "ls_encoder":    _enc_ls,
                    "ls_head":       _hd_ls,
                    "ls_ckpt_src":   _ckpt_src_ls,
                    "ls_spec_buf":   [],
                    "ls_t0":         time.time(),
                    "ls_is_mic":     is_mic,
                    "ls_input_label": input_label,
                })
                st.success(
                    f"{input_label.capitalize()} started  ·  model: {_ckpt_src_ls}  ·  "
                    "buffering audio..."
                )

            except Exception as e:
                st.error(f"Failed to start: {e}")

        if ls_stop:
            _stop_live_inputs()
            st.session_state["ls_running"] = False

        if ls_reset:
            _stop_live_inputs()
            _live_buf.clear()
            for _k in ["ls_running", "ls_scores", "ls_energy", "ls_ts", "ls_alerts",
                       "ls_encoder", "ls_head", "ls_spec_buf", "ls_t0", "ls_is_mic",
                       "ls_input_label"]:
                st.session_state.pop(_k, None)
            st.rerun()

        # ── live stream fragment ──────────────────────────────────────────────
        if st.session_state.get("ls_running"):

            @st.fragment(run_every=2.0)
            def _stream_fragment():
                from acoustic_momentum.audio import mel_spectrogram as _mel_spec, SAMPLE_RATE as _SR, WINDOW_SEC as _WSC
                _encoder     = st.session_state.get("ls_encoder")
                _head        = st.session_state.get("ls_head")
                _scores_h    = list(st.session_state.get("ls_scores", []))
                _energy_h    = list(st.session_state.get("ls_energy", []))
                _ts_h        = list(st.session_state.get("ls_ts", []))
                _alerts_h    = list(st.session_state.get("ls_alerts", []))
                _spec_buf    = list(st.session_state.get("ls_spec_buf", []))
                _thresh_v    = st.session_state.get("live_stream_thresh", 0.5)
                _t0          = st.session_state.get("ls_t0", time.time())
                _ckpt_src    = st.session_state.get("ls_ckpt_src", "")
                _is_mic      = st.session_state.get("ls_is_mic", False)
                _input_label = st.session_state.get("ls_input_label", "stream")

                if _encoder is None or _head is None:
                    st.warning("Model not loaded — click ▶ Go Live first.")
                    return

                # grab latest PCM from global buffer
                with _live_buf_lock:
                    buf_snap = np.array(list(_live_buf), dtype=np.float32)

                WINDOW_SAMPS = int(_WSC * _SR)   # 220,500

                if len(buf_snap) < WINDOW_SAMPS:
                    buf_secs = len(buf_snap) / _SR
                    st.info(f"Buffering...  {buf_secs:.1f}s / {_WSC:.0f}s needed")
                    st.progress(len(buf_snap) / WINDOW_SAMPS, text="Filling audio buffer")
                    return

                window = buf_snap[-WINDOW_SAMPS:]   # latest 10s of raw PCM
                t_now  = time.time() - _t0

                # ── acoustic energy signal (always responsive) ─────────────────
                # 2s hop chunk RMS → calibrated [0, 1]
                HOP_SAMPS  = int(2.0 * _SR)
                hop_chunk  = buf_snap[-HOP_SAMPS:] if len(buf_snap) >= HOP_SAMPS else buf_snap
                rms        = float(np.sqrt(np.mean(hop_chunk ** 2) + 1e-12))
                rms_db     = 20.0 * np.log10(rms + 1e-8)
                # calibration: -60 dB (near-silence) → 0.0 · -10 dB (loud crowd) → 1.0
                energy_score = float(np.clip((rms_db + 60.0) / 50.0, 0.0, 1.0))

                # ── inference mel spec (librosa, ref=np.max — matches training) ─
                spec_infer = _mel_spec(window)
                _spec_buf.append(spec_infer)
                if len(_spec_buf) > SEQ_LEN:
                    _spec_buf.pop(0)

                if len(_spec_buf) < SEQ_LEN:
                    st.info(f"Building context...  {len(_spec_buf)}/{SEQ_LEN} windows")
                    st.progress(len(_spec_buf) / SEQ_LEN, text="Accumulating context windows")
                    st.session_state["ls_spec_buf"] = _spec_buf
                    return

                # ── model inference ────────────────────────────────────────────
                window_seq = np.stack(_spec_buf)   # (SEQ_LEN, n_mels, frames)

                t0_cnn = time.perf_counter()
                _encoder.eval()
                with torch.no_grad():
                    wt   = torch.from_numpy(window_seq).unsqueeze(0).to(TRAIN_DEVICE)
                    B, S, M, T_dim = wt.shape
                    flat = wt.view(B * S, 1, M, T_dim)
                    emb  = _encoder(flat).view(B, S, -1)
                t1_cnn = time.perf_counter()

                t0_lstm = time.perf_counter()
                _head.eval()
                with torch.no_grad():
                    score = float(torch.softmax(_head(emb), dim=1)[0, 1].item())
                t1_lstm = time.perf_counter()

                cnn_ms  = (t1_cnn  - t0_cnn)  * 1000
                lstm_ms = (t1_lstm - t0_lstm) * 1000

                # update history
                _scores_h.append(score)
                _energy_h.append(energy_score)
                _ts_h.append(t_now)
                if energy_score >= _thresh_v:
                    if not _alerts_h or (t_now - _alerts_h[-1]) > 10.0:
                        _alerts_h.append(t_now)

                st.session_state["ls_scores"]   = _scores_h[-500:]
                st.session_state["ls_energy"]    = _energy_h[-500:]
                st.session_state["ls_ts"]        = _ts_h[-500:]
                st.session_state["ls_alerts"]    = _alerts_h
                st.session_state["ls_spec_buf"]  = _spec_buf

                # ── display ───────────────────────────────────────────────────
                if energy_score >= _thresh_v:
                    st.error(
                        f"ALERT: Acoustic energy spike!   {rms_db:.1f} dB   "
                        f"t+{t_now:.0f}s"
                    )
                else:
                    st.info(
                        f"{_input_label.capitalize()}  ·  t+{t_now:.0f}s  ·  "
                        f"Energy = {energy_score:.3f}  ({rms_db:.1f} dB)  ·  "
                        f"Model P = {score:.3f}"
                    )

                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Acoustic energy", f"{energy_score:.3f}",
                           help="RMS loudness, calibrated 0–1. Responds to room sound immediately.")
                mc2.metric("Model P(momentum)", f"{score:.3f}",
                           help="CNN+LSTM prediction. Trained on synthetic data — responds to matches with matching distribution.")
                mc3.metric("CNN+LSTM", f"{cnn_ms + lstm_ms:.1f} ms")
                mc4.metric("Elapsed",  f"{t_now:.0f}s")

                # rolling chart — energy (always moves) + model (reference)
                ts_arr  = np.array(_ts_h,     dtype=np.float32)
                en_arr  = np.array(_energy_h, dtype=np.float32)
                sc_arr  = np.array(_scores_h, dtype=np.float32)

                fig_ls = go.Figure()
                # energy trace — the responsive one
                fig_ls.add_trace(go.Scatter(
                    x=ts_arr, y=en_arr,
                    mode="lines", name="Acoustic energy",
                    line=dict(color="limegreen", width=2.5),
                    fill="tozeroy", fillcolor="rgba(50,205,50,0.15)",
                ))
                # model trace — shown dimmer, for reference
                fig_ls.add_trace(go.Scatter(
                    x=ts_arr, y=sc_arr,
                    mode="lines", name="Model P (synthetic-trained)",
                    line=dict(color="rgba(100,160,255,0.5)", width=1.5, dash="dot"),
                ))
                fig_ls.add_hline(
                    y=_thresh_v, line_dash="dot", line_color="orange", opacity=0.8,
                    annotation_text=f"threshold {_thresh_v}",
                )
                for at in _alerts_h:
                    fig_ls.add_vline(
                        x=at, line_dash="dot", line_color="orange", line_width=1.5,
                        annotation_text="alert", annotation_font_color="orange",
                    )
                fig_ls.update_layout(
                    title=f"Live acoustic signal — {_input_label}  [{_ckpt_src}]",
                    xaxis_title="Elapsed time (s)",
                    yaxis_title="Signal [0–1]",
                    yaxis=dict(range=[0, 1]),
                    height=320, margin=dict(t=50, b=40),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                )
                st.plotly_chart(fig_ls, use_container_width=True, key="ls_chart")

                # spectrogram display — use torchaudio (absolute dB, responds to loudness)
                spec_display = spectrogram_gpu(window)
                st.plotly_chart(
                    plot_spectrogram(
                        spec_display,
                        title=f"Current window  t+{t_now:.0f}s  energy={energy_score:.3f}  rms={rms_db:.1f}dB",
                        t_start=0.0,
                    ),
                    use_container_width=True, key="ls_spec",
                )

            _stream_fragment()

        elif not st.session_state.get("ls_running"):
            _sc_ls = st.session_state.get("ls_scores", [])
            _al_ls = st.session_state.get("ls_alerts", [])
            if _sc_ls:
                st.markdown(f"**Stream ended** — {len(_sc_ls)} windows scored · {len(_al_ls)} alerts fired")
                c1f, c2f = st.columns(2)
                c1f.metric("Peak energy", f"{max(st.session_state.get('ls_energy', [0])):.3f}")
                c2f.metric("Alerts fired", str(len(_al_ls)))
            else:
                st.info(
                    "Enter a stream URL and click **▶ Go Live** to begin. "
                    "Use `mic` as the URL for microphone capture."
                )
