"""
Real match audio ingestion pipeline.

Usage:
  python scripts/ingest.py --video path/to/match.mp4 --match-id 3788741
  python scripts/ingest.py --video path/to/match.mp4 --goals "1234,2890,4102"

What it does:
  1. Extracts mono 22050 Hz audio from video via ffmpeg
  2. Fetches goal timestamps from StatsBomb (if match-id given) or uses manual list
  3. Extracts mel windows, computes labels, saves to data/processed/

Once processed, point train_cli.py at data/processed/ to train on real data.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import subprocess
from pathlib import Path

import click
import numpy as np
from rich.console import Console

from acoustic_momentum.audio  import extract_mel_windows, SAMPLE_RATE
from acoustic_momentum.labels import label_windows, get_statsbomb_goal_times

console = Console()
PROCESSED_DIR = Path("data/processed")


def extract_audio(video_path: str, out_wav: str) -> None:
    """Extract mono WAV from video using ffmpeg."""
    console.print(f"  ffmpeg: extracting audio from {video_path}…")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i",      video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar",     str(SAMPLE_RATE),
            "-ac",     "1",
            out_wav,
        ],
        check=True,
        capture_output=True,
    )
    console.print(f"  Audio → {out_wav}")


@click.command()
@click.option("--video",    required=True,  help="Path to match video file (.mp4/.mkv/.ts)")
@click.option("--match-id", default=None,   help="StatsBomb match ID for automatic goal times")
@click.option("--goals",    default=None,   help="Manual goal timestamps in seconds, comma-separated")
@click.option("--name",     default=None,   help="Output name (default: video filename stem)")
@click.option("--offset",   default=0.0,    type=float,
              help="Seconds to add to goal times if video doesn't start at kickoff")
def main(video, match_id, goals, name, offset):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    stem     = name or Path(video).stem
    wav_path = str(PROCESSED_DIR / f"{stem}.wav")
    out_npz  = PROCESSED_DIR / f"{stem}.npz"

    # ── 1. extract audio ──────────────────────────────────────────────────────
    if not Path(wav_path).exists():
        extract_audio(video, wav_path)
    else:
        console.print(f"  Reusing existing audio: {wav_path}")

    # ── 2. get goal times ─────────────────────────────────────────────────────
    if match_id:
        goal_times = get_statsbomb_goal_times(int(match_id))
        if not goal_times:
            console.print("[red]  No goals found in StatsBomb data.[/red]")
    elif goals:
        goal_times = [float(g.strip()) for g in goals.split(",") if g.strip()]
    else:
        console.print("[red]  Provide --match-id or --goals[/red]")
        sys.exit(1)

    goal_times = [g + offset for g in goal_times]
    console.print(f"  Goal times: {[f'{g:.0f}s' for g in goal_times]}")

    # ── 3. process ────────────────────────────────────────────────────────────
    console.print(f"  Extracting mel windows from {wav_path}…")
    windows, timestamps = extract_mel_windows(wav_path)
    labels              = label_windows(timestamps, goal_times)

    pos   = (labels ==  1).sum()
    black = (labels == -1).sum()
    neg   = (labels ==  0).sum()
    console.print(
        f"  Windows: {len(windows):,}  "
        f"pre-goal: {pos}  baseline: {neg}  blackout: {black}"
    )

    np.savez_compressed(
        str(out_npz),
        windows=windows.astype("float32"),
        labels=labels.astype("int64"),
        timestamps=timestamps.astype("float32"),
        goal_times=np.array(goal_times, dtype="float32"),
    )
    console.print(f"  Saved → {out_npz}")

    # save metadata
    meta_path = PROCESSED_DIR / f"{stem}_meta.json"
    meta_path.write_text(json.dumps({
        "stem":       stem,
        "video":      str(video),
        "match_id":   match_id,
        "goal_times": goal_times,
        "n_windows":  int(len(windows)),
        "n_pos":      int(pos),
    }, indent=2))
    console.print(f"  Metadata → {meta_path}")


if __name__ == "__main__":
    main()
