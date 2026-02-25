"""
Train on real processed match data.

Usage:
  python scripts/train_cli.py --data-dir data/processed/ --epochs 30

Loads all .npz files from data-dir, trains the model, saves checkpoint to checkpoints/.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
import numpy as np
import torch
import click
from rich.console import Console

from acoustic_momentum.dataset   import build_datasets
from acoustic_momentum.model     import MomentumDetector
from acoustic_momentum.train     import train as train_model

console = Console()


@click.command()
@click.option("--data-dir",  default="data/processed",  help="Directory with .npz match files")
@click.option("--epochs",    default=30,   type=int)
@click.option("--lr",        default=1e-3, type=float)
@click.option("--batch",     default=32,   type=int)
@click.option("--val-frac",  default=0.15, type=float)
@click.option("--pos-weight",default=8.0,  type=float,
              help="Loss weight multiplier for pre-goal class")
def main(data_dir, epochs, lr, batch, val_frac, pos_weight):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    files  = sorted(Path(data_dir).glob("*.npz"))

    if not files:
        console.print(f"[red]No .npz files found in {data_dir}[/red]")
        console.print("Run scripts/ingest.py first to process match videos.")
        sys.exit(1)

    console.print(f"[cyan]Loading {len(files)} matches from {data_dir}[/cyan]")
    all_windows, all_labels = [], []

    for f in files:
        data       = np.load(str(f))
        windows    = data["windows"]
        labels     = data["labels"]
        goal_times = data.get("goal_times", [])
        n_pos      = (labels == 1).sum()
        console.print(f"  {f.stem:40s}  windows={len(windows):5,}  pre-goal={n_pos}")
        all_windows.append(windows)
        all_labels.append(labels)

    train_ds, val_ds = build_datasets(all_windows, all_labels, val_frac=val_frac)
    console.print(f"\n  Train: {len(train_ds):,}  |  Val: {len(val_ds):,}")

    model  = MomentumDetector()
    result = train_model(
        model, train_ds, val_ds,
        epochs=epochs, lr=lr, batch_size=batch,
        device=device, pos_weight=pos_weight,
    )

    console.print(f"\n[green]Best AUC: {result['best_auc']:.4f} at epoch {result['best_epoch']}[/green]")
    console.print("Checkpoint saved to checkpoints/best_model.pt")


if __name__ == "__main__":
    main()
