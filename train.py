"""
Root CLI entry point for model training.

Runs the complete BiLSTM training pipeline for Maharashtra power-demand forecasting.
Delegates to src.train with optional command-line overrides.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Safe encoding on Windows shells
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train import main as run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the BiLSTM electricity demand forecasting model for Maharashtra.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (defaults to config EPOCHS=100 with EarlyStopping)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (defaults to config BATCH_SIZE=32)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 72)
    print("[*] MAHARASHTRA POWER DEMAND FORECASTING - TRAINING PIPELINE")
    print("=" * 72)

    # If custom CLI arguments are provided, update src.config dynamically
    if args.epochs is not None or args.batch_size is not None:
        import src.config as cfg
        if args.epochs is not None:
            cfg.EPOCHS = args.epochs
            print(f"Overriding EPOCHS: {args.epochs}")
        if args.batch_size is not None:
            cfg.BATCH_SIZE = args.batch_size
            print(f"Overriding BATCH_SIZE: {args.batch_size}")

    run_training()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[!] Training cancelled by user.")
        sys.exit(130)
    except Exception as exc:
        print(f"\n[!] Training failed: {exc}", file=sys.stderr)
        sys.exit(1)
