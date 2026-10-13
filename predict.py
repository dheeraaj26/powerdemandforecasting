"""
Root CLI entry point for model evaluation and test-set inference.

Evaluates the saved BiLSTM model on the held-out test split, computes
metrics (MAE, RMSE, MAPE, R2), performs the El Niño comparison, and saves plots.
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

from src.predict import main as run_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained BiLSTM model on the Maharashtra test dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    return parser.parse_args()


def main() -> None:
    _ = parse_args()
    print("=" * 72)
    print("[*] MAHARASHTRA POWER DEMAND FORECASTING - EVALUATION PIPELINE")
    print("=" * 72)
    run_prediction()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[!] Evaluation cancelled by user.")
        sys.exit(130)
    except Exception as exc:
        print(f"\n[!] Evaluation failed: {exc}", file=sys.stderr)
        sys.exit(1)
