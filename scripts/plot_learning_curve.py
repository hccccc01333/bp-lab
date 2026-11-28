"""Plot learning curves from a training run's metrics.csv / eval.csv.

Usage:
    python scripts/plot_learning_curve.py --run runs/ppo/main_bo7_seed0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.paths import REPORTS_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    metrics = pd.read_csv(args.run / "metrics.csv")
    evals = pd.read_csv(args.run / "eval.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    ax.plot(metrics["update"], metrics["train_win_rate"], color="#999999", label="train (opponent pool)")
    for name, color in (("random", "#1f77b4"), ("meta", "#d62728")):
        sub = evals[evals["opponent"] == name]
        if len(sub):
            ax.plot(sub["update"], sub["win_rate"], marker="o", color=color, label=f"vs {name}")
            ax.fill_between(sub["update"], sub["ci_low"], sub["ci_high"], color=color, alpha=0.12)
    ax.axhline(0.5, ls="--", color="#cccccc")
    ax.set_ylim(0, 1)
    ax.set_xlabel("update")
    ax.set_ylabel("win rate")
    ax.set_title("Win rate")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(metrics["update"], metrics["mean_value_margin"], color="#2ca02c")
    ax.axhline(0, ls="--", color="#cccccc")
    ax.set_xlabel("update")
    ax.set_ylabel("value margin")
    ax.set_title("Draft-value margin (learner - opponent)")

    ax = axes[1, 0]
    ax.plot(metrics["update"], metrics["entropy"], color="#9467bd")
    ax.set_xlabel("update")
    ax.set_ylabel("entropy")
    ax.set_title("Policy entropy")

    ax = axes[1, 1]
    ax.plot(metrics["update"], metrics["prior_kl"], color="#ff7f0e", label="KL to meta prior")
    ax2 = ax.twinx()
    ax2.plot(metrics["update"], metrics["value_loss"], color="#17becf", label="value loss")
    ax.set_xlabel("update")
    ax.set_ylabel("prior KL")
    ax2.set_ylabel("value loss")
    ax.set_title("Regularisation / value diagnostics")
    fig.tight_layout()
    out = args.out or (REPORTS_DIR / "figures" / f"learning_curve_{args.run.name}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
