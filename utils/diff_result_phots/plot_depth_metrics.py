import argparse
import re
import sys
from pathlib import Path
import matplotlib.pyplot as plt


def natural_sort_key(key_str: str):
    """Splits strings into text and integer chunks for natural ascending order."""
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", key_str)
    ]


def parse_log_file(filepath: Path):
    """Parses the evaluation txt file and returns metrics sorted by Image Key."""
    pattern = re.compile(
        r"^\s*([A-Za-z0-9_]+)\s*\|\s*"
        r"RMSE:\s*([\d.]+)\s+AbsRel:\s*([\d.]+)\s*\|\s*"
        r"RMSE:\s*([\d.]+)\s+AbsRel:\s*([\d.]+)\s*\|\s*"
        r"([\d.]+)x"
    )

    records = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            clean_line = line.replace("\xa0", " ")
            match = pattern.match(clean_line)
            if match:
                img_key = match.group(1)
                unscaled_rmse = float(match.group(2))
                unscaled_absrel = float(match.group(3))
                scale = float(match.group(6))
                records.append((img_key, unscaled_rmse, unscaled_absrel, scale))

    if not records:
        print(f"Error: No valid data rows found in '{filepath}'.", file=sys.stderr)
        sys.exit(1)

    # Sort in ascending order by Image Key
    records.sort(key=lambda x: natural_sort_key(x[0]))

    keys = [r[0] for r in records]
    rmse = [r[1] for r in records]
    absrel = [r[2] for r in records]
    scale = [r[3] for r in records]

    return keys, rmse, absrel, scale


def configure_xaxis(ax, keys, max_ticks=35):
    """Configures X-axis labels so large datasets remain readable."""
    num_items = len(keys)
    step = max(1, num_items // max_ticks)
    tick_positions = list(range(0, num_items, step))
    tick_labels = [keys[i] for i in tick_positions]

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=8, fontfamily="monospace")
    ax.set_xlim(-0.5, num_items - 0.5)


def apply_split_overlay(ax, split_n: int, total_items: int, show_labels: bool = True):
    """Shades and labels the 'training/verification' and 'unseen' regions on an axis."""
    if split_n is None:
        return

    if split_n <= 0 or split_n >= total_items:
        print(
            f"Warning: --split-n ({split_n}) must be between 1 and {total_items - 1} to show a split.",
            file=sys.stderr,
        )
        return

    boundary = split_n - 0.5

    # Shaded regions
    ax.axvspan(
        -0.5,
        boundary,
        color="#d0e8ff",
        alpha=0.35,
        label=f"training/verification (first {split_n})",
        zorder=0,
    )
    ax.axvspan(
        boundary,
        total_items - 0.5,
        color="#ffe8d0",
        alpha=0.35,
        label=f"unseen (remaining {total_items - split_n})",
        zorder=0,
    )

    # Vertical split line
    ax.axvline(boundary, color="#d62728", linestyle="--", linewidth=1.4, alpha=0.85, zorder=4)

    # Region text badges pinned near the top of the plot (x=data coords, y=axis fraction)
    if show_labels:
        trans = ax.get_xaxis_transform()
        train_center = (boundary - 0.5) / 2.0
        unseen_center = boundary + (total_items - 0.5 - boundary) / 2.0

        badge_style = dict(boxstyle="round,pad=0.3", alpha=0.85, lw=0.8)

        ax.text(
            train_center,
            0.95,
            f"training/verification (n={split_n})",
            transform=trans,
            ha="center",
            va="top",
            fontsize=9,
            fontweight="bold",
            color="#0b4f6c",
            bbox=dict(**badge_style, facecolor="#e6f3ff", edgecolor="#0b4f6c"),
            zorder=5,
        )
        ax.text(
            unseen_center,
            0.95,
            f"unseen (n={total_items - split_n})",
            transform=trans,
            ha="center",
            va="top",
            fontsize=9,
            fontweight="bold",
            color="#7f2704",
            bbox=dict(**badge_style, facecolor="#fff0e6", edgecolor="#7f2704"),
            zorder=5,
        )


def plot_metrics(keys, rmse, absrel, scale, split_n=None, output_prefix="metrics", show_plot=False):
    num_items = len(keys)
    x = range(num_items)

    # --- 1. Combined Single-Axis Plot ---
    fig1, ax1 = plt.subplots(figsize=(16, 6), dpi=200)
    apply_split_overlay(ax1, split_n, num_items, show_labels=True)

    ax1.plot(x, rmse, label="Unscaled RMSE (m)", color="#1f77b4", linewidth=1.2, alpha=0.9, zorder=3)
    ax1.plot(x, absrel, label="Unscaled AbsRel", color="#ff7f0e", linewidth=1.2, alpha=0.9, zorder=3)
    ax1.plot(x, scale, label="Scale (x)", color="#2ca02c", linewidth=1.2, alpha=0.85, zorder=3)
    ax1.axhline(1.0, color="#2ca02c", linestyle="--", linewidth=0.8, alpha=0.5, label="Ideal Scale (1.0x)", zorder=2)

    ax1.set_title(f"Unscaled Depth Metrics & Scale by Image Key (n={num_items})", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Image Key (Ascending Order)", fontsize=11)
    ax1.set_ylabel("Value", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.6, zorder=1)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)
    configure_xaxis(ax1, keys)

    fig1.tight_layout()
    combined_path = f"{output_prefix}_combined.png"
    fig1.savefig(combined_path)
    print(f"Saved combined graph to: {combined_path}")

    # --- 2. Stacked Subplots (Shared X-Axis) ---
    fig2, axes = plt.subplots(3, 1, figsize=(16, 9), dpi=200, sharex=True)

    # Panel 1: Unscaled RMSE
    apply_split_overlay(axes[0], split_n, num_items, show_labels=True)
    axes[0].plot(x, rmse, color="#1f77b4", linewidth=1.2, zorder=3)
    axes[0].set_ylabel("Unscaled RMSE (m)", fontsize=10, fontweight="bold")
    axes[0].set_title(f"Per-Image Evaluation Metrics in Ascending Order (n={num_items})", fontsize=13, fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.6, zorder=1)

    # Panel 2: Unscaled AbsRel
    apply_split_overlay(axes[1], split_n, num_items, show_labels=True)
    axes[1].plot(x, absrel, color="#ff7f0e", linewidth=1.2, zorder=3)
    axes[1].set_ylabel("Unscaled AbsRel", fontsize=10, fontweight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.6, zorder=1)

    # Panel 3: Scale
    apply_split_overlay(axes[2], split_n, num_items, show_labels=True)
    axes[2].plot(x, scale, color="#2ca02c", linewidth=1.2, label="Scale (x)", zorder=3)
    axes[2].axhline(1.0, color="gray", linestyle="--", linewidth=0.9, label="1.0x Reference", zorder=2)
    axes[2].set_ylabel("Scale Factor (x)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Image Key (Ascending Order)", fontsize=11)
    axes[2].grid(True, linestyle=":", alpha=0.6, zorder=1)
    axes[2].legend(loc="upper right", fontsize=9)

    configure_xaxis(axes[2], keys)

    fig2.tight_layout()
    subplots_path = f"{output_prefix}_subplots.png"
    fig2.savefig(subplots_path)
    print(f"Saved stacked subplots to: {subplots_path}")

    if show_plot:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Graph Unscaled RMSE, AbsRel, and Scale sorted by Image Key.")
    parser.add_argument("input_txt", type=Path, help="Path to the input evaluation .txt file")
    parser.add_argument(
        "-n",
        "--split-n",
        type=int,
        default=None,
        help="Label the first N sorted images as 'training/verification' and the rest as 'unseen'",
    )
    parser.add_argument("-o", "--output", default="metrics", help="Output filename prefix (default: 'metrics')")
    parser.add_argument("--show", action="store_true", help="Display interactive matplotlib windows")
    args = parser.parse_args()

    keys, rmse, absrel, scale = parse_log_file(args.input_txt)
    print(f"Parsed {len(keys)} images (Range: {keys[0]} to {keys[-1]}).")
    if args.split_n is not None and 0 < args.split_n < len(keys):
        print(
            f"Split applied at N={args.split_n}: "
            f"{keys[0]}..{keys[args.split_n - 1]} (training/verification) | "
            f"{keys[args.split_n]}..{keys[-1]} (unseen)"
        )

    plot_metrics(
        keys,
        rmse,
        absrel,
        scale,
        split_n=args.split_n,
        output_prefix=args.output,
        show_plot=args.show,
    )
