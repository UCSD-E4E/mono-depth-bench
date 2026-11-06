import argparse
import re
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def natural_sort_key(key_str: str):
    """Splits strings into text and integer chunks for natural ascending order."""
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", key_str)
    ]


def parse_log_file(filepath: Path) -> dict:
    """Parses an evaluation txt file and returns a dict mapping Image Key -> (rmse, absrel, scale)."""
    pattern = re.compile(
        r"^\s*([A-Za-z0-9_]+)\s*\|\s*"
        r"RMSE:\s*([\d.]+)\s+AbsRel:\s*([\d.]+)\s*\|\s*"
        r"RMSE:\s*([\d.]+)\s+AbsRel:\s*([\d.]+)\s*\|\s*"
        r"([\d.]+)x"
    )

    records = {}
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            clean_line = line.replace("\xa0", " ")
            match = pattern.match(clean_line)
            if match:
                img_key = match.group(1)
                unscaled_rmse = float(match.group(2))
                unscaled_absrel = float(match.group(3))
                scale = float(match.group(6))
                records[img_key] = (unscaled_rmse, unscaled_absrel, scale)

    if not records:
        print(f"Error: No valid data rows found in '{filepath}'.", file=sys.stderr)
        sys.exit(1)

    return records


def align_datasets(native_dict: dict, mlp_dict: dict):
    """Aligns both datasets by the sorted union of their Image Keys."""
    all_keys = sorted(set(native_dict.keys()) | set(mlp_dict.keys()), key=natural_sort_key)

    def extract_series(data_dict):
        rmse, absrel, scale = [], [], []
        for k in all_keys:
            if k in data_dict:
                r, a, s = data_dict[k]
                rmse.append(r)
                absrel.append(a)
                scale.append(s)
            else:
                rmse.append(np.nan)
                absrel.append(np.nan)
                scale.append(np.nan)
        return np.array(rmse), np.array(absrel), np.array(scale)

    return all_keys, extract_series(native_dict), extract_series(mlp_dict)


def smooth_series(y: np.ndarray, window: int) -> np.ndarray:
    """Applies a Gaussian-weighted moving average that cleanly handles NaNs and edges."""
    if window <= 1:
        return y

    half_w = window // 2
    sigma = max(1.0, window / 4.0)
    offsets = np.arange(-half_w, half_w + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)

    smoothed = np.full_like(y, np.nan, dtype=float)
    n = len(y)

    for i in range(n):
        start = max(0, i - half_w)
        end = min(n, i + half_w + 1)
        k_start = start - (i - half_w)
        k_end = k_start + (end - start)

        window_vals = y[start:end]
        window_weights = kernel[k_start:k_end]
        valid = ~np.isnan(window_vals)

        if np.any(valid):
            smoothed[i] = np.sum(window_vals[valid] * window_weights[valid]) / np.sum(window_weights[valid])

    return smoothed


def configure_xaxis(ax, num_items: int, max_ticks=10):
    """Configures clean integer X-axis ticks (0, 1, 2, ...) suitable for 2-column paper figures."""
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=max_ticks, integer=True))
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=12)
    for label in ax.get_xticklabels():
        label.set_fontweight("bold")
    ax.set_xlim(-0.5, num_items - 0.5)


def apply_split_overlay(ax, split_n: int, total_items: int, show_labels: bool = True, include_in_legend: bool = False):
    """Shades and labels the 'training/verification' and 'unseen' regions on an axis."""
    if split_n is None or split_n <= 0 or split_n >= total_items:
        return

    boundary = split_n - 0.5
    train_label = f"training/verification (n={split_n})" if include_in_legend else "_nolegend_"
    unseen_label = f"unseen (n={total_items - split_n})" if include_in_legend else "_nolegend_"

    ax.axvspan(-0.5, boundary, color="#d0e8ff", alpha=0.30, label=train_label, zorder=0)
    ax.axvspan(boundary, total_items - 0.5, color="#ffe8d0", alpha=0.30, label=unseen_label, zorder=0)
    ax.axvline(boundary, color="#d62728", linestyle="--", linewidth=2.0, alpha=0.9, zorder=4)

    if show_labels:
        trans = ax.get_xaxis_transform()
        train_center = (boundary - 0.5) / 2.0
        unseen_center = boundary + (total_items - 0.5 - boundary) / 2.0
        badge_style = dict(boxstyle="round,pad=0.35", alpha=0.92, lw=1.0)

        ax.text(
            train_center,
            0.96,
            f"training/verification\n(n={split_n})",
            transform=trans,
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            color="#0b4f6c",
            bbox=dict(**badge_style, facecolor="#e6f3ff", edgecolor="#0b4f6c"),
            zorder=5,
        )
        ax.text(
            unseen_center,
            0.96,
            f"unseen\n(n={total_items - split_n})",
            transform=trans,
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            color="#7f2704",
            bbox=dict(**badge_style, facecolor="#fff0e6", edgecolor="#7f2704"),
            zorder=5,
        )


def plot_overlay(
    keys,
    native_series,
    mlp_series,
    window=25,
    split_n=None,
    dpi=150,
    show_raw=False,
    output_prefix="comparison",
    show_plot=False,
):
    num_items = len(keys)
    x = np.arange(num_items)

    nat_rmse, nat_absrel, nat_scale = native_series
    mlp_rmse, mlp_absrel, mlp_scale = mlp_series

    # Smooth all series
    s_nat_rmse = smooth_series(nat_rmse, window)
    s_nat_absrel = smooth_series(nat_absrel, window)
    s_nat_scale = smooth_series(nat_scale, window)

    s_mlp_rmse = smooth_series(mlp_rmse, window)
    s_mlp_absrel = smooth_series(mlp_absrel, window)
    s_mlp_scale = smooth_series(mlp_scale, window)

    # =========================================================================
    # 1. Combined Single-Axis Plot -> 1:1 Square Ratio (7.5x7.5 in @ 150 DPI)
    # =========================================================================
    fig1 = plt.figure(figsize=(7.5, 7.5), dpi=dpi, layout="constrained")
    gs = fig1.add_gridspec(nrows=2, ncols=1, height_ratios=[1, 0.20])

    ax1 = fig1.add_subplot(gs[0])
    ax_leg = fig1.add_subplot(gs[1])
    ax_leg.axis("off")  # Dedicated panel strictly for the legend below X-axis label

    apply_split_overlay(ax1, split_n, num_items, show_labels=True, include_in_legend=False)

    # Native (dashed) vs MLP (solid)
    ax1.plot(x, s_nat_rmse, label="native - RMSE (m) (lower is better)", color="#1f77b4", linestyle="--", linewidth=2.3, alpha=0.85, zorder=3)
    ax1.plot(x, s_mlp_rmse, label="mlp - RMSE (m) (lower is better)", color="#084594", linestyle="-", linewidth=2.8, alpha=0.95, zorder=4)

    ax1.plot(x, s_nat_absrel, label="native - AbsRel (lower is better)", color="#ff7f0e", linestyle="--", linewidth=2.3, alpha=0.85, zorder=3)
    ax1.plot(x, s_mlp_absrel, label="mlp - AbsRel (lower is better)", color="#b30000", linestyle="-", linewidth=2.8, alpha=0.95, zorder=4)

    ax1.plot(x, s_nat_scale, label="native - Scale (x)", color="#2ca02c", linestyle="--", linewidth=2.3, alpha=0.85, zorder=3)
    ax1.plot(x, s_mlp_scale, label="mlp - Scale (x)", color="#006d2c", linestyle="-", linewidth=2.8, alpha=0.95, zorder=4)

    ax1.axhline(1.0, color="black", linestyle=":", linewidth=1.6, alpha=0.75, label="Ideal Scale (1.0x)", zorder=2)

    # Add headroom at the top so curves don't collide with the split badges
    ymin, ymax = ax1.get_ylim()
    ax1.set_ylim(ymin, ymax * 1.12)

    # ax1.set_title(
    #     f"Native DA3 vs. MLP Scailing on D2 (n={num_items}, window={window})",
    #     fontsize=15,
    #     fontweight="bold",
    #     pad=8,
    # )
    ax1.set_xlabel("Image Index (Ascending Order)", fontsize=13, fontweight="bold", labelpad=6)
    ax1.set_ylabel("Value", fontsize=13, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6, zorder=1)
    configure_xaxis(ax1, num_items, max_ticks=10)

    # Render legend cleanly inside the dedicated bottom subplot panel
    handles, labels = ax1.get_legend_handles_labels()
    ax_leg.legend(
        handles,
        labels,
        loc="center",
        ncol=2,
        frameon=True,
        fontsize=10.5,
        framealpha=0.95,
        edgecolor="#cccccc",
    )

    combined_path = f"{output_prefix}_combined.png"
    fig1.savefig(combined_path, dpi=dpi)
    print(f"Saved 1:1 square combined graph ({int(7.5*dpi)}x{int(7.5*dpi)} px) to: {combined_path}")

    # =========================================================================
    # 2. Stacked Subplots -> 2:3 Portrait Ratio (7x10.5 in @ 150 DPI)
    # =========================================================================
    fig2, axes = plt.subplots(3, 1, figsize=(7, 10.5), dpi=dpi, sharex=True, layout="constrained")

    panels = [
        (axes[0], nat_rmse, mlp_rmse, s_nat_rmse, s_mlp_rmse, "RMSE (m)\n(lower is better)", False),
        (axes[1], nat_absrel, mlp_absrel, s_nat_absrel, s_mlp_absrel, "AbsRel\n(lower is better)", False),
        (axes[2], nat_scale, mlp_scale, s_nat_scale, s_mlp_scale, "Scale Factor (x)", True),
    ]

    for idx, (ax, raw_nat, raw_mlp, sm_nat, sm_mlp, ylabel, is_scale) in enumerate(panels):
        apply_split_overlay(ax, split_n, num_items, show_labels=(idx == 0), include_in_legend=False)

        if show_raw:
            ax.plot(x, raw_nat, color="#1f77b4", linewidth=0.8, alpha=0.20, zorder=2)
            ax.plot(x, raw_mlp, color="#d62728", linewidth=0.8, alpha=0.20, zorder=2)

        ax.plot(x, sm_nat, label="native", color="#1f77b4", linewidth=2.6, alpha=0.9, zorder=3)
        ax.plot(x, sm_mlp, label="mlp", color="#d62728", linewidth=2.6, alpha=0.9, zorder=4)

        if is_scale:
            ax.axhline(1.0, color="black", linestyle="--", linewidth=1.4, alpha=0.75, label="1.0x Ref", zorder=2)

        if idx == 0:
            p_ymin, p_ymax = ax.get_ylim()
            ax.set_ylim(p_ymin, p_ymax * 1.15)

        ax.set_ylabel(ylabel, fontsize=13, fontweight="bold")
        ax.tick_params(axis="y", labelsize=12)
        ax.grid(True, linestyle=":", alpha=0.6, zorder=1)
        ax.legend(loc="upper right", fontsize=11, frameon=True, framealpha=0.9)

    # axes[0].set_title(
    #     f"native vs. mlp (n={num_items}, window={window})",
    #     fontsize=15,
    #     fontweight="bold",
    #     pad=8,
    # )
    axes[2].set_xlabel("Image Index (Ascending Order)", fontsize=13, fontweight="bold", labelpad=6)
    configure_xaxis(axes[2], num_items, max_ticks=10)

    subplots_path = f"{output_prefix}_subplots.png"
    fig2.savefig(subplots_path, dpi=dpi)
    print(f"Saved 2:3 portrait subplots graph ({int(7*dpi)}x{int(10.5*dpi)} px) to: {subplots_path}")

    if show_plot:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Overlay smoothed RMSE, AbsRel, and Scale from 'native' and 'mlp' files (2-column paper ready)."
    )
    parser.add_argument("native_txt", type=Path, help="First evaluation .txt file (labeled 'native')")
    parser.add_argument("mlp_txt", type=Path, help="Second evaluation .txt file (labeled 'mlp')")
    parser.add_argument(
        "-n",
        "--split-n",
        type=int,
        default=None,
        help="Label the first N sorted images as 'training/verification' and the rest as 'unseen'",
    )
    parser.add_argument(
        "-w",
        "--window",
        type=int,
        default=25,
        help="Gaussian smoothing window size in number of images (default: 25; use 1 for no smoothing)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Output image resolution in DPI (default: 150)",
    )
    parser.add_argument(
        "--show-raw",
        action="store_true",
        help="Show faint unsmoothed raw lines in the background of the 2:3 subplot view",
    )
    parser.add_argument("-o", "--output", default="comparison", help="Output filename prefix (default: 'comparison')")
    parser.add_argument("--show", action="store_true", help="Display interactive matplotlib windows")
    args = parser.parse_args()

    native_data = parse_log_file(args.native_txt)
    mlp_data = parse_log_file(args.mlp_txt)

    keys, native_series, mlp_series = align_datasets(native_data, mlp_data)
    print(f"Aligned {len(keys)} images (0 to {len(keys) - 1}, corresponding to {keys[0]}..{keys[-1]}). Smoothing window: {args.window}")

    plot_overlay(
        keys,
        native_series,
        mlp_series,
        window=args.window,
        split_n=args.split_n,
        dpi=args.dpi,
        show_raw=args.show_raw,
        output_prefix=args.output,
        show_plot=args.show,
    )