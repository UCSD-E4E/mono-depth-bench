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


def align_datasets(native_dict: dict, sub_dict: dict, scatter_dict: dict):
    """Aligns all three datasets by the sorted union of their Image Keys."""
    all_keys = sorted(
        set(native_dict.keys()) | set(sub_dict.keys()) | set(scatter_dict.keys()),
        key=natural_sort_key,
    )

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

    return (
        all_keys,
        extract_series(native_dict),
        extract_series(sub_dict),
        extract_series(scatter_dict),
    )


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


def apply_split_overlay(
    ax,
    split_n: int,
    total_items: int,
    show_labels: bool = True,
    include_in_legend: bool = False,
    unseen_pos_frac: float = 0.35,
):
    """Shades and labels the 'training/verification' and 'unseen' regions on an axis (B&W friendly)."""
    if split_n is None or split_n <= 0 or split_n >= total_items:
        return

    boundary = split_n - 0.5
    train_label = f"training/verification (n={split_n})" if include_in_legend else "_nolegend_"
    unseen_label = f"unseen (n={total_items - split_n})" if include_in_legend else "_nolegend_"

    # Subtle grayscale-distinct shading + light hatching on training region for B&W print clarity
    ax.axvspan(
        -0.5,
        boundary,
        facecolor="#dceaf7",
        edgecolor="#b0c4de",
        hatch="///",
        alpha=0.35,
        label=train_label,
        zorder=0,
    )
    ax.axvspan(
        boundary,
        total_items - 0.5,
        facecolor="#fdf2e9",
        alpha=0.35,
        label=unseen_label,
        zorder=0,
    )
    ax.axvline(boundary, color="#333333", linestyle="-.", linewidth=2.0, alpha=0.9, zorder=4)

    if show_labels:
        trans = ax.get_xaxis_transform()
        train_center = (boundary - 0.5) / 2.0
        unseen_center = boundary + (total_items - 0.5 - boundary) * unseen_pos_frac
        badge_style = dict(boxstyle="round,pad=0.35", alpha=0.94, lw=1.1)

        ax.text(
            train_center,
            0.96,
            f"training/verification\n(n={split_n})",
            transform=trans,
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            color="#0b3c5d",
            bbox=dict(**badge_style, facecolor="#eef6fc", edgecolor="#0b3c5d"),
            zorder=6,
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
            color="#4a1c03",
            bbox=dict(**badge_style, facecolor="#fff8f2", edgecolor="#4a1c03"),
            zorder=6,
        )


def plot_overlay(
    keys,
    native_series,
    sub_series,
    scatter_series,
    window=25,
    split_n=None,
    cap=None,
    cap_rmse=None,
    cap_absrel=None,
    cap_scale=None,
    dpi=150,
    show_raw=False,
    output_prefix="comparison",
    show_plot=False,
):
    num_items = len(keys)
    x = np.arange(num_items)
    mark_step = max(1, num_items // 12)  # Sparse markers so curves stay B&W-distinguishable without clutter

    nat_rmse, nat_absrel, nat_scale = native_series
    sub_rmse, sub_absrel, sub_scale = sub_series
    sct_rmse, sct_absrel, sct_scale = scatter_series

    # Smooth all series
    s_nat_rmse, s_nat_absrel, s_nat_scale = (
        smooth_series(nat_rmse, window),
        smooth_series(nat_absrel, window),
        smooth_series(nat_scale, window),
    )
    s_sub_rmse, s_sub_absrel, s_sub_scale = (
        smooth_series(sub_rmse, window),
        smooth_series(sub_absrel, window),
        smooth_series(sub_scale, window),
    )
    s_sct_rmse, s_sct_absrel, s_sct_scale = (
        smooth_series(sct_rmse, window),
        smooth_series(sct_absrel, window),
        smooth_series(sct_scale, window),
    )

    # =========================================================================
    # 1. Combined Single-Axis Plot -> 3:2 Landscape Ratio (9x6 in @ 150 DPI)
    # =========================================================================
    fig1 = plt.figure(figsize=(9, 6), dpi=dpi, layout="constrained")
    gs = fig1.add_gridspec(nrows=2, ncols=1, height_ratios=[1, 0.25])

    ax1 = fig1.add_subplot(gs[0])
    ax_leg = fig1.add_subplot(gs[1])
    ax_leg.axis("off")

    apply_split_overlay(ax1, split_n, num_items, show_labels=True, include_in_legend=False, unseen_pos_frac=0.35)

    # RMSE (Blues): Native (:), D2_sub_100 (--), D2_scatter_100 (-)
    ax1.plot(x, s_nat_rmse, label="Native - RMSE (m) (lower is better)", color="#4292c6", linestyle=":", linewidth=2.2, alpha=0.85, zorder=3)
    ax1.plot(x, s_sub_rmse, label="D2_sub_100 - RMSE (m) (lower is better)", color="#2171b5", linestyle="--", linewidth=2.4, alpha=0.90, zorder=3)
    ax1.plot(x, s_sct_rmse, label="D2_scatter_100 - RMSE (m) (lower is better)", color="#08306b", linestyle="-", linewidth=2.8, alpha=0.95, zorder=4)

    # AbsRel (Oranges/Reds): Native (:), D2_sub_100 (--), D2_scatter_100 (-)
    ax1.plot(x, s_nat_absrel, label="Native - AbsRel (lower is better)", color="#fe9929", linestyle=":", linewidth=2.2, alpha=0.85, zorder=3)
    ax1.plot(x, s_sub_absrel, label="D2_sub_100 - AbsRel (lower is better)", color="#ef3b2c", linestyle="--", linewidth=2.4, alpha=0.90, zorder=3)
    ax1.plot(x, s_sct_absrel, label="D2_scatter_100 - AbsRel (lower is better)", color="#99000d", linestyle="-", linewidth=2.8, alpha=0.95, zorder=4)

    # Scale (Greens): Native (:), D2_sub_100 (--), D2_scatter_100 (-)
    ax1.plot(x, s_nat_scale, label="Native - Scale (x)", color="#41ab5d", linestyle=":", linewidth=2.2, alpha=0.85, zorder=3)
    ax1.plot(x, s_sub_scale, label="D2_sub_100 - Scale (x)", color="#238b45", linestyle="--", linewidth=2.4, alpha=0.90, zorder=3)
    ax1.plot(x, s_sct_scale, label="D2_scatter_100 - Scale (x)", color="#00441b", linestyle="-", linewidth=2.8, alpha=0.95, zorder=4)

    ax1.axhline(1.0, color="black", linestyle="-.", linewidth=1.4, alpha=0.7, label="Ideal Scale (1.0x)", zorder=2)

    ymin, ymax = ax1.get_ylim()
    if cap is not None:
        ax1.set_ylim(max(0.0, ymin), cap)
    else:
        ax1.set_ylim(ymin, ymax * 1.12)

    ax1.set_xlabel("Image Index (Ascending Order)", fontsize=13, fontweight="bold", labelpad=6)
    ax1.set_ylabel("Value", fontsize=13, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6, zorder=1)
    configure_xaxis(ax1, num_items, max_ticks=12)

    handles, labels = ax1.get_legend_handles_labels()
    ax_leg.legend(
        handles,
        labels,
        loc="center",
        ncol=3,
        frameon=True,
        fontsize=8.8,
        framealpha=0.95,
        edgecolor="#cccccc",
        columnspacing=1.0,
        handletextpad=0.5,
    )

    combined_path = f"{output_prefix}_combined.png"
    fig1.savefig(combined_path, dpi=dpi)
    print(f"Saved 3:2 landscape combined graph ({int(9*dpi)}x{int(6*dpi)} px) to: {combined_path}")

    # =========================================================================
    # 2. Stacked Subplots -> 1:1 Square Ratio (7.5x7.5 in @ 150 DPI)
    #    B&W Printer Optimized: Distinct Line Styles + Markers + Luminance Contrast
    # =========================================================================
    fig2, axes = plt.subplots(3, 1, figsize=(7.5, 7.5), dpi=dpi, sharex=True, layout="constrained")

    panels = [
        (axes[0], nat_rmse, sub_rmse, sct_rmse, s_nat_rmse, s_sub_rmse, s_sct_rmse, "RMSE (m)\n(lower is better)", False, cap_rmse if cap_rmse is not None else cap),
        (axes[1], nat_absrel, sub_absrel, sct_absrel, s_nat_absrel, s_sub_absrel, s_sct_absrel, "AbsRel\n(lower is better)", False, cap_absrel if cap_absrel is not None else cap),
        (axes[2], nat_scale, sub_scale, sct_scale, s_nat_scale, s_sub_scale, s_sct_scale, "Scale Factor (x)", True, cap_scale if cap_scale is not None else cap),
    ]

    for idx, (ax, raw_nat, raw_sub, raw_sct, sm_nat, sm_sub, sm_sct, ylabel, is_scale, panel_cap) in enumerate(panels):
        apply_split_overlay(ax, split_n, num_items, show_labels=(idx == 0), include_in_legend=False, unseen_pos_frac=0.35)

        if show_raw:
            ax.plot(x, raw_nat, color="#084594", linestyle=":", linewidth=0.8, alpha=0.20, zorder=2)
            ax.plot(x, raw_sub, color="#d95f02", linestyle="--", linewidth=0.8, alpha=0.20, zorder=2)
            ax.plot(x, raw_sct, color="#1a1a1a", linestyle="-", linewidth=0.8, alpha=0.20, zorder=2)

        # Native: Medium-Dark Blue + Dotted + Open Circle Markers
        ax.plot(
            x,
            sm_nat,
            label="Native",
            color="#08519c",
            linestyle=":",
            linewidth=2.4,
            marker="o",
            markevery=mark_step,
            markersize=5.5,
            markerfacecolor="white",
            markeredgewidth=1.6,
            zorder=3,
        )

        # D2_sub_100: Lighter/Medium Orange-Red + Dashed + Triangle Markers
        ax.plot(
            x,
            sm_sub,
            label="D2_sub_100",
            color="#d95f02",
            linestyle="--",
            linewidth=2.4,
            marker="^",
            markevery=(mark_step // 3, mark_step),  # Offset markers so they don't stack on top of Native
            markersize=6.0,
            markerfacecolor="#d95f02",
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=4,
        )

        # D2_scatter_100: Near-Black Charcoal + Solid + Square Markers
        ax.plot(
            x,
            sm_sct,
            label="D2_scatter_100",
            color="#111111",
            linestyle="-",
            linewidth=2.7,
            marker="s",
            markevery=(2 * mark_step // 3, mark_step),  # Offset markers from both Native and D2_sub_100
            markersize=5.2,
            markerfacecolor="#111111",
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=5,
        )

        if is_scale:
            ax.axhline(1.0, color="#555555", linestyle="-.", linewidth=1.3, alpha=0.85, label="1.0x Ref", zorder=2)

        p_ymin, p_ymax = ax.get_ylim()
        if panel_cap is not None:
            ax.set_ylim(max(0.0, p_ymin), panel_cap)
        elif idx == 0:
            ax.set_ylim(p_ymin, p_ymax * 1.18)

        ax.set_ylabel(ylabel, fontsize=12, fontweight="bold")
        ax.tick_params(axis="y", labelsize=11.5)
        ax.grid(True, linestyle=":", color="#999999", alpha=0.5, zorder=1)
        ax.legend(
            loc="upper right",
            fontsize=10,
            frameon=True,
            framealpha=0.95,
            edgecolor="#666666",
            handlelength=2.8,  # Longer legend line sample so dashes/dots/markers show clearly
        )

    axes[2].set_xlabel("Image Index (Ascending Order)", fontsize=13, fontweight="bold", labelpad=6)
    configure_xaxis(axes[2], num_items, max_ticks=10)

    subplots_path = f"{output_prefix}_subplots.png"
    fig2.savefig(subplots_path, dpi=dpi)
    print(f"Saved 1:1 square B&W-friendly subplots graph ({int(7.5*dpi)}x{int(7.5*dpi)} px) to: {subplots_path}")

    if show_plot:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Overlay smoothed RMSE, AbsRel, and Scale from 'Native', 'D2_sub_100', and 'D2_scatter_100' files."
    )
    parser.add_argument("native_txt", type=Path, help="First evaluation .txt file (labeled 'Native')")
    parser.add_argument("dn_sub_txt", type=Path, help="Second evaluation .txt file (labeled 'D2_sub_100')")
    parser.add_argument("dn_scatter_txt", type=Path, help="Third evaluation .txt file (labeled 'D2_scatter_100')")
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
        "-c",
        "--cap",
        type=float,
        default=None,
        help="Maximum Y-axis value cap applied to the graphs (e.g., -c 3.5)",
    )
    parser.add_argument("--cap-rmse", type=float, default=None, help="Optional specific Y-axis cap for RMSE subplot")
    parser.add_argument("--cap-absrel", type=float, default=None, help="Optional specific Y-axis cap for AbsRel subplot")
    parser.add_argument("--cap-scale", type=float, default=None, help="Optional specific Y-axis cap for Scale subplot")
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Output image resolution in DPI (default: 150)",
    )
    parser.add_argument(
        "--show-raw",
        action="store_true",
        help="Show faint unsmoothed raw lines in the background of the subplot view",
    )
    parser.add_argument("-o", "--output", default="comparison", help="Output filename prefix (default: 'comparison')")
    parser.add_argument("--show", action="store_true", help="Display interactive matplotlib windows")
    args = parser.parse_args()

    native_data = parse_log_file(args.native_txt)
    sub_data = parse_log_file(args.dn_sub_txt)
    scatter_data = parse_log_file(args.dn_scatter_txt)

    keys, native_series, sub_series, scatter_series = align_datasets(native_data, sub_data, scatter_data)
    print(
        f"Aligned {len(keys)} images (0 to {len(keys) - 1}, corresponding to {keys[0]}..{keys[-1]}). "
        f"Smoothing window: {args.window}"
    )

    plot_overlay(
        keys,
        native_series,
        sub_series,
        scatter_series,
        window=args.window,
        split_n=args.split_n,
        cap=args.cap,
        cap_rmse=args.cap_rmse,
        cap_absrel=args.cap_absrel,
        cap_scale=args.cap_scale,
        dpi=args.dpi,
        show_raw=args.show_raw,
        output_prefix=args.output,
        show_plot=args.show,
    )
