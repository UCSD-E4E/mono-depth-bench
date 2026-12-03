#!/usr/bin/env python3
"""
sort_and_average_diffs.py

Sorts depth evaluation diff files produced by diff_parallel.py by Image Key
and computes the average scale factor for the first N images:
- First 100 images for D1 and D2
- First 50 images for D4
"""

import os
import re
import sys
import argparse
from pathlib import Path


def natural_sort_key(key_str: str):
    """Splits strings into text and integer chunks for natural ascending order."""
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", key_str)
    ]


ROW_PATTERN = re.compile(
    r"^\s*([A-Za-z0-9_]+)\s*\|\s*"
    r"RMSE:\s*([\d.]+)\s+AbsRel:\s*([\d.]+)\s*\|\s*"
    r"RMSE:\s*([\d.]+)\s+AbsRel:\s*([\d.]+)\s*\|\s*"
    r"([\d.]+)x"
)


def parse_and_sort_file(filepath: Path, in_place: bool = False):
    """
    Parses a diff file, sorts data rows by Image Key, and optionally overwrites in place.
    Returns:
        sorted_records: list of dicts with keys (key, unscaled_rmse, unscaled_absrel, scaled_rmse, scaled_absrel, scale, raw_line)
    """
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    is_crlf = "\r\n" in content
    eol = "\r\n" if is_crlf else "\n"
    lines = content.splitlines()

    header_delim = "---------------------------------------------------------------------------------------------------------"
    footer_delim = "======================================================================"

    header_end_idx = -1
    for i, line in enumerate(lines):
        if header_delim in line:
            header_end_idx = i
            break

    footer_start_idx = -1
    for i in range(header_end_idx + 1, len(lines)):
        if footer_delim in line_i := lines[i]:
            footer_start_idx = i
            break

    if header_end_idx == -1 or footer_start_idx == -1:
        raise ValueError(f"Could not find valid header/footer delimiters in {filepath}")

    header_lines = lines[: header_end_idx + 1]
    data_lines = lines[header_end_idx + 1 : footer_start_idx]
    footer_lines = lines[footer_start_idx:]

    records = []
    for line in data_lines:
        clean_line = line.replace("\xa0", " ").strip()
        if not clean_line:
            continue
        m = ROW_PATTERN.match(clean_line)
        if not m:
            continue
        records.append({
            "key": m.group(1),
            "unscaled_rmse": float(m.group(2)),
            "unscaled_absrel": float(m.group(3)),
            "scaled_rmse": float(m.group(4)),
            "scaled_absrel": float(m.group(5)),
            "scale": float(m.group(6)),
            "raw_line": clean_line,
        })

    # Sort records naturally by Image Key
    records.sort(key=lambda r: natural_sort_key(r["key"]))

    if in_place:
        sorted_data_lines = [r["raw_line"] for r in records]
        new_content = eol.join(header_lines + sorted_data_lines + [""] + footer_lines) + (eol if not content.endswith(eol) else "")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(new_content)

    return records


def find_diff_files(base_dir: Path):
    """Finds all diff txt files under base_dir."""
    files = []
    for root, _, filenames in os.walk(base_dir):
        if ".git" in root:
            continue
        for fn in filenames:
            if fn.endswith(".txt") and ("diff" in fn or root.endswith("diff_results")):
                files.append(Path(root) / fn)
    return sorted(files)


def compute_dataset_averages(files, in_place: bool = False):
    """
    Sorts files and computes target scale averages:
    - D1: first 100
    - D2: first 100
    - D4: first 50
    """
    results = []

    for fpath in files:
        fname = fpath.name
        dataset = None
        if fname.startswith("D1"):
            dataset = "D1"
        elif fname.startswith("D2"):
            dataset = "D2"
        elif fname.startswith("D3"):
            dataset = "D3"
        elif fname.startswith("D4"):
            dataset = "D4"
        elif fname.startswith("D5"):
            dataset = "D5"

        records = parse_and_sort_file(fpath, in_place=in_place)
        total = len(records)

        target_n = None
        if dataset in ("D1", "D2"):
            target_n = 100
        elif dataset == "D4":
            target_n = 50

        avg_target = None
        if target_n and total >= target_n:
            subset = records[:target_n]
            avg_target = sum(r["scale"] for r in subset) / len(subset)

        avg_all = sum(r["scale"] for r in records) / total if total > 0 else 0.0

        results.append({
            "path": fpath,
            "filename": fname,
            "dataset": dataset,
            "total_images": total,
            "target_n": target_n,
            "avg_target": avg_target,
            "avg_all": avg_all,
        })

    return results


def main():
    parser = argparse.ArgumentParser(description="Sort diff files by image key and calculate average scale.")
    parser.add_argument("--dir", type=str, default=".", help="Base directory to search for diff files (default: .)")
    parser.add_argument("--file", type=str, default=None, help="Process a single diff file")
    parser.add_argument("--sort", action="store_true", help="Rewrite files in-place with sorted rows")

    args = parser.parse_args()

    if args.file:
        files = [Path(args.file)]
    else:
        files = find_diff_files(Path(args.dir))

    if not files:
        print("No diff files found.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(files)} diff file(s).")
    results = compute_dataset_averages(files, in_place=args.sort)

    print("\n" + "=" * 110)
    print(f"{'Path':<65} | {'Dataset':<7} | {'Total':<6} | {'Target N':<8} | {'Avg Scale (Target)':<18} | {'Avg Scale (All)'}")
    print("-" * 110)

    for r in results:
        target_str = f"First {r['target_n']}" if r['target_n'] else "N/A"
        avg_target_str = f"{r['avg_target']:.4f} ({r['avg_target']:.2f}x)" if r['avg_target'] is not None else "N/A"
        avg_all_str = f"{r['avg_all']:.4f} ({r['avg_all']:.2f}x)"
        print(f"{str(r['path']):<65} | {str(r['dataset']):<7} | {r['total_images']:<6} | {target_str:<8} | {avg_target_str:<18} | {avg_all_str}")

    print("=" * 110)


if __name__ == "__main__":
    main()
