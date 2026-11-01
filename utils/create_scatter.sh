#!/usr/bin/env bash
# ==============================================================================
# create_scatter.sh
#
# Creates D*-scattern and D*-scattern-inv for a single dataset across:
#   1. seathru_dataset/
#   2. seathru_dataset_npy/
#   3. seathru_dataset_output/
#
# Usage:
#   ./create_scatter.sh <DATASET> <N>
#
# Examples:
#   ./create_scatter.sh D1 100
#   ./create_scatter.sh D2 100
#   ./create_scatter.sh D4 50
# ==============================================================================

set -euo pipefail

# Check arguments
if [ $# -lt 2 ]; then
    echo "Usage: $0 <DATASET> <N>"
    echo "Example: $0 D1 100"
    exit 1
fi

DATASET="$1"
N="$2"

# Base directory paths
BASE_DIR="${BASE_DIR:-/home/t.zhang.667/Documents}"
SEATHRU_DIR="$BASE_DIR/seathru_dataset"
NPY_DIR="$BASE_DIR/seathru_dataset_npy"
OUTPUT_DIR="$BASE_DIR/seathru_dataset_output"

SCATTER_NAME="${DATASET}-scatter${N}"
INV_NAME="${DATASET}-scatter${N}-inv"

SRC_LINEAR="$SEATHRU_DIR/$DATASET/$DATASET/linearPNG"
if [ ! -d "$SRC_LINEAR" ]; then
    echo "Error: Source directory $SRC_LINEAR does not exist!" >&2
    exit 1
fi

# 1. Get all images in sorted order
mapfile -t all_images < <(find "$SRC_LINEAR" -maxdepth 1 -name "*.png" -printf "%f\n" | sort -V)
TOTAL="${#all_images[@]}"

if [ "$TOTAL" -eq 0 ]; then
    echo "Error: No .png images found in $SRC_LINEAR" >&2
    exit 1
fi

if [ "$N" -gt "$TOTAL" ]; then
    echo "Error: Requested N=$N is greater than total available images ($TOTAL)!" >&2
    exit 1
fi

echo "Dataset $DATASET: total $TOTAL images found. Selecting $N scattered images..."

# 2. Select N evenly spaced images across the entire sequence
declare -A is_scatter=()
tmp_scatter_list=$(mktemp)

if [ "$N" -eq 1 ]; then
    first_img="${all_images[0]}"
    is_scatter["$first_img"]=1
    echo "$first_img" >> "$tmp_scatter_list"
else
    for ((i=0; i<N; i++)); do
        # idx = round(i * (TOTAL - 1) / (N - 1))
        idx=$(( (i * (TOTAL - 1) + (N - 1) / 2) / (N - 1) ))
        img="${all_images[$idx]}"
        is_scatter["$img"]=1
        echo "$img" >> "$tmp_scatter_list"
    done
fi

# 3. Detect depth directory in seathru_dataset (depth_resized for D4, depth for others)
DEPTH_DIRNAME="depth"
if [ -d "$SEATHRU_DIR/$DATASET/$DATASET/depth_resized" ]; then
    DEPTH_DIRNAME="depth_resized"
fi

# 4. Create target directories
# 4a. seathru_dataset
mkdir -p "$SEATHRU_DIR/$SCATTER_NAME/$DATASET/linearPNG"
mkdir -p "$SEATHRU_DIR/$SCATTER_NAME/$DATASET/$DEPTH_DIRNAME"
mkdir -p "$SEATHRU_DIR/$INV_NAME/$DATASET/linearPNG"
mkdir -p "$SEATHRU_DIR/$INV_NAME/$DATASET/$DEPTH_DIRNAME"

# 4b. seathru_dataset_npy
mkdir -p "$NPY_DIR/$SCATTER_NAME/$DATASET/depth"
mkdir -p "$NPY_DIR/$INV_NAME/$DATASET/depth"

# 4c. seathru_dataset_output (flat structure)
mkdir -p "$OUTPUT_DIR/$SCATTER_NAME"
mkdir -p "$OUTPUT_DIR/$INV_NAME"

# 5. Copy image and depth files to scatter and inverse sets
echo "Copying files to $SCATTER_NAME and $INV_NAME..."
count_scat=0
count_inv=0

for img in "${all_images[@]}"; do
    stem="${img%.*}"
    target_name="$INV_NAME"
    if [[ -n "${is_scatter[$img]:-}" ]]; then
        target_name="$SCATTER_NAME"
        count_scat=$((count_scat + 1))
    else
        count_inv=$((count_inv + 1))
    fi

    # --- 1. seathru_dataset (image & tif depth) ---
    cp "$SEATHRU_DIR/$DATASET/$DATASET/linearPNG/$img" \
       "$SEATHRU_DIR/$target_name/$DATASET/linearPNG/$img"

    tif_file="depth${stem}.tif"
    if [ -f "$SEATHRU_DIR/$DATASET/$DATASET/$DEPTH_DIRNAME/$tif_file" ]; then
        cp "$SEATHRU_DIR/$DATASET/$DATASET/$DEPTH_DIRNAME/$tif_file" \
           "$SEATHRU_DIR/$target_name/$DATASET/$DEPTH_DIRNAME/$tif_file"
    fi

    # --- 2. seathru_dataset_npy (npy depth) ---
    npy_depth="depth${stem}.npy"
    if [ -f "$NPY_DIR/$DATASET/$DATASET/depth/$npy_depth" ]; then
        cp "$NPY_DIR/$DATASET/$DATASET/depth/$npy_depth" \
           "$NPY_DIR/$target_name/$DATASET/depth/$npy_depth"
    fi

    # --- 3. seathru_dataset_output (flat depth_*.png and *.npy) ---
    out_png="depth_${stem}.png"
    out_npy="${stem}.npy"
    if [ -f "$OUTPUT_DIR/$DATASET/$out_png" ]; then
        cp "$OUTPUT_DIR/$DATASET/$out_png" "$OUTPUT_DIR/$target_name/$out_png"
    fi
    if [ -f "$OUTPUT_DIR/$DATASET/$out_npy" ]; then
        cp "$OUTPUT_DIR/$DATASET/$out_npy" "$OUTPUT_DIR/$target_name/$out_npy"
    fi
done

echo "Copied images: $count_scat to $SCATTER_NAME, $count_inv to $INV_NAME."

# 6. Filter and copy all CSV files in seathru_dataset_npy
echo "Filtering CSV files in seathru_dataset_npy..."
shopt -s nullglob
csv_files=("$NPY_DIR/$DATASET"/*.csv)
shopt -u nullglob

for csv_path in "${csv_files[@]}"; do
    csv_file=$(basename "$csv_path")
    out_scat_csv="$NPY_DIR/$SCATTER_NAME/$csv_file"
    out_inv_csv="$NPY_DIR/$INV_NAME/$csv_file"

    awk -F',' -v scatter_file="$tmp_scatter_list" \
        -v out_scat="$out_scat_csv" \
        -v out_inv="$out_inv_csv" '
        BEGIN {
            while ((getline line < scatter_file) > 0) {
                scatter[line] = 1
            }
        }
        NR == 1 {
            # Header line copied to both
            print > out_scat
            print > out_inv
            next
        }
        {
            # Column 1 is image_path
            if ($1 in scatter) {
                print > out_scat
            } else {
                print > out_inv
            }
        }
    ' "$csv_path"

    echo "  Updated: $csv_file -> $SCATTER_NAME ($(wc -l < "$out_scat_csv") lines) and $INV_NAME ($(wc -l < "$out_inv_csv") lines)"
done

rm -f "$tmp_scatter_list"
echo "Completed successfully for $DATASET."