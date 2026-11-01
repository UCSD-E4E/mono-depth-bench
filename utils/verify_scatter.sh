#!/usr/bin/env bash
# ==============================================================================
# verify_scatter.sh
#
# Verifies that for a given dataset and N:
#   1. Scatter and its inverse are strictly disjoint (0 overlapping files).
#   2. Scatter union Inverse exactly equals the original Dn (no missing/extra files).
#   3. Counts match: Scatter has N, Inv has Total - N.
#   4. Checks all 3 directory trees and CSV files in seathru_dataset_npy.
#
# Usage:
#   ./verify_scatter.sh <DATASET> <N>
#
# Example:
#   ./verify_scatter.sh D2 100
# ==============================================================================

set -euo pipefail

# Text formatting
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
BOLD='\033[1m'
NC='\033[0m'

if [ $# -lt 2 ]; then
    echo -e "${RED}Usage: $0 <DATASET> <N>${NC}"
    echo "Example: $0 D2 100"
    exit 1
fi

DATASET="$1"
N="$2"

BASE_DIR="${BASE_DIR:-/home/t.zhang.667/Documents}"
SEATHRU_DIR="$BASE_DIR/seathru_dataset"
NPY_DIR="$BASE_DIR/seathru_dataset_npy"
OUTPUT_DIR="$BASE_DIR/seathru_dataset_output"

SCATTER_NAME="${DATASET}-scatter${N}"
INV_NAME="${DATASET}-scatter${N}-inv"

echo -e "${BOLD}${BLUE}================================================================${NC}"
echo -e "${BOLD}${BLUE}Verifying Scatter Split for: ${DATASET} (N=${N})${NC}"
echo -e "  Scatter : ${SCATTER_NAME}"
echo -e "  Inverse : ${INV_NAME}"
echo -e "${BOLD}${BLUE}================================================================${NC}"

FAIL_COUNT=0
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

# Helper function to check two file sets against original
# check_disjoint_and_union <label> <orig_list_file> <scat_list_file> <inv_list_file> [expected_scat_count]
check_disjoint_and_union() {
    local label="$1"
    local f_orig="$2"
    local f_scat="$3"
    local f_inv="$4"
    local expected_scat="${5:-}"

    local n_orig n_scat n_inv
    n_orig=$(wc -l < "$f_orig" | tr -d ' ')
    n_scat=$(wc -l < "$f_scat" | tr -d ' ')
    n_inv=$(wc -l < "$f_inv" | tr -d ' ')

    local has_error=0

    # 1. Overlap (Intersection)
    local overlap_file="$TMP_DIR/overlap.txt"
    comm -12 <(sort "$f_scat") <(sort "$f_inv") > "$overlap_file"
    local n_overlap
    n_overlap=$(wc -l < "$overlap_file" | tr -d ' ')

    # 2. Union vs Original
    local union_file="$TMP_DIR/union.txt"
    sort -u "$f_scat" "$f_inv" > "$union_file"

    local missing_file="$TMP_DIR/missing.txt"
    local extra_file="$TMP_DIR/extra.txt"
    comm -23 <(sort "$f_orig") "$union_file" > "$missing_file"
    comm -13 <(sort "$f_orig") "$union_file" > "$extra_file"

    local n_missing n_extra
    n_missing=$(wc -l < "$missing_file" | tr -d ' ')
    n_extra=$(wc -l < "$extra_file" | tr -d ' ')

    # 3. Report
    if [ "$n_overlap" -ne 0 ]; then
        echo -e "  ${RED}[FAIL] ${label}: Scatter and Inverse share ${n_overlap} files! (Must be 0)${NC}"
        head -n 5 "$overlap_file" | sed 's/^/         Overlap sample: /'
        has_error=1
    fi

    if [ "$n_missing" -ne 0 ]; then
        echo -e "  ${RED}[FAIL] ${label}: ${n_missing} files missing from union!${NC}"
        head -n 5 "$missing_file" | sed 's/^/         Missing sample: /'
        has_error=1
    fi

    if [ "$n_extra" -ne 0 ]; then
        echo -e "  ${RED}[FAIL] ${label}: ${n_extra} unexpected extra files in union!${NC}"
        head -n 5 "$extra_file" | sed 's/^/         Extra sample: /'
        has_error=1
    fi

    if [ -n "$expected_scat" ] && [ "$n_scat" -ne "$expected_scat" ]; then
        echo -e "  ${RED}[FAIL] ${label}: Scatter count (${n_scat}) != expected (${expected_scat})${NC}"
        has_error=1
    fi

    if [ "$has_error" -eq 0 ]; then
        echo -e "  ${GREEN}[PASS]${NC} ${label}:"
        echo -e "         Counts: scatter=${n_scat} + inverse=${n_inv} == original=${n_orig}"
        echo -e "         Overlap: 0 files | Missing: 0 files | Extra: 0 files"
    else
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

# ------------------------------------------------------------------------------
# 1. Check seathru_dataset
# ------------------------------------------------------------------------------
echo -e "\n${BOLD}[1/3] Checking seathru_dataset...${NC}"

# 1a. linearPNG
f_orig_png="$TMP_DIR/seathru_orig_png.txt"
f_scat_png="$TMP_DIR/seathru_scat_png.txt"
f_inv_png="$TMP_DIR/seathru_inv_png.txt"

find "$SEATHRU_DIR/$DATASET/$DATASET/linearPNG" -maxdepth 1 -name "*.png" -printf "%f\n" > "$f_orig_png" 2>/dev/null || true
find "$SEATHRU_DIR/$SCATTER_NAME/$DATASET/linearPNG" -maxdepth 1 -name "*.png" -printf "%f\n" > "$f_scat_png" 2>/dev/null || true
find "$SEATHRU_DIR/$INV_NAME/$DATASET/linearPNG" -maxdepth 1 -name "*.png" -printf "%f\n" > "$f_inv_png" 2>/dev/null || true

check_disjoint_and_union "seathru_dataset (linearPNG images)" "$f_orig_png" "$f_scat_png" "$f_inv_png" "$N"

# 1b. Depth (.tif)
DEPTH_DIRNAME="depth"
if [ -d "$SEATHRU_DIR/$DATASET/$DATASET/depth_resized" ]; then
    DEPTH_DIRNAME="depth_resized"
fi

f_orig_tif="$TMP_DIR/seathru_orig_tif.txt"
f_scat_tif="$TMP_DIR/seathru_scat_tif.txt"
f_inv_tif="$TMP_DIR/seathru_inv_tif.txt"

find "$SEATHRU_DIR/$DATASET/$DATASET/$DEPTH_DIRNAME" -maxdepth 1 -name "*.tif" -printf "%f\n" > "$f_orig_tif" 2>/dev/null || true
find "$SEATHRU_DIR/$SCATTER_NAME/$DATASET/$DEPTH_DIRNAME" -maxdepth 1 -name "*.tif" -printf "%f\n" > "$f_scat_tif" 2>/dev/null || true
find "$SEATHRU_DIR/$INV_NAME/$DATASET/$DEPTH_DIRNAME" -maxdepth 1 -name "*.tif" -printf "%f\n" > "$f_inv_tif" 2>/dev/null || true

check_disjoint_and_union "seathru_dataset ($DEPTH_DIRNAME tif)" "$f_orig_tif" "$f_scat_tif" "$f_inv_tif"

# ------------------------------------------------------------------------------
# 2. Check seathru_dataset_npy
# ------------------------------------------------------------------------------
echo -e "\n${BOLD}[2/3] Checking seathru_dataset_npy...${NC}"

# 2a. depth (.npy)
f_orig_npy="$TMP_DIR/npy_orig_depth.txt"
f_scat_npy="$TMP_DIR/npy_scat_depth.txt"
f_inv_npy="$TMP_DIR/npy_inv_depth.txt"

find "$NPY_DIR/$DATASET/$DATASET/depth" -maxdepth 1 -name "*.npy" -printf "%f\n" > "$f_orig_npy" 2>/dev/null || true
find "$NPY_DIR/$SCATTER_NAME/$DATASET/depth" -maxdepth 1 -name "*.npy" -printf "%f\n" > "$f_scat_npy" 2>/dev/null || true
find "$NPY_DIR/$INV_NAME/$DATASET/depth" -maxdepth 1 -name "*.npy" -printf "%f\n" > "$f_inv_npy" 2>/dev/null || true

check_disjoint_and_union "seathru_dataset_npy (depth npy)" "$f_orig_npy" "$f_scat_npy" "$f_inv_npy"

# 2b. CSV files
shopt -s nullglob
csv_files=("$NPY_DIR/$DATASET"/*.csv)
shopt -u nullglob

for orig_csv in "${csv_files[@]}"; do
    csv_name=$(basename "$orig_csv")
    scat_csv="$NPY_DIR/$SCATTER_NAME/$csv_name"
    inv_csv="$NPY_DIR/$INV_NAME/$csv_name"

    if [ ! -f "$scat_csv" ] || [ ! -f "$inv_csv" ]; then
        echo -e "  ${RED}[FAIL] CSV file $csv_name missing in scatter or inv directory!${NC}"
        FAIL_COUNT=$((FAIL_COUNT + 1))
        continue
    fi

    # Check header match
    orig_header=$(head -n 1 "$orig_csv")
    scat_header=$(head -n 1 "$scat_csv")
    inv_header=$(head -n 1 "$inv_csv")

    if [ "$orig_header" != "$scat_header" ] || [ "$orig_header" != "$inv_header" ]; then
        echo -e "  ${RED}[FAIL] CSV header mismatch in $csv_name!${NC}"
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi

    # Extract image_path rows (skip header)
    f_orig_csv_rows="$TMP_DIR/csv_orig_${csv_name}.txt"
    f_scat_csv_rows="$TMP_DIR/csv_scat_${csv_name}.txt"
    f_inv_csv_rows="$TMP_DIR/csv_inv_${csv_name}.txt"

    awk -F',' 'NR > 1 {print $1}' "$orig_csv" > "$f_orig_csv_rows"
    awk -F',' 'NR > 1 {print $1}' "$scat_csv" > "$f_scat_csv_rows"
    awk -F',' 'NR > 1 {print $1}' "$inv_csv" > "$f_inv_csv_rows"

    check_disjoint_and_union "seathru_dataset_npy CSV ($csv_name rows)" \
        "$f_orig_csv_rows" "$f_scat_csv_rows" "$f_inv_csv_rows"
done

# ------------------------------------------------------------------------------
# 3. Check seathru_dataset_output
# ------------------------------------------------------------------------------
echo -e "\n${BOLD}[3/3] Checking seathru_dataset_output...${NC}"

f_orig_out="$TMP_DIR/out_orig.txt"
f_scat_out="$TMP_DIR/out_scat.txt"
f_inv_out="$TMP_DIR/out_inv.txt"

find "$OUTPUT_DIR/$DATASET" -maxdepth 1 -type f -printf "%f\n" > "$f_orig_out" 2>/dev/null || true
find "$OUTPUT_DIR/$SCATTER_NAME" -maxdepth 1 -type f -printf "%f\n" > "$f_scat_out" 2>/dev/null || true
find "$OUTPUT_DIR/$INV_NAME" -maxdepth 1 -type f -printf "%f\n" > "$f_inv_out" 2>/dev/null || true

check_disjoint_and_union "seathru_dataset_output (flat files)" "$f_orig_out" "$f_scat_out" "$f_inv_out"

# ------------------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------------------
echo -e "\n${BOLD}${BLUE}================================================================${NC}"
if [ "$FAIL_COUNT" -eq 0 ]; then
    echo -e "${BOLD}${GREEN}ALL CHECKS PASSED!${NC}"
    echo -e "${GREEN}Scatter and Inverse are strictly disjoint, and their union perfectly recreates ${DATASET}.${NC}"
    exit 0
else
    echo -e "${BOLD}${RED}VERIFICATION FAILED: ${FAIL_COUNT} test(s) failed!${NC}"
    exit 1
fi

