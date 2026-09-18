import os
import csv
import argparse
import numpy as np
import cv2
import multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

def extract_gt_key(filename):
    """
    Example: 'depthT_S02951.npy' -> 'T_S02951'
    """
    name = Path(filename).stem
    if name.startswith('depth'):
        name = name[len('depth'):]
    return name

def extract_pred_key(filename):
    """
    Example: 'T_S02951.npy' -> 'T_S02951'
    """
    return Path(filename).stem

def load_point_gt_csv(csv_path):
    """
    Loads coordinate and depth ground truth from CSV.
    Expected CSV header: image_path,x,y,gt_depth_meters
    """
    point_map = {}
    with open(csv_path, mode='r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_path = row['image_path'].strip()
            data = {
                'x': int(round(float(row['x']))),
                'y': int(round(float(row['y']))),
                'gt_depth': float(row['gt_depth_meters'])
            }
            # Map by stem ('T_S02951'), base name ('T_S02951.png'), and raw path
            point_map[Path(raw_path).stem] = data
            point_map[Path(raw_path).name] = data
            point_map[raw_path] = data
    return point_map

def compute_metrics(gt, pred):
    """Computes standard depth metrics between valid GT and prediction arrays."""
    pred = np.maximum(pred, 1e-3)
    
    rmse = np.sqrt(np.mean((gt - pred) ** 2))
    mae = np.mean(np.abs(gt - pred))
    abs_rel = np.mean(np.abs(gt - pred) / gt)
    
    thresh = np.maximum((gt / pred), (pred / gt))
    d1 = np.mean(thresh < 1.25)
    
    return {'rmse': rmse, 'mae': mae, 'abs_rel': abs_rel, 'd1': d1}

def process_single_image(key, pred_path, gt_path, point_data):
    """Worker function to process a single image pair using point-based scaling."""
    pred = np.load(pred_path)
    gt = np.load(gt_path)
    
    if pred.shape != gt.shape:
        pred = pred.astype(np.float32)
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        
    valid_mask = (gt > 0.001) & np.isfinite(gt)
    if not np.any(valid_mask):
        return key, None, None, None
        
    pred_valid = pred[valid_mask]
    gt_valid = gt[valid_mask]
    
    # 1. Unscaled metrics
    m_unscaled = compute_metrics(gt_valid, pred_valid)
    
    # 2. Point-based scale factor calculation
    x = point_data['x']
    y = point_data['y']
    gt_point_depth = point_data['gt_depth']
    
    h, w = pred.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return key, None, None, None
        
    pred_point_depth = float(pred[y, x])
    if pred_point_depth <= 1e-3 or not np.isfinite(pred_point_depth):
        return key, None, None, None

    scale = gt_point_depth / (pred_point_depth + 1e-8)
    
    pred_valid_scaled = pred_valid * scale
    m_scaled = compute_metrics(gt_valid, pred_valid_scaled)
    
    return key, m_unscaled, m_scaled, scale

def evaluate_depth(pred_dir, gt_dir, csv_path, num_workers):
    point_map = load_point_gt_csv(csv_path)
    print(f"Indexed {len(point_map)} ground truth coordinate entries from {csv_path}")

    gt_files = [f for f in os.listdir(gt_dir) if f.endswith('.npy') and os.path.isfile(os.path.join(gt_dir, f))]
    gt_map = {extract_gt_key(f): os.path.join(gt_dir, f) for f in gt_files}
    print(f"Indexed {len(gt_map)} ground truth files from {gt_dir}")

    pred_files = [f for f in os.listdir(pred_dir) if f.endswith('.npy') and os.path.isfile(os.path.join(pred_dir, f))]
    
    tasks = []
    skipped_no_csv = 0
    skipped_no_gt = 0

    for pred_file in pred_files:
        key = extract_pred_key(pred_file)
        
        # Skip if missing in ground truth directory
        if key not in gt_map:
            skipped_no_gt += 1
            continue
            
        # Skip if missing in the CSV point ground truth
        if key not in point_map:
            skipped_no_csv += 1
            continue

        tasks.append((key, os.path.join(pred_dir, pred_file), gt_map[key], point_map[key]))
            
    if skipped_no_csv > 0:
        print(f"Skipped {skipped_no_csv} image(s) because they were not found in the CSV.")
    if skipped_no_gt > 0:
        print(f"Skipped {skipped_no_gt} image(s) because they had no matching ground truth .npy file.")

    if not tasks:
        print("\n[ERROR] Matched 0 files across predictions, ground truth, and CSV! Check your file keys.")
        return

    if num_workers is None:
        num_workers = min(multiprocessing.cpu_count(), len(tasks))
    
    print(f"\nStarting evaluation of {len(tasks)} matched files using {num_workers} processes...\n")
    print(f"{'Image Key':<20} | {'Unscaled (Metric) RMSE/AbsRel':<30} | {'Scaled (Relative) RMSE/AbsRel':<30} | {'Scale'}")
    print("-" * 105)
    
    unscaled_metrics = {'rmse': [], 'mae': [], 'abs_rel': [], 'd1': []}
    scaled_metrics = {'rmse': [], 'mae': [], 'abs_rel': [], 'd1': []}
    matched_count = 0

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_single_image, key, p_path, g_path, pt_data): key 
                   for key, p_path, g_path, pt_data in tasks}
        
        for future in as_completed(futures):
            key, m_unscaled, m_scaled, scale = future.result()
            
            if m_unscaled is None:
                continue
                
            for k in m_unscaled: 
                unscaled_metrics[k].append(m_unscaled[k])
                scaled_metrics[k].append(m_scaled[k])
                
            matched_count += 1
            print(f"{key:<20} | RMSE: {m_unscaled['rmse']:>5.2f}  AbsRel: {m_unscaled['abs_rel']:>5.3f} | RMSE: {m_scaled['rmse']:>5.2f}  AbsRel: {m_scaled['abs_rel']:>5.3f} | {scale:>5.2f}x")

    if matched_count == 0:
        print("\nNo valid pixels found across all matched images.")
        return

    print("\n" + "=" * 70)
    print(f"FINAL DATASET AVERAGES (n={matched_count})")
    print("=" * 70)
    print(f"{'Metric':<18} | {'Unscaled (Out-of-box)':<25} | {'Scaled (Relative)'}")
    print("-" * 70)
    
    for m, name in zip(['rmse', 'mae', 'abs_rel', 'd1'], 
                       ['RMSE (meters) ↓', 'MAE (meters) ↓', 'AbsRel ↓', 'Delta1 (d1) ↑']):
        unscaled_mean = np.mean(unscaled_metrics[m])
        scaled_mean = np.mean(scaled_metrics[m])
        print(f"{name:<18} | {unscaled_mean:<25.3f} | {scaled_mean:.3f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate predicted depth maps concurrently with single-point scaling.")
    
    parser.add_argument("--pred_dir", type=str, required=True, help="Prediction .npy directory")
    parser.add_argument("--gt_dir", type=str, required=True, help="Ground truth .npy directory")
    parser.add_argument("--csv_path", type=str, required=True, help="Path to CSV containing x, y, and gt_depth_meters")
    parser.add_argument("--workers", type=int, default=None, help="Number of CPU cores to use (defaults to all available)")
    
    args = parser.parse_args()
    evaluate_depth(args.pred_dir, args.gt_dir, args.csv_path, args.workers)
