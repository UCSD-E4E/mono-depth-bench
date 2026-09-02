import os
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

def compute_metrics(gt, pred):
    """Computes standard depth metrics between valid GT and prediction arrays."""
    pred = np.maximum(pred, 1e-3)
    
    rmse = np.sqrt(np.mean((gt - pred) ** 2))
    mae = np.mean(np.abs(gt - pred))
    abs_rel = np.mean(np.abs(gt - pred) / gt)
    
    thresh = np.maximum((gt / pred), (pred / gt))
    d1 = np.mean(thresh < 1.25)
    
    return {'rmse': rmse, 'mae': mae, 'abs_rel': abs_rel, 'd1': d1}

def process_single_image(key, pred_path, gt_path):
    """Worker function to process a single image pair."""
    pred = np.load(pred_path)
    gt = np.load(gt_path)
    
    if pred.shape != gt.shape:
        pred = pred.astype(np.float32)
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        
    valid_mask = (gt > 0.001) & np.isfinite(gt)
    if not np.any(valid_mask):
        return key, None, None, None  # Indicate invalid/empty mask
        
    pred_valid = pred[valid_mask]
    gt_valid = gt[valid_mask]
    
    # 1. Unscaled
    m_unscaled = compute_metrics(gt_valid, pred_valid)
    
    # 2. Scaled
    scale = np.median(gt_valid) / (np.median(pred_valid) + 1e-8)
    pred_valid_scaled = pred_valid * scale
    m_scaled = compute_metrics(gt_valid, pred_valid_scaled)
    
    return key, m_unscaled, m_scaled, scale

def evaluate_depth(pred_dir, gt_dir, num_workers):
    # 1. Map Ground Truth files
    gt_files = [f for f in os.listdir(gt_dir) if f.endswith('.npy') and os.path.isfile(os.path.join(gt_dir, f))]
    gt_map = {extract_gt_key(f): os.path.join(gt_dir, f) for f in gt_files}
    
    print(f"Indexed {len(gt_map)} ground truth files from {gt_dir}")

    # 2. Find prediction files
    pred_files = [f for f in os.listdir(pred_dir) if f.endswith('.npy') and os.path.isfile(os.path.join(pred_dir, f))]
    
    # 3. Build task list
    tasks = []
    for pred_file in pred_files:
        key = extract_pred_key(pred_file)
        if key in gt_map:
            tasks.append((key, os.path.join(pred_dir, pred_file), gt_map[key]))
            
    if not tasks:
        print("\n[ERROR] Matched 0 files! Check your keys.")
        return

    # Determine optimal worker count
    if num_workers is None:
        num_workers = min(multiprocessing.cpu_count(), len(tasks))
    
    print(f"Starting evaluation of {len(tasks)} files using {num_workers} processes...\n")
    print(f"{'Image Key':<20} | {'Unscaled (Metric) RMSE/AbsRel':<30} | {'Scaled (Relative) RMSE/AbsRel':<30} | {'Scale'}")
    print("-" * 105)
    
    unscaled_metrics = {'rmse': [], 'mae': [], 'abs_rel': [], 'd1': []}
    scaled_metrics = {'rmse': [], 'mae': [], 'abs_rel': [], 'd1': []}
    matched_count = 0

    # 4. Execute in parallel
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit all tasks to the process pool
        futures = {executor.submit(process_single_image, key, p_path, g_path): key for key, p_path, g_path in tasks}
        
        # Process results as they complete
        for future in as_completed(futures):
            key, m_unscaled, m_scaled, scale = future.result()
            
            if m_unscaled is None:
                continue # Skipped due to no valid pixels in GT mask
                
            for k in m_unscaled: 
                unscaled_metrics[k].append(m_unscaled[k])
                scaled_metrics[k].append(m_scaled[k])
                
            matched_count += 1
            print(f"{key:<20} | RMSE: {m_unscaled['rmse']:>5.2f}  AbsRel: {m_unscaled['abs_rel']:>5.3f} | RMSE: {m_scaled['rmse']:>5.2f}  AbsRel: {m_scaled['abs_rel']:>5.3f} | {scale:>5.2f}x")

    # Aggregate total dataset accuracy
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
    parser = argparse.ArgumentParser(description="Evaluate predicted depth maps concurrently.")
    
    parser.add_argument("--pred_dir", type=str, required=True, help="Prediction .npy directory")
    parser.add_argument("--gt_dir", type=str, required=True, help="Ground truth .npy directory")
    parser.add_argument("--workers", type=int, default=None, help="Number of CPU cores to use (defaults to all available)")
    
    args = parser.parse_args()
    evaluate_depth(args.pred_dir, args.gt_dir, args.workers)
