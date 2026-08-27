import os
import argparse
import numpy as np
import cv2
from pathlib import Path

def extract_gt_key(filename):
    """
    Example: 'depthT_S02951.npy' -> 'T_S02951'
    """
    name = Path(filename).stem  # Removes .npy -> 'depthT_S02951'
    if name.startswith('depth'):
        name = name[len('depth'):]  # Removes 'depth' -> 'T_S02951'
    return name

def extract_pred_key(filename):
    """
    Example: 'T_S02951.npy' -> 'T_S02951'
    """
    return Path(filename).stem  # Simply removes the .npy extension

def compute_metrics(gt, pred):
    """Computes standard depth metrics between valid GT and prediction arrays."""
    rmse = np.sqrt(np.mean((gt - pred) ** 2))
    mae = np.mean(np.abs(gt - pred))
    abs_rel = np.mean(np.abs(gt - pred) / gt)
    
    thresh = np.maximum((gt / pred), (pred / gt))
    d1 = np.mean(thresh < 1.25)
    
    return {'rmse': rmse, 'mae': mae, 'abs_rel': abs_rel, 'd1': d1}

def evaluate_depth(pred_dir, gt_dir):
    # 1. Map Ground Truth files using extracted key
    gt_files = [f for f in os.listdir(gt_dir) if f.endswith('.npy')]
    gt_map = {extract_gt_key(f): os.path.join(gt_dir, f) for f in gt_files}
    
    print(f"Indexed {len(gt_map)} ground truth files from {gt_dir}")

    # 2. Find prediction files
    pred_files = [f for f in os.listdir(pred_dir) if f.endswith('.npy')]
    
    unscaled_metrics = {'rmse': [], 'mae': [], 'abs_rel': [], 'd1': []}
    scaled_metrics = {'rmse': [], 'mae': [], 'abs_rel': [], 'd1': []}
    
    print(f"\n{'Image Key':<20} | {'Unscaled (Metric) RMSE/AbsRel':<30} | {'Scaled (Relative) RMSE/AbsRel':<30} | {'Scale'}")
    print("-" * 105)
    
    matched_count = 0

    for pred_file in pred_files:
        key = extract_pred_key(pred_file)
        
        if key not in gt_map:
            continue
            
        gt_path = gt_map[key]
        pred_path = os.path.join(pred_dir, pred_file)
        
        pred = np.load(pred_path)
        gt = np.load(gt_path)
        
        # Resize prediction to GT dimensions if needed
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            
        # Mask invalid GT pixels (ignore 0s, NaNs, and Infs)
        valid_mask = (gt > 0.001) & np.isfinite(gt)
        if not np.any(valid_mask):
            continue
            
        pred_valid = pred[valid_mask]
        gt_valid = gt[valid_mask]
        
        # --- 1. Unscaled (Out-of-the-box Metric Depth) ---
        m_unscaled = compute_metrics(gt_valid, pred_valid)
        for k in m_unscaled: unscaled_metrics[k].append(m_unscaled[k])
        
        # --- 2. Scaled (Relative Depth via Median Scaling) ---
        scale = np.median(gt_valid) / (np.median(pred_valid) + 1e-8)
        pred_valid_scaled = pred_valid * scale
        
        m_scaled = compute_metrics(gt_valid, pred_valid_scaled)
        for k in m_scaled: scaled_metrics[k].append(m_scaled[k])
        
        matched_count += 1
        print(f"{key:<20} | RMSE: {m_unscaled['rmse']:>5.2f}  AbsRel: {m_unscaled['abs_rel']:>5.3f} | RMSE: {m_scaled['rmse']:>5.2f}  AbsRel: {m_scaled['abs_rel']:>5.3f} | {scale:>5.2f}x")

    if matched_count == 0:
        print("\n[ERROR] Still matched 0 files! Sample key comparison:")
        if pred_files:
            print(f" - Prediction key sample: '{extract_pred_key(pred_files[0])}' from '{pred_files[0]}'")
        if gt_files:
            print(f" - Ground Truth key sample: '{extract_gt_key(gt_files[0])}' from '{gt_files[0]}'")
        return

    # Aggregate total dataset accuracy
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
    parser = argparse.ArgumentParser(description="Evaluate predicted depth maps against ground truth.")
    
    # Define command-line arguments
    parser.add_argument(
        "--pred_dir", 
        type=str, 
        required=True, 
        help="Path to the directory containing prediction .npy files"
    )
    parser.add_argument(
        "--gt_dir", 
        type=str, 
        required=True, 
        help="Path to the directory containing ground truth .npy files"
    )
    
    args = parser.parse_args()
    
    evaluate_depth(args.pred_dir, args.gt_dir)
    
