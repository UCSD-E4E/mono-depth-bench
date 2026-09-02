import os
import torch
import numpy as np
from PIL import Image
import sys
import cv2
import math
import torch.multiprocessing as mp

sys.path.append(os.path.join(os.path.dirname(__file__), "/home/t.zhang.667/Documents/ml-depth-pro/src"))
import depth_pro

def worker(gpu_id, image_paths_chunk, output_dir):
    """
    Worker function to process a chunk of images on a specific GPU.
    """
    device = torch.device(f"cuda:{gpu_id}")
    print(f"[GPU {gpu_id}] Started: Processing {len(image_paths_chunk)} images.")

    # Load model and preprocessing transforms directly onto this specific GPU
    model, transform = depth_pro.create_model_and_transforms(device=device)
    model.eval()

    with torch.no_grad():
        for img_path in image_paths_chunk:
            
            # Load and preprocess an image
            image, _, f_px = depth_pro.load_rgb(img_path)
            image = transform(image)
            
            # Handle FP16 / FP32 mixing
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                prediction = model.infer(image, f_px=f_px)

            base_name = os.path.basename(img_path)
            name_without_ext = os.path.splitext(base_name)[0]
            
            save_path_img = os.path.join(output_dir, f"depth_{base_name}")
            save_path_npy = os.path.join(output_dir, f"{name_without_ext}.npy")

            # Extract depth map (in meters), move to CPU, and convert to numpy array
            depth_map = prediction["depth"].detach().cpu().numpy().squeeze()

            # Save the npy file directly using the base name
            np.save(save_path_npy, depth_map)
            
            depth_min = depth_map.min()
            depth_max = depth_map.max()
            
            # Invert normalization for visualization.
            # Since Depth Pro predicts metric depth (larger values = further away), 
            # this inversion ensures closer objects appear brighter, matching your original style.
            depth_normalized = (depth_max - depth_map) / (depth_max - depth_min + 1e-8)
            depth_visual = (depth_normalized * 255.0).astype(np.uint8)
            
            # Apply color map
            depth_color_bgr = cv2.applyColorMap(depth_visual, cv2.COLORMAP_INFERNO)
            
            # BGR to RGB
            depth_color_rgb = cv2.cvtColor(depth_color_bgr, cv2.COLOR_BGR2RGB)
            
            Image.fromarray(depth_color_rgb).save(save_path_img)
            
            print(f"[GPU {gpu_id}] Processed: {base_name}")

    print(f"[GPU {gpu_id}] Finished processing its chunk.")

def main():
    # CRITICAL: Use 'spawn' to prevent CUDA initialization errors across multiple processes
    mp.set_start_method('spawn', force=True)
    
    image_dir = "/home/t.zhang.667/Documents/seathru_dataset/D2-sub100/D2/linearPNG"
    output_dir = "/home/t.zhang.667/Documents/seathru_dataset_output/D2-sub100"
    os.makedirs(output_dir, exist_ok=True)

    # Get all valid image paths
    image_paths = [
        os.path.join(image_dir, f) for f in os.listdir(image_dir) 
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    # Detect GPUs (Should find all 4 4500 ada)
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        print("No GPUs found! Exiting.")
        return
        
    print(f"Found {len(image_paths)} images. Distributing across {num_gpus} GPUs...")

    # Split the list of image paths evenly across available GPUs
    chunk_size = math.ceil(len(image_paths) / num_gpus)
    chunks = [image_paths[i:i + chunk_size] for i in range(0, len(image_paths), chunk_size)]

    # Start a separate process for each GPU
    processes = []
    for gpu_id in range(min(num_gpus, len(chunks))):
        # repo_id is removed from the arguments as Depth Pro loads standard weights natively
        p = mp.Process(target=worker, args=(gpu_id, chunks[gpu_id], output_dir))
        p.start()
        processes.append(p)

    # Tell the main script to wait until all background processes are 100% finished
    for p in processes:
        p.join()

    print("Finished processing all images")

if __name__ == '__main__':
    main()
