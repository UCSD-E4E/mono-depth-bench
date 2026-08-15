import os
import torch
import numpy as np
from PIL import Image
import sys
import cv2

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from depth_anything_3.api import DepthAnything3

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    repo_id = "depth-anything/DA3NESTED-GIANT-LARGE-1.1" 
    print(f"Loading {repo_id}...")
    model = DepthAnything3.from_pretrained(repo_id).to(device=device)
    model.eval()

    image_dir = "<input dir>"
    output_dir = "<output dir>"
    os.makedirs(output_dir, exist_ok=True)

    image_paths = [
        os.path.join(image_dir, f) for f in os.listdir(image_dir) 
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    print(f"Found {len(image_paths)} images. Starting inference...")

    # Process images
    with torch.no_grad():
        for img_path in image_paths:
            # Handle FP16 / FP32 mixing
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                prediction = model.inference(image=[img_path], process_res=2016)

            base_name = os.path.basename(img_path)
            name_without_ext = os.path.splitext(base_name)[0]
            save_path = os.path.join(output_dir, f"depth_{base_name}")

            depth_map = prediction.depth[0]

            np.save(os.path.join(output_dir, f"{name_without_ext}.npy"), depth_map)
            
            depth_min = depth_map.min()
            depth_max = depth_map.max()
            
            # Invert normalization
            depth_normalized = (depth_max - depth_map) / (depth_max - depth_min + 1e-8)
            depth_visual = (depth_normalized * 255.0).astype(np.uint8)
            
            # Apply color map
            depth_color_bgr = cv2.applyColorMap(depth_visual, cv2.COLORMAP_INFERNO)
            
            # BGR to RGB
            depth_color_rgb = cv2.cvtColor(depth_color_bgr, cv2.COLOR_BGR2RGB)
            
            Image.fromarray(depth_color_rgb).save(save_path)
            
            print(f"Processed: {base_name}")

    print("Finished processing all images.")

if __name__ == '__main__':
    main()
