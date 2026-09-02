import os
import sys
import argparse
import torch
import torch.multiprocessing as mp
import torch.distributed as dist
from torchvision import transforms
from PIL import Image
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "/home/t.zhang.667/Documents/ml-depth-pro/src"))
import depth_pro

from train_mlp import ScalePredictorNet

def worker(rank, world_size, args):
    """Worker process executed on GPU `rank`."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    # CRITICAL FIX: Set the CUDA device BEFORE initializing the process group
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    
    # Initialize process group
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    # Rank 0 creates output directory safely
    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        
    # CRITICAL FIX: Explicitly pass device_ids to the barrier to prevent hanging
    dist.barrier(device_ids=[rank])  

    # Load Depth Pro onto this process's GPU
    if rank == 0:
        print(f"Loading Depth Pro model across {world_size} GPUs...")

    depth_pro_model, depth_pro_transform = depth_pro.create_model_and_transforms(device=device)
    depth_pro_model.eval()

    # Load trained Scale Predictor MLP
    scale_net = ScalePredictorNet().to(device)
    scale_net.load_state_dict(torch.load(args.scale_net_path, map_location=device))
    scale_net.eval()

    mlp_transforms = transforms.Compose([
        transforms.Resize((1024, 1024), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Gather & slice image list across GPUs
    all_image_paths = sorted([
        os.path.join(args.image_dir, f) for f in os.listdir(args.image_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])
    rank_image_paths = all_image_paths[rank::world_size]

    if rank == 0:
        print(f"Total images: {len(all_image_paths)} | ~{len(rank_image_paths)} images/GPU")

    # Run inference
    with torch.no_grad():
        for i, img_path in enumerate(rank_image_paths):
            base_name = os.path.basename(img_path)
            name_no_ext, _ = os.path.splitext(base_name)

            # Step A: Get raw depth from Depth Pro
            dp_img, _, f_px = depth_pro.load_rgb(img_path)
            dp_tensor = depth_pro_transform(dp_img).to(device)

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                prediction = depth_pro_model.infer(dp_tensor, f_px=f_px)
            
            # Extract depth array to CPU numpy immediately
            raw_depth = prediction["depth"].detach().cpu().numpy().squeeze()

            # Step B: Predict metric scale factor s
            pil_img = Image.open(img_path).convert('RGB')
            mlp_img = mlp_transforms(pil_img).unsqueeze(0).to(device)
            predicted_scale = scale_net(mlp_img).item()

            # Step C: Compute Absolute Metric Depth
            metric_depth = raw_depth * predicted_scale

            # Save result array
            out_file = os.path.join(args.output_dir, f"{name_no_ext}.npy")
            np.save(out_file, metric_depth)

            if (i + 1) % 10 == 0 or (i + 1) == len(rank_image_paths):
                print(f"[GPU {rank}] Processed {i + 1}/{len(rank_image_paths)} images | Last Scale: {predicted_scale:.3f}x")

    # CRITICAL FIX: Pass device_ids to closing barrier
    dist.barrier(device_ids=[rank])
    
    if rank == 0:
        print("\nAll GPUs finished inference successfully!")

    dist.destroy_process_group()

def main():
    parser = argparse.ArgumentParser(description="Multi-GPU Metric Depth Inference using mp.spawn")
    parser.add_argument("--image_dir", type=str, required=True, help="Input directory of images")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for .npy metric maps")
    parser.add_argument("--scale_net_path", type=str, default="best_scale_net_depthpro.pth", help="Path to trained scale_net weights")
    parser.add_argument("--num_gpus", type=int, default=None, help="Number of GPUs to use (defaults to all available)")
    args = parser.parse_args()

    world_size = args.num_gpus if args.num_gpus is not None else torch.cuda.device_count()
    if world_size < 1:
        raise RuntimeError("No GPUs detected on this machine.")

    print(f"Spawning {world_size} worker processes...")
    mp.spawn(worker, args=(world_size, args), nprocs=world_size, join=True)


if __name__ == '__main__':
    main()
