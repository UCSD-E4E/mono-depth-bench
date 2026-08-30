import os
import sys
import argparse
import torch
import torch.multiprocessing as mp
import torch.distributed as dist
from torchvision import transforms
from PIL import Image
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "./depth-anything-3/src"))
from depth_anything_3.api import DepthAnything3
from train_mlp import ScalePredictorNet

def worker(rank, world_size, args):
    """Worker process executed on GPU `rank`."""
    # Set master address and port for process group communication
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=rank)

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    # Rank 0 creates output directory safely
    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
    dist.barrier()  # Synchronize workers

    # Load models onto this process's GPU
    repo_id = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
    if rank == 0:
        print(f"Loading DA3 model ({repo_id}) across {world_size} GPUs...")

    da3 = DepthAnything3.from_pretrained(repo_id).to(device=device)
    da3.eval()

    scale_net = ScalePredictorNet().to(device)
    scale_net.load_state_dict(torch.load(args.scale_net_path, map_location=device))
    scale_net.eval()

    resnet_transforms = transforms.Compose([
        transforms.Resize((1024, 1024)),  # TODO double check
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

            # Step A: Get raw relative depth from DA3
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                da3_out = da3.inference(image=[img_path], process_res=2016)
            raw_depth = da3_out.depth[0]

            # Step B: Predict metric scale factor s
            pil_img = Image.open(img_path).convert('RGB')
            resnet_img = resnet_transforms(pil_img).unsqueeze(0).to(device)
            predicted_scale = scale_net(resnet_img).item()

            # Step C: Compute Absolute Metric Depth (in meters)
            metric_depth = raw_depth * predicted_scale

            # Save result array
            out_file = os.path.join(args.output_dir, f"{name_no_ext}.npy")
            np.save(out_file, metric_depth)

            if (i + 1) % 10 == 0 or (i + 1) == len(rank_image_paths):
                print(f"[GPU {rank}] Processed {i + 1}/{len(rank_image_paths)} images | Last Scale: {predicted_scale:.3f}x")

    dist.barrier()
    if rank == 0:
        print("\nAll GPUs finished inference successfully!")

    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Multi-GPU Metric Depth Inference using mp.spawn")
    parser.add_argument("--image_dir", type=str, required=True, help="Input directory of images")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for .npy metric maps")
    parser.add_argument("--scale_net_path", type=str, default="best_scale_net.pth", help="Path to trained scale_net weights")
    parser.add_argument("--num_gpus", type=int, default=None, help="Number of GPUs to use (defaults to all available)")
    args = parser.parse_args()

    world_size = args.num_gpus if args.num_gpus is not None else torch.cuda.device_count()
    if world_size < 1:
        raise RuntimeError("No GPUs detected on this machine.")

    print(f"Spawning {world_size} worker processes...")
    mp.spawn(worker, args=(world_size, args), nprocs=world_size, join=True)


if __name__ == '__main__':
    main()
