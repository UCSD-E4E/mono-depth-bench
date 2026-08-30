import os
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms, models
from PIL import Image

class SinglePointDepthDataset(Dataset):
    def __init__(self, csv_file, img_dir, npy_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.npy_dir = npy_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        filename = row['image_path']
        img_path = os.path.join(self.img_dir, filename)
        
        # Replace image extension with .npy
        name_only = os.path.splitext(filename)[0]
        npy_path = os.path.join(self.npy_dir, name_only + '.npy')

        x_gt_orig, y_gt_orig = int(row['x']), int(row['y'])
        gt_depth = float(row['gt_depth_meters'])

        image_pil = Image.open(img_path).convert('RGB')
        orig_w, orig_h = image_pil.size

        if self.transform:
            model_img = self.transform(image_pil)
        else:
            model_img = transforms.ToTensor()(image_pil)

        # Load the pre-computed DA3 depth map
        raw_depth = np.load(npy_path)
        curr_h, curr_w = raw_depth.shape

        # Scale the (x, y) coordinates to match the DA3 depth map perfectly
        x_gt = int(x_gt_orig * (curr_w / orig_w))
        y_gt = int(y_gt_orig * (curr_h / orig_h))
        
        # Extract 5x5 patch
        y_min, y_max = max(0, y_gt - 2), min(raw_depth.shape[0], y_gt + 3)
        x_min, x_max = max(0, x_gt - 2), min(raw_depth.shape[1], x_gt + 3)
        patch = raw_depth[y_min:y_max, x_min:x_max]

        # Calculate the median value from the patch
        if patch.size > 0:
            raw_val = float(np.median(patch))
        else:
            raw_val = 1.0

        return {
            'model_img': model_img,
            'raw_val': torch.tensor(raw_val, dtype=torch.float32),
            'gt_depth': torch.tensor(gt_depth, dtype=torch.float32)
        }

class ScalePredictorNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.convnext_large(weights=models.ConvNeXt_Large_Weights.DEFAULT)
        self.backbone.classifier[2] = nn.Identity()
        self.mlp = nn.Sequential(
            nn.Linear(1536, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Softplus()
        )

    def forward(self, x):
        features = self.backbone(x)
        scale = self.mlp(features)
        return scale

def setup_ddp(rank, world_size):
    """Initializes the distributed process group."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=rank)
    torch.cuda.set_device(rank)

def cleanup_ddp():
    """Destroys the process group."""
    dist.destroy_process_group()

def train_worker(rank, world_size, args):
    """The training loop executed by each GPU independently."""
    setup_ddp(rank, world_size)
    device = torch.device(f"cuda:{rank}")
    is_master = rank == 0

    high_res_transforms = transforms.Compose([
        transforms.Resize((1024, 1024), interpolation=transforms.InterpolationMode.BICUBIC),  # TODO double check size
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    full_dataset = SinglePointDepthDataset(args.csv, args.image_dir, args.npy_dir, transform=high_res_transforms)

    generator = torch.Generator().manual_seed(42)
    train_size = int(0.85 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    batch_size_per_gpu = args.batch_size // world_size

    train_loader = DataLoader(train_dataset, batch_size=batch_size_per_gpu, sampler=train_sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size_per_gpu, sampler=val_sampler, num_workers=4, pin_memory=True)

    model = ScalePredictorNet().to(device)
    model = DDP(model, device_ids=[rank])

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.L1Loss()

    best_val_loss = float('inf')

    if is_master:
        print(f"\n--- Starting DDP Training across {world_size} GPUs ---")

    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        
        train_loss = torch.zeros(1).to(device)
        samples_processed = torch.zeros(1).to(device)

        for batch in train_loader:
            model_imgs = batch['model_img'].to(device)
            gt_depths = batch['gt_depth'].to(device)
            raw_vals = batch['raw_val'].to(device)
            current_batch_size = model_imgs.size(0)

            optimizer.zero_grad()
            
            # Forward pass: ConvNeXt + MLP
            pred_scales = model(model_imgs).squeeze(-1)
            
            # Apply scale to the offline extracted DA3 raw value
            pred_metric_vals = raw_vals * pred_scales
            
            # Compute loss and backpropagate
            loss_batch = criterion(pred_metric_vals, gt_depths)
            loss_batch.backward()
            optimizer.step()

            # Accumulate metrics
            train_loss += loss_batch.item() * current_batch_size
            samples_processed += current_batch_size

        scheduler.step()

        # Synchronize train metrics
        dist.all_reduce(train_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(samples_processed, op=dist.ReduceOp.SUM)
        avg_train_loss = (train_loss / samples_processed).item()

        # Validation Phase
        model.eval()
        val_loss = torch.zeros(1).to(device)
        val_samples = torch.zeros(1).to(device)

        with torch.no_grad():
            for batch in val_loader:
                model_imgs = batch['model_img'].to(device)
                gt_depths = batch['gt_depth'].to(device)
                raw_vals = batch['raw_val'].to(device)
                current_batch_size = model_imgs.size(0)

                pred_scales = model(model_imgs).squeeze(-1)
                pred_metric_vals = raw_vals * pred_scales
                
                v_loss = criterion(pred_metric_vals, gt_depths)
                
                val_loss += v_loss.item() * current_batch_size
                val_samples += current_batch_size

        # Synchronize validation metrics
        dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_samples, op=dist.ReduceOp.SUM)
        avg_val_loss = (val_loss / val_samples).item() if val_samples.item() > 0 else 0.0

        if is_master:
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] | LR: {scheduler.get_last_lr()[0]:.2e} | Train MAE: {avg_train_loss:.4f}m | Val MAE: {avg_val_loss:.4f}m")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.module.state_dict(), args.save_path)
                print(f" --> Saved best checkpoint to {args.save_path}")

    cleanup_ddp()

def main():
    parser = argparse.ArgumentParser(description="DDP High-Res Scale Predictor")
    parser.add_argument("--csv", type=str, required=True, help="Path to annotations.csv")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing images")
    parser.add_argument("--npy_dir", type=str, required=True, help="Directory containing precomputed .npy DA3 depths")
    parser.add_argument("--epochs", type=int, default=300, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Total batch size across ALL GPUs combined")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--save_path", type=str, default="best_scale_net.pth", help="Model checkpoint path")
    args = parser.parse_args()

    world_size = torch.cuda.device_count()
    if world_size < 2:
        print("DDP requires at least 2 GPUs. Found less than 2. Aborting.")
        return

    # Spawns 'world_size' number of processes (one for each GPU)
    mp.spawn(train_worker, args=(world_size, args), nprocs=world_size, join=True)

if __name__ == '__main__':
    # Required for multiprocessing in PyTorch
    os.environ['OMP_NUM_THREADS'] = '1'
    main()
