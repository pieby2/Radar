"""
Standalone Training Script for Radar-Camera Fusion
===================================================
Converted from train_nuscenes.ipynb with added features:
  - Command-line arguments for all hyperparameters
  - Experiment naming and organized result saving
  - Standard depth metrics (RMSE, MAE, AbsRel, SqRel, δ₁, δ₂, δ₃)
  - Fusion type selection (concat / cross_attention)
  - Radar feature selection (3 / 6 channels)
  - Camera-only baseline mode
  - Cosine annealing learning rate scheduler

Usage:
    # Full model: 6-feature radar + cross-attention
    python train.py --data_dir /path/to/data --experiment_name full_model \\
                    --fusion_type cross_attention --radar_features 6

    # Legacy model: 3-feature radar + concat
    python train.py --data_dir /path/to/data --experiment_name legacy \\
                    --fusion_type concat --radar_features 3

    # Camera-only baseline
    python train.py --data_dir /path/to/data --experiment_name camera_only \\
                    --no_radar
                    
For Kaggle:
    python train.py --data_dir /kaggle/input/your-dataset \\
                    --output_dir /kaggle/working/results \\
                    --experiment_name full_model
"""

import os
import sys
import json
import copy
import argparse
import datetime
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from dataset_nuscenes import DepthDatasetNuscenes
from model import RadarCamModel
from loss import custom_loss, depth_loss
from metrics import compute_depth_metrics, MetricsAccumulator, format_metrics


def parse_args():
    parser = argparse.ArgumentParser(description='Train Radar-Camera Fusion Model')
    
    # Dataset
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to prepared dataset directory')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Base directory for saving results')
    parser.add_argument('--experiment_name', type=str, default=None,
                        help='Experiment name (auto-generated if not specified)')
    
    # Image
    parser.add_argument('--w_resized', type=int, default=800)
    parser.add_argument('--h_resized', type=int, default=450)
    parser.add_argument('--min_dist', type=float, default=0.0)
    parser.add_argument('--max_dist', type=float, default=50.0)
    
    # Radar
    parser.add_argument('--number_radar_points', type=int, default=100)
    parser.add_argument('--radar_features', type=int, default=3, choices=[3, 6],
                        help='Number of radar input features (3=xyz, 6=xyz+rcs+vel)')
    parser.add_argument('--no_radar', action='store_true',
                        help='Camera-only mode (no radar fusion)')
    
    # Model architecture
    parser.add_argument('--fusion_type', type=str, default='cross_attention',
                        choices=['concat', 'cross_attention'],
                        help='Fusion method at U-Net bottleneck')
    parser.add_argument('--radar_encoder_channels', type=str, default='64,128,256,24',
                        help='Comma-separated radar encoder channel sizes')
    parser.add_argument('--unet_channels', type=str, default='2,4,8,12,16,24,32,48',
                        help='Comma-separated U-Net mid channel sizes')
    parser.add_argument('--unet_radar_channels', type=int, default=24,
                        help='Radar channels injected into U-Net bottleneck')
    
    # Training
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_epochs', type=int, default=15)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--use_scheduler', action='store_true', default=True,
                        help='Use cosine annealing LR scheduler')
    
    # Loss weights
    parser.add_argument('--l2_lidar', action='store_true', default=False)
    parser.add_argument('--alpha_loss', type=float, default=1.0, help='Lidar loss weight')
    parser.add_argument('--beta_loss', type=float, default=5.0, help='Smoothness loss weight')
    parser.add_argument('--gamma_loss', type=float, default=0.1, help='Consistency loss weight')
    parser.add_argument('--power_consistency', type=float, default=5.0)
    
    # Augmentation
    parser.add_argument('--augment_dist', action='store_true', default=False)
    parser.add_argument('--augment_dist_max_subtract', type=float, default=5.0)
    parser.add_argument('--augment_dist_min_scale', type=float, default=0.5)
    
    # Misc
    parser.add_argument('--load_model', type=str, default=None,
                        help='Path to pretrained model to load')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--log_interval', type=int, default=50,
                        help='Print loss every N batches')
    
    return parser.parse_args()


def train_one_epoch(model, dataloader, optimizer, device, args, use_radar):
    """Train for one epoch and return average loss."""
    model.train()
    total_loss = 0.0
    
    for batch_idx, (sample_token, rel_depth, radar, lidar) in enumerate(tqdm(dataloader, desc="Training")):
        rel_depth = rel_depth.to(device, dtype=torch.float)
        lidar = lidar.to(device, dtype=torch.float)
        
        optimizer.zero_grad()
        
        if use_radar:
            radar = radar.to(device, dtype=torch.float)
            output = model(rel_depth, radar)
        else:
            output = model(rel_depth)
        
        loss = custom_loss(
            output, lidar, rel_depth,
            l2_lidar=args.l2_lidar,
            alpha=args.alpha_loss,
            beta=args.beta_loss,
            gamma=args.gamma_loss,
            power_consistency=args.power_consistency
        )
        
        loss[0].backward()
        optimizer.step()
        
        total_loss += loss[0].item()
        
        if batch_idx % args.log_interval == 0:
            print(f"  Batch {batch_idx}: loss_lidar={loss[1].item():.4f}, "
                  f"loss_smooth={loss[2].item():.4f}, loss_consist={loss[3].item():.4f}")
    
    return total_loss / max(batch_idx + 1, 1)


@torch.no_grad()
def validate(model, dataloader, device, args, use_radar):
    """Validate and compute all metrics."""
    model.eval()
    
    total_loss = 0.0
    loss_components = {'lidar': 0.0, 'smoothness': 0.0, 'consistency': 0.0}
    metrics_acc = MetricsAccumulator()
    
    for batch_idx, (sample_token, rel_depth, radar, lidar) in enumerate(tqdm(dataloader, desc="Validating")):
        rel_depth = rel_depth.to(device, dtype=torch.float)
        lidar = lidar.to(device, dtype=torch.float)
        
        if use_radar:
            radar = radar.to(device, dtype=torch.float)
            output = model(rel_depth, radar)
        else:
            output = model(rel_depth)
        
        loss = custom_loss(
            output, lidar, rel_depth,
            l2_lidar=args.l2_lidar,
            alpha=args.alpha_loss,
            beta=args.beta_loss,
            gamma=args.gamma_loss,
            power_consistency=args.power_consistency
        )
        
        total_loss += loss[0].item()
        loss_components['lidar'] += loss[1].item()
        loss_components['smoothness'] += loss[2].item()
        loss_components['consistency'] += loss[3].item()
        
        # Compute standard depth metrics
        batch_metrics = compute_depth_metrics(output, lidar, args.min_dist, args.max_dist)
        metrics_acc.update(batch_metrics)
    
    n_batches = max(batch_idx + 1, 1)
    avg_loss = total_loss / n_batches
    avg_components = {k: v / n_batches for k, v in loss_components.items()}
    epoch_metrics = metrics_acc.compute()
    
    return avg_loss, avg_components, epoch_metrics


def main():
    args = parse_args()
    
    # Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"  Radar-Camera Fusion Training")
    print(f"  Device: {device}")
    print(f"{'='*60}\n")
    
    # Parse channel lists
    radar_encoder_channels = [int(x) for x in args.radar_encoder_channels.split(',')]
    unet_channels = [int(x) for x in args.unet_channels.split(',')]
    use_radar = not args.no_radar
    
    # For concat fusion with the original architecture, the last radar encoder 
    # channel must match spatial requirements. For cross-attention, it must match
    # unet_radar_channels.
    if args.fusion_type == 'concat' and use_radar:
        # The last radar encoder channel * bottleneck_spatial must work
        # Use original default if not explicitly set
        if args.radar_encoder_channels == '64,128,256,24':
            radar_encoder_channels = [64, 128, 256, 432]
    
    # Create experiment directory
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.experiment_name:
        experiment_dir = os.path.join(args.output_dir, f"{args.experiment_name}_{timestamp}")
    else:
        experiment_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Print configuration
    config = {
        'experiment': args.experiment_name or timestamp,
        'fusion_type': args.fusion_type if use_radar else 'none',
        'use_radar': use_radar,
        'radar_features': args.radar_features if use_radar else 0,
        'radar_encoder_channels': radar_encoder_channels,
        'unet_channels': unet_channels,
        'unet_radar_channels': args.unet_radar_channels,
        'batch_size': args.batch_size,
        'num_epochs': args.num_epochs,
        'learning_rate': args.learning_rate,
        'use_scheduler': args.use_scheduler,
        'alpha_loss': args.alpha_loss,
        'beta_loss': args.beta_loss,
        'gamma_loss': args.gamma_loss,
        'power_consistency': args.power_consistency,
        'min_dist': args.min_dist,
        'max_dist': args.max_dist,
    }
    
    print("Configuration:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    print()
    
    # Create datasets
    train_set = DepthDatasetNuscenes(
        "train", args.data_dir, args.w_resized, args.h_resized,
        args.min_dist, args.max_dist, args.number_radar_points,
        args.augment_dist, args.augment_dist_max_subtract, args.augment_dist_min_scale,
        radar_features=args.radar_features if use_radar else 3
    )
    val_set = DepthDatasetNuscenes(
        "val", args.data_dir, args.w_resized, args.h_resized,
        args.min_dist, args.max_dist, args.number_radar_points,
        radar_features=args.radar_features if use_radar else 3
    )
    
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    print(f"Train samples: {len(train_set)}, Val samples: {len(val_set)}")
    
    # Create model
    model = RadarCamModel(
        radar_channels_conv=radar_encoder_channels,
        unet_mid_channels=unet_channels,
        unet_radar_channels=args.unet_radar_channels,
        radar_input_features=args.radar_features if use_radar else 3,
        fusion_type=args.fusion_type if use_radar else 'concat',
        use_radar=use_radar
    ).to(device)
    
    # Print model info
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params:,}")
    if use_radar and model.radar_encoder is not None:
        n_radar = sum(p.numel() for p in model.radar_encoder.parameters())
        print(f"Radar encoder parameters: {n_radar:,}")
    n_unet = sum(p.numel() for p in model.unet.parameters())
    print(f"U-Net parameters: {n_unet:,}")
    
    if args.load_model:
        model.load_state_dict(torch.load(args.load_model))
        print(f"Loaded model from {args.load_model}")
    
    # Optimizer and scheduler
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = None
    if args.use_scheduler:
        scheduler = CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=1e-6)
    
    # Training loop
    best_val_loss = float('inf')
    best_metrics = None
    history = {
        'train_loss': [], 'val_loss': [],
        'val_metrics': [], 'learning_rates': []
    }
    
    print(f"\n{'='*60}")
    print(f"  Starting Training - {args.num_epochs} epochs")
    print(f"{'='*60}\n")
    
    for epoch in range(args.num_epochs):
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch+1}/{args.num_epochs} (lr={current_lr:.6f})")
        print("-" * 40)
        
        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, device, args, use_radar)
        
        # Validate
        val_loss, val_components, val_metrics = validate(model, val_loader, device, args, use_radar)
        
        # Step scheduler
        if scheduler:
            scheduler.step()
        
        # Log results
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_metrics'].append(val_metrics)
        history['learning_rates'].append(current_lr)
        
        # Print summary
        print(f"\n  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} (lidar={val_components['lidar']:.4f}, "
              f"smooth={val_components['smoothness']:.4f}, consist={val_components['consistency']:.4f})")
        print(format_metrics(val_metrics, f"Epoch {epoch+1} Validation Metrics"))
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_metrics = val_metrics.copy()
            torch.save(model.state_dict(), os.path.join(experiment_dir, 'best_model.pth'))
            print(f"  [*] New best model saved! (val_loss={val_loss:.4f})")
        
        # Save checkpoint every epoch
        torch.save(model.state_dict(), os.path.join(experiment_dir, f'model_epoch_{epoch}.pth'))
    
    # Save final results
    results = {
        'config': config,
        'best_val_loss': best_val_loss,
        'best_metrics': best_metrics,
        'history': history,
        'total_params': n_params,
    }
    
    with open(os.path.join(experiment_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print final summary
    print(f"\n{'='*60}")
    print(f"  Training Complete!")
    print(f"{'='*60}")
    print(f"  Results saved to: {experiment_dir}")
    print(f"  Best val loss: {best_val_loss:.4f}")
    print(format_metrics(best_metrics, "Best Validation Metrics"))
    
    return results


if __name__ == '__main__':
    main()
