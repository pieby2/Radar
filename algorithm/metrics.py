"""
Standard Depth Estimation Evaluation Metrics
=============================================
Implements the 7 standard metrics from Eigen et al. (2014) used across
all major depth estimation papers (MonoDepth, DPT, Depth Anything, etc.)

Metrics:
  - RMSE:   Root Mean Square Error
  - MAE:    Mean Absolute Error  
  - AbsRel: Absolute Relative Error
  - SqRel:  Squared Relative Error
  - δ₁:     Threshold accuracy (1.25)
  - δ₂:     Threshold accuracy (1.25²)
  - δ₃:     Threshold accuracy (1.25³)

All metrics are computed only on valid pixels where ground truth > 0.
"""

import torch
import numpy as np


def compute_depth_metrics(pred, gt, min_dist=0.0, max_dist=50.0):
    """
    Compute standard depth evaluation metrics.
    
    Args:
        pred:     (B, 1, H, W) tensor — predicted depth (normalized 0-1)
        gt:       (B, 1, H, W) tensor — ground truth depth (normalized 0-1, 0 = invalid)
        min_dist: float — minimum depth used for normalization (meters)
        max_dist: float — maximum depth used for normalization (meters)
    
    Returns:
        dict with keys: 'rmse', 'mae', 'absrel', 'sqrel', 'delta1', 'delta2', 'delta3'
    """
    # Denormalize to real-world meters
    pred_m = pred * (max_dist - min_dist) + min_dist
    gt_m = gt * (max_dist - min_dist) + min_dist
    
    # Valid mask: only evaluate where ground truth has actual depth values
    valid_mask = gt > 0
    
    if valid_mask.sum() == 0:
        return {
            'rmse': 0.0, 'mae': 0.0, 'absrel': 0.0, 'sqrel': 0.0,
            'delta1': 0.0, 'delta2': 0.0, 'delta3': 0.0,
            'n_valid': 0
        }
    
    pred_valid = pred_m[valid_mask]
    gt_valid = gt_m[valid_mask]
    
    # Clamp predictions to avoid division by zero
    pred_valid = torch.clamp(pred_valid, min=1e-3)
    gt_valid = torch.clamp(gt_valid, min=1e-3)
    
    # --- Error Metrics (lower is better) ---
    
    # RMSE: Root Mean Square Error
    rmse = torch.sqrt(torch.mean((pred_valid - gt_valid) ** 2))
    
    # MAE: Mean Absolute Error
    mae = torch.mean(torch.abs(pred_valid - gt_valid))
    
    # AbsRel: Absolute Relative Error
    absrel = torch.mean(torch.abs(pred_valid - gt_valid) / gt_valid)
    
    # SqRel: Squared Relative Error
    sqrel = torch.mean(((pred_valid - gt_valid) ** 2) / gt_valid)
    
    # --- Accuracy Metrics (higher is better) ---
    
    # δ thresholds: % of pixels where max(pred/gt, gt/pred) < threshold
    ratio = torch.max(pred_valid / gt_valid, gt_valid / pred_valid)
    
    delta1 = (ratio < 1.25).float().mean()       # δ₁ < 1.25
    delta2 = (ratio < 1.25 ** 2).float().mean()   # δ₂ < 1.5625
    delta3 = (ratio < 1.25 ** 3).float().mean()   # δ₃ < 1.953125
    
    return {
        'rmse': rmse.item(),
        'mae': mae.item(),
        'absrel': absrel.item(),
        'sqrel': sqrel.item(),
        'delta1': delta1.item(),
        'delta2': delta2.item(),
        'delta3': delta3.item(),
        'n_valid': valid_mask.sum().item()
    }


class MetricsAccumulator:
    """
    Accumulates metrics across batches for epoch-level reporting.
    Weights each batch by the number of valid pixels for correct averaging.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.weighted_sums = {
            'rmse_sq': 0.0,  # We accumulate squared RMSE, then sqrt at the end
            'mae': 0.0,
            'absrel': 0.0,
            'sqrel': 0.0,
            'delta1': 0.0,
            'delta2': 0.0,
            'delta3': 0.0,
        }
        self.total_valid = 0
    
    def update(self, metrics_dict):
        """Add a batch of metrics to the accumulator."""
        n = metrics_dict['n_valid']
        if n == 0:
            return
        
        self.total_valid += n
        # For RMSE, we accumulate the sum of squared errors (RMSE² × n)
        self.weighted_sums['rmse_sq'] += (metrics_dict['rmse'] ** 2) * n
        self.weighted_sums['mae'] += metrics_dict['mae'] * n
        self.weighted_sums['absrel'] += metrics_dict['absrel'] * n
        self.weighted_sums['sqrel'] += metrics_dict['sqrel'] * n
        self.weighted_sums['delta1'] += metrics_dict['delta1'] * n
        self.weighted_sums['delta2'] += metrics_dict['delta2'] * n
        self.weighted_sums['delta3'] += metrics_dict['delta3'] * n
    
    def compute(self):
        """Compute final epoch-level metrics."""
        if self.total_valid == 0:
            return {k: 0.0 for k in ['rmse', 'mae', 'absrel', 'sqrel', 'delta1', 'delta2', 'delta3']}
        
        n = self.total_valid
        return {
            'rmse': np.sqrt(self.weighted_sums['rmse_sq'] / n),
            'mae': self.weighted_sums['mae'] / n,
            'absrel': self.weighted_sums['absrel'] / n,
            'sqrel': self.weighted_sums['sqrel'] / n,
            'delta1': self.weighted_sums['delta1'] / n,
            'delta2': self.weighted_sums['delta2'] / n,
            'delta3': self.weighted_sums['delta3'] / n,
        }


def format_metrics(metrics, title="Depth Metrics"):
    """
    Pretty-print metrics for console output.
    
    Args:
        metrics: dict from compute_depth_metrics or MetricsAccumulator.compute()
        title: string header
    
    Returns:
        Formatted string
    """
    lines = [
        f"\n{'='*55}",
        f"  {title}",
        f"{'='*55}",
        f"  {'Metric':<12} {'Value':>10}   {'Direction':>10}",
        f"  {'-'*42}",
        f"  {'RMSE':<12} {metrics['rmse']:>10.4f}   {'[v] lower':>10}",
        f"  {'MAE':<12} {metrics['mae']:>10.4f}   {'[v] lower':>10}",
        f"  {'AbsRel':<12} {metrics['absrel']:>10.4f}   {'[v] lower':>10}",
        f"  {'SqRel':<12} {metrics['sqrel']:>10.4f}   {'[v] lower':>10}",
        f"  {'-'*42}",
        f"  {'delta1':<12} {metrics['delta1']:>10.4f}   {'[^] higher':>10}",
        f"  {'delta2':<12} {metrics['delta2']:>10.4f}   {'[^] higher':>10}",
        f"  {'delta3':<12} {metrics['delta3']:>10.4f}   {'[^] higher':>10}",
        f"{'='*55}\n",
    ]
    return '\n'.join(lines)


if __name__ == '__main__':
    """Unit test with synthetic data."""
    
    print("Testing depth metrics with synthetic data...\n")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Test 1: Perfect prediction
    gt = torch.rand(2, 1, 100, 200).to(device) * 0.8 + 0.1  # Random GT in [0.1, 0.9]
    pred_perfect = gt.clone()
    
    metrics = compute_depth_metrics(pred_perfect, gt, min_dist=0.0, max_dist=50.0)
    print(format_metrics(metrics, "Test 1: Perfect Prediction"))
    assert metrics['rmse'] < 1e-5, f"RMSE should be ~0, got {metrics['rmse']}"
    assert metrics['delta1'] > 0.999, f"δ₁ should be ~1.0, got {metrics['delta1']}"
    print("✓ Perfect prediction test passed\n")
    
    # Test 2: Known offset
    pred_offset = gt + 0.1  # Shift by 0.1 (= 5 meters in 0-50 range)
    metrics = compute_depth_metrics(pred_offset, gt, min_dist=0.0, max_dist=50.0)
    print(format_metrics(metrics, "Test 2: +5m Offset"))
    assert metrics['rmse'] > 0, "RMSE should be > 0"
    assert metrics['mae'] > 0, "MAE should be > 0"
    print("✓ Offset prediction test passed\n")
    
    # Test 3: With invalid pixels (zeros in GT)
    gt_sparse = gt.clone()
    gt_sparse[:, :, ::2, :] = 0  # Zero out every other row
    metrics = compute_depth_metrics(pred_perfect, gt_sparse, min_dist=0.0, max_dist=50.0)
    print(format_metrics(metrics, "Test 3: Sparse GT (50% valid)"))
    print(f"  Valid pixels: {metrics['n_valid']} / {gt_sparse.numel()}")
    print("✓ Sparse GT test passed\n")
    
    # Test 4: MetricsAccumulator across batches
    accumulator = MetricsAccumulator()
    for i in range(5):
        batch_gt = torch.rand(4, 1, 50, 80).to(device) * 0.8 + 0.1
        batch_pred = batch_gt + torch.randn_like(batch_gt) * 0.05
        batch_metrics = compute_depth_metrics(batch_pred, batch_gt)
        accumulator.update(batch_metrics)
    
    epoch_metrics = accumulator.compute()
    print(format_metrics(epoch_metrics, "Test 4: Accumulated (5 batches)"))
    print("✓ Accumulator test passed\n")
    
    print("All metric tests passed! ✓")
