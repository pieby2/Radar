"""
Ablation Study Runner
=====================
Runs all experiment configurations for the Radar-Camera Fusion ablation study.

Experiments:
  1. camera_only        — No radar (baseline)
  2. concat_3feat       — Radar (xyz) + concat fusion (original approach)
  3. concat_6feat       — Radar (xyz+rcs+vel) + concat fusion
  4. crossattn_3feat    — Radar (xyz) + cross-attention fusion
  5. crossattn_6feat    — Radar (xyz+rcs+vel) + cross-attention (full upgrade)

Usage:
    python run_ablation.py --data_dir /path/to/data

    # Run specific experiments only
    python run_ablation.py --data_dir /path/to/data --experiments camera_only crossattn_6feat
    
    # Quick test with fewer epochs
    python run_ablation.py --data_dir /path/to/data --num_epochs 3 --batch_size 16
"""

import os
import sys
import subprocess
import argparse
import json
from datetime import datetime


# Define the ablation experiment configurations
EXPERIMENTS = {
    'camera_only': {
        'description': 'Camera Only (No Radar)',
        'args': ['--no_radar'],
    },
    'concat_3feat': {
        'description': 'Radar (XYZ) + Concat Fusion',
        'args': [
            '--fusion_type', 'concat',
            '--radar_features', '3',
            '--radar_encoder_channels', '64,128,256,432',
        ],
    },
    'concat_6feat': {
        'description': 'Radar (XYZ+RCS+Vel) + Concat Fusion',
        'args': [
            '--fusion_type', 'concat',
            '--radar_features', '6',
            '--radar_encoder_channels', '64,128,256,432',
        ],
    },
    'crossattn_3feat': {
        'description': 'Radar (XYZ) + Cross-Attention',
        'args': [
            '--fusion_type', 'cross_attention',
            '--radar_features', '3',
            '--radar_encoder_channels', '64,128,256,24',
        ],
    },
    'crossattn_6feat': {
        'description': 'Radar (XYZ+RCS+Vel) + Cross-Attention',
        'args': [
            '--fusion_type', 'cross_attention',
            '--radar_features', '6',
            '--radar_encoder_channels', '64,128,256,24',
        ],
    },
}


def run_experiment(name, config, data_dir, output_dir, common_args):
    """Run a single experiment."""
    print(f"\n{'='*70}")
    print(f"  EXPERIMENT: {name}")
    print(f"  {config['description']}")
    print(f"{'='*70}\n")
    
    train_script = os.path.join(os.path.dirname(__file__), 'train.py')
    cmd = [
        sys.executable, train_script,
        '--data_dir', data_dir,
        '--output_dir', output_dir,
        '--experiment_name', name,
    ] + config['args'] + common_args
    
    print(f"Command: {' '.join(cmd)}\n")
    
    result = subprocess.run(cmd, capture_output=False)
    
    if result.returncode != 0:
        print(f"\n✗ Experiment '{name}' FAILED with return code {result.returncode}")
        return False
    
    print(f"\n✓ Experiment '{name}' completed successfully")
    return True


def main():
    parser = argparse.ArgumentParser(description='Run ablation study experiments')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to prepared dataset directory')
    parser.add_argument('--output_dir', type=str, default='ablation_results',
                        help='Base directory for ablation results')
    parser.add_argument('--experiments', nargs='+', default=None,
                        choices=list(EXPERIMENTS.keys()),
                        help='Specific experiments to run (default: all)')
    parser.add_argument('--num_epochs', type=int, default=15,
                        help='Number of training epochs per experiment')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--num_workers', type=int, default=0)
    
    args = parser.parse_args()
    
    # Select experiments to run
    experiments_to_run = args.experiments or list(EXPERIMENTS.keys())
    
    # Common args passed to all experiments
    common_args = [
        '--num_epochs', str(args.num_epochs),
        '--batch_size', str(args.batch_size),
        '--learning_rate', str(args.learning_rate),
        '--num_workers', str(args.num_workers),
    ]
    
    print(f"\n{'='*70}")
    print(f"  ABLATION STUDY — {len(experiments_to_run)} Experiments")
    print(f"  Output: {args.output_dir}")
    print(f"{'='*70}")
    print(f"\nExperiments to run:")
    for name in experiments_to_run:
        print(f"  • {name}: {EXPERIMENTS[name]['description']}")
    
    # Run each experiment
    results = {}
    for name in experiments_to_run:
        config = EXPERIMENTS[name]
        success = run_experiment(name, config, args.data_dir, args.output_dir, common_args)
        results[name] = success
    
    # Summary
    print(f"\n{'='*70}")
    print(f"  ABLATION STUDY COMPLETE")
    print(f"{'='*70}")
    for name, success in results.items():
        status = "✓" if success else "✗"
        print(f"  {status} {name}: {EXPERIMENTS[name]['description']}")
    
    n_success = sum(results.values())
    print(f"\n  {n_success}/{len(results)} experiments completed successfully")
    print(f"  Run 'python generate_comparison_table.py --results_dir {args.output_dir}' to see the comparison table")


if __name__ == '__main__':
    main()
