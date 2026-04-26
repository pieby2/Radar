"""
Comparison Table Generator
==========================
Reads ablation study results and generates formatted comparison tables.

Outputs:
  - Console-printable ASCII table
  - Markdown table (copy-paste into README/paper)
  - Bar chart visualization (saved as PNG)

Usage:
    python generate_comparison_table.py --results_dir ablation_results
"""

import os
import json
import argparse
import glob


# Experiment display names (in order)
EXPERIMENT_NAMES = {
    'camera_only': 'Camera Only (baseline)',
    'concat_3feat': '+ Radar (XYZ), Concat',
    'concat_6feat': '+ Radar (XYZ+RCS+Vel), Concat',
    'crossattn_3feat': '+ Radar (XYZ), Cross-Attn',
    'crossattn_6feat': '+ Radar (Full), Cross-Attn',
}

# Metrics to display and their formatting
METRICS_CONFIG = {
    'rmse':   {'name': 'RMSE',      'direction': '[v]', 'format': '.3f'},
    'mae':    {'name': 'MAE',       'direction': '[v]', 'format': '.3f'},
    'absrel': {'name': 'AbsRel',    'direction': '[v]', 'format': '.4f'},
    'sqrel':  {'name': 'SqRel',     'direction': '[v]', 'format': '.4f'},
    'delta1': {'name': 'delta1 (1.25)', 'direction': '[^]', 'format': '.3f'},
    'delta2': {'name': 'delta2',       'direction': '[^]', 'format': '.3f'},
    'delta3': {'name': 'delta3',       'direction': '[^]', 'format': '.3f'},
}


def find_results(results_dir):
    """Find all experiment result JSON files."""
    results = {}
    
    # Look for results.json in subdirectories
    for subdir in sorted(os.listdir(results_dir)):
        results_path = os.path.join(results_dir, subdir, 'results.json')
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                data = json.load(f)
            
            # Extract experiment name from config or directory name
            exp_name = data.get('config', {}).get('experiment', subdir)
            # Strip timestamp suffix if present
            for key in EXPERIMENT_NAMES.keys():
                if exp_name.startswith(key):
                    exp_name = key
                    break
            
            # Keep the best result if we have duplicates
            if exp_name not in results or data['best_val_loss'] < results[exp_name]['best_val_loss']:
                results[exp_name] = data
    
    return results


def generate_ascii_table(results):
    """Generate a formatted ASCII table for console output."""
    # Header
    header_cols = ['Configuration']
    for metric_key, cfg in METRICS_CONFIG.items():
        header_cols.append(f"{cfg['name']}{cfg['direction']}")
    
    # Calculate column widths
    col_widths = [max(30, len(header_cols[0]))]
    for col in header_cols[1:]:
        col_widths.append(max(10, len(col) + 1))
    
    # Build table
    separator = '+' + '+'.join('-' * (w + 2) for w in col_widths) + '+'
    
    lines = [separator]
    header_line = '|'
    for i, col in enumerate(header_cols):
        header_line += f' {col:^{col_widths[i]}} |'
    lines.append(header_line)
    lines.append(separator)
    
    # Data rows (in display order)
    for exp_key, display_name in EXPERIMENT_NAMES.items():
        if exp_key not in results:
            continue
        
        metrics = results[exp_key].get('best_metrics', {})
        row = f'| {display_name:<{col_widths[0]}} |'
        
        for metric_key, cfg in METRICS_CONFIG.items():
            val = metrics.get(metric_key, 0.0)
            formatted = f'{val:{cfg["format"]}}'
            row += f' {formatted:^{col_widths[list(METRICS_CONFIG.keys()).index(metric_key) + 1]}} |'
        
        lines.append(row)
    
    lines.append(separator)
    
    return '\n'.join(lines)


def generate_markdown_table(results):
    """Generate a markdown table for README/paper."""
    # Header
    header = '| Configuration |'
    divider = '|---|'
    for metric_key, cfg in METRICS_CONFIG.items():
        header += f" {cfg['name']}{cfg['direction']} |"
        divider += '---|'
    
    lines = [header, divider]
    
    # Data rows
    for exp_key, display_name in EXPERIMENT_NAMES.items():
        if exp_key not in results:
            continue
        
        metrics = results[exp_key].get('best_metrics', {})
        row = f'| {display_name} |'
        
        for metric_key, cfg in METRICS_CONFIG.items():
            val = metrics.get(metric_key, 0.0)
            formatted = f'{val:{cfg["format"]}}'
            row += f' {formatted} |'
        
        lines.append(row)
    
    return '\n'.join(lines)


def generate_bar_chart(results, output_path):
    """Generate a bar chart comparison visualization."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not available, skipping chart generation")
        return
    
    # Collect data
    exp_names = []
    metric_values = {k: [] for k in METRICS_CONFIG.keys()}
    
    for exp_key, display_name in EXPERIMENT_NAMES.items():
        if exp_key not in results:
            continue
        exp_names.append(display_name.replace('+ ', '+\n'))
        metrics = results[exp_key].get('best_metrics', {})
        for metric_key in METRICS_CONFIG.keys():
            metric_values[metric_key].append(metrics.get(metric_key, 0.0))
    
    if not exp_names:
        print("No results to plot")
        return
    
    # Create subplot grid: error metrics on top, accuracy on bottom
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle('Ablation Study: Radar-Camera Depth Estimation', fontsize=16, fontweight='bold')
    
    x = np.arange(len(exp_names))
    width = 0.2
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    # Top: Error metrics (lower is better)
    error_metrics = ['rmse', 'mae', 'absrel', 'sqrel']
    for i, metric_key in enumerate(error_metrics):
        if any(v > 0 for v in metric_values[metric_key]):
            axes[0].bar(x + i * width, metric_values[metric_key], width, 
                       label=METRICS_CONFIG[metric_key]['name'], color=colors[i], alpha=0.85)
    
    axes[0].set_ylabel('Error (lower is better)')
    axes[0].set_xticks(x + width * 1.5)
    axes[0].set_xticklabels(exp_names, fontsize=8)
    axes[0].legend(loc='upper right')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Bottom: Accuracy metrics (higher is better)
    accuracy_metrics = ['delta1', 'delta2', 'delta3']
    acc_colors = ['#6C5CE7', '#A29BFE', '#DDA0DD']
    for i, metric_key in enumerate(accuracy_metrics):
        if any(v > 0 for v in metric_values[metric_key]):
            axes[1].bar(x + i * width, metric_values[metric_key], width,
                       label=METRICS_CONFIG[metric_key]['name'], color=acc_colors[i], alpha=0.85)
    
    axes[1].set_ylabel('Accuracy (higher is better)')
    axes[1].set_xticks(x + width)
    axes[1].set_xticklabels(exp_names, fontsize=8)
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(loc='lower right')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Chart saved to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate comparison table from ablation results')
    parser.add_argument('--results_dir', type=str, default='ablation_results',
                        help='Directory containing experiment results')
    parser.add_argument('--output_chart', type=str, default=None,
                        help='Path to save bar chart PNG (default: results_dir/comparison_chart.png)')
    
    args = parser.parse_args()
    
    # Find results
    results = find_results(args.results_dir)
    
    if not results:
        print(f"No results found in {args.results_dir}")
        print("Make sure experiments have been run and results.json files exist.")
        return
    
    print(f"\nFound {len(results)} experiment results:\n")
    for key in results:
        print(f"  • {key}: {EXPERIMENT_NAMES.get(key, key)}")
    
    # Generate ASCII table
    print(f"\n{'='*80}")
    print("  ABLATION STUDY COMPARISON TABLE")
    print(f"{'='*80}\n")
    ascii_table = generate_ascii_table(results)
    print(ascii_table)
    
    # Generate Markdown table
    print(f"\n\n{'='*80}")
    print("  MARKDOWN TABLE (copy to README.md)")
    print(f"{'='*80}\n")
    md_table = generate_markdown_table(results)
    print(md_table)
    
    # Save markdown to file
    md_path = os.path.join(args.results_dir, 'comparison_table.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("# Ablation Study Results\n\n")
        f.write(md_table)
        f.write("\n")
    print(f"\nMarkdown table saved to {md_path}")
    
    # Generate chart
    chart_path = args.output_chart or os.path.join(args.results_dir, 'comparison_chart.png')
    generate_bar_chart(results, chart_path)
    
    # Print best configuration
    print(f"\n{'='*80}")
    print("  BEST CONFIGURATION")
    print(f"{'='*80}")
    
    # Find best by RMSE
    best_key = min(results.keys(), key=lambda k: results[k].get('best_metrics', {}).get('rmse', float('inf')))
    best = results[best_key]
    print(f"\n  Winner (lowest RMSE): {EXPERIMENT_NAMES.get(best_key, best_key)}")
    print(f"  RMSE:   {best['best_metrics']['rmse']:.4f}")
    print(f"  MAE:    {best['best_metrics']['mae']:.4f}")
    print(f"  AbsRel: {best['best_metrics']['absrel']:.4f}")
    print(f"  delta1: {best['best_metrics']['delta1']:.4f}")


if __name__ == '__main__':
    main()
