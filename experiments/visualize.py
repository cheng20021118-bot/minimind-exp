"""
Visualization: Plot experiment results
========================================
Reads CSVs from ../out/experiments/ and generates comparison plots.

Usage:
    python experiments/visualize.py              # plot all CSVs in default dir
    python experiments/visualize.py --dir ../out/experiments
    python experiments/visualize.py --show        # display instead of saving
"""

import os, sys, json, re
import matplotlib
matplotlib.use('Agg')          # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_csv(path):
    """Load CSV with header row ['step', 'loss']."""
    steps, losses = [], []
    with open(path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    for line in lines[1:]:   # skip header
        line = line.strip()
        if line:
            parts = line.split(',')
            if len(parts) >= 2:
                steps.append(int(parts[0]))
                losses.append(float(parts[1]))
    return steps, losses


def smooth_curve(values, weight=0.85):
    """Exponential moving average for smoother curves."""
    smoothed = []
    last = values[0]
    for v in values:
        last = last * weight + (1 - weight) * v
        smoothed.append(last)
    return smoothed


def plot_experiments(exp_dir, show=False, save_dir=None):
    """Plot all experiments in exp_dir grouped by prefix."""
    if save_dir is None:
        save_dir = exp_dir

    os.makedirs(save_dir, exist_ok=True)

    # Collect all CSV files
    csv_files = sorted([f for f in os.listdir(exp_dir) if f.endswith('.csv')])
    if not csv_files:
        print(f"No CSV files found in {exp_dir}")
        return

    # ── Plot 1: Individual loss curves ──
    plt.figure(figsize=(10, 6))
    for cf in csv_files:
        name = cf.replace('.csv', '')
        steps, losses = load_csv(os.path.join(exp_dir, cf))
        if not steps:
            continue
        smoothed = smooth_curve(losses)
        plt.plot(steps, smoothed, label=name, linewidth=1.5)

    plt.xlabel('Training Step')
    plt.ylabel('Loss (smoothed)')
    plt.title('MiniMind Experiment Comparison')
    plt.legend(loc='upper right', fontsize=8)
    plt.grid(True, alpha=0.3)
    path = os.path.join(save_dir, 'all_experiments.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"Saved: {path}")
    if show:
        plt.show()
    plt.close()

    # ── Try to group by experiment type ──
    groups = {
        'rope': [f for f in csv_files if 'rope' in f or 'baseline' in f],
        'act':  [f for f in csv_files if 'act_' in f or 'baseline' in f],
        'norm': [f for f in csv_files if 'norm' in f or 'baseline' in f],
        'depth': [f for f in csv_files if any(k in f for k in ['deep', 'shallow', 'width', 'narrow'])],
        'scaling': [f for f in csv_files if 'S_' in f],
    }

    for group_name, file_list in groups.items():
        if len(file_list) < 2:
            continue
        plt.figure(figsize=(8, 5))
        for cf in file_list:
            name = cf.replace('.csv', '')
            steps, losses = load_csv(os.path.join(exp_dir, cf))
            if not steps:
                continue
            smoothed = smooth_curve(losses)
            plt.plot(steps, smoothed, label=name, linewidth=2)
        plt.xlabel('Training Step')
        plt.ylabel('Loss (smoothed)')
        plt.title(f'Ablation: {group_name.upper()}')
        plt.legend(fontsize=9)
        plt.grid(True, alpha=0.3)
        path = os.path.join(save_dir, f'group_{group_name}.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved: {path}")
        if show:
            plt.show()
        plt.close()

    # ── Scaling: param count vs loss ──
    scaling_files = [f for f in csv_files if 'S_' in f]
    if scaling_files:
        plt.figure(figsize=(8, 5))
        # Try loading metadata
        param_counts, final_losses, names = [], [], []
        for cf in scaling_files:
            name = cf.replace('.csv', '')
            meta_path = os.path.join(exp_dir, name + '_meta.json')
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    meta = json.load(f)
                param_counts.append(meta.get('params_m', 0))
                final_losses.append(meta.get('final_loss', 0))
                names.append(name)
            else:
                # estimate from name
                match = re.search(r'[\d.]+M', name)
                if match:
                    param_counts.append(float(match.group().replace('M', '')))

        if param_counts:
            idx = np.argsort(param_counts)
            param_counts = np.array(param_counts)[idx]
            final_losses = np.array(final_losses)[idx] if len(final_losses) == len(param_counts) else []
            names = np.array(names)[idx] if len(names) == len(param_counts) else []

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

            # Left: raw loss vs params
            if len(final_losses) > 0:
                ax1.plot(param_counts, final_losses, 'o-', linewidth=2)
                ax1.set_xlabel('Model Parameters (M)')
                ax1.set_ylabel('Final Loss')
                ax1.set_title('Scaling: Parameters vs. Loss')
                ax1.grid(True, alpha=0.3)

            # Right: log-log (scaling law)
            if len(final_losses) > 0:
                log_params = np.log(np.array(param_counts))
                log_loss = np.log(np.array(final_losses))
                ax2.plot(log_params, log_loss, 'o-', linewidth=2)
                ax2.set_xlabel('log(Parameters)')
                ax2.set_ylabel('log(Loss)')
                ax2.set_title('Scaling Law (log-log)')
                ax2.grid(True, alpha=0.3)
                # Fit line
                if len(log_params) > 1:
                    coeffs = np.polyfit(log_params, log_loss, 1)
                    fitted = np.polyval(coeffs, log_params)
                    ax2.plot(log_params, fitted, '--', alpha=0.5,
                             label=f'slope={coeffs[0]:.2f}')
                    ax2.legend()

            plt.suptitle('Scaling Laws Analysis')
            plt.tight_layout()
            path = os.path.join(save_dir, 'scaling_laws.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
            print(f"Saved: {path}")
            if show:
                plt.show()
            plt.close()

    print(f"\nAll plots saved to {save_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', default='../out/experiments')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()

    exp_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), args.dir))
    plot_experiments(exp_dir, show=args.show)
