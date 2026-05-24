"""
Scaling Laws Analysis
======================
Train MiniMind at multiple sizes and plot loss vs. model parameters
to verify Chinchilla scaling laws at the ultra-small regime.

Configurations (all ~same token count):
  - 2.7M params:  hidden_size=256, layers=4
  - 5.8M params:  hidden_size=384, layers=4   (baseline)
  - 10.8M params: hidden_size=512, layers=4
  - 18.7M params: hidden_size=640, layers=4
  - 26.0M params: hidden_size=512, layers=8   (MiniMind-S)
"""

import os, sys, math
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.exp_runner import run_experiment_sequence


def run_scaling_laws():
    shared = dict(
        data_path="dataset/pretrain_exp_50k.jsonl",   # more data for larger models
        max_steps=500,
        batch_size=16,
        learning_rate=5e-4,
        max_seq_len=256,
        log_interval=10,
        save_model=False,    # don't save weights, just log
    )

    # Model configs at different scales
    # Parameter estimate: ~2 * hidden_size^2 * num_hidden_layers / 1e6 (rough)
    experiments = [
        {"name": "S_2.7M",  "config_overrides": {}, "hidden_size": 192, "num_hidden_layers": 4},
        {"name": "S_5.8M",  "config_overrides": {}, "hidden_size": 384, "num_hidden_layers": 4},
        {"name": "S_10.8M", "config_overrides": {}, "hidden_size": 512, "num_hidden_layers": 4},
        {"name": "S_18.7M", "config_overrides": {}, "hidden_size": 640, "num_hidden_layers": 4},
        {"name": "S_26.0M", "config_overrides": {}, "hidden_size": 512, "num_hidden_layers": 8},
    ]

    results = run_experiment_sequence(experiments, **shared)
    return results


def run_scaling_quick():
    """3 configs only, for faster validation."""
    shared = dict(
        data_path="dataset/pretrain_exp_20k.jsonl",
        max_steps=300,
        batch_size=16,
        learning_rate=5e-4,
        max_seq_len=256,
        log_interval=10,
    )
    experiments = [
        {"name": "S_2.7M",  "hidden_size": 192, "num_hidden_layers": 4},
        {"name": "S_5.8M",  "hidden_size": 384, "num_hidden_layers": 4},
        {"name": "S_18.7M", "hidden_size": 640, "num_hidden_layers": 4},
    ]
    return run_experiment_sequence(experiments, **shared)


if __name__ == "__main__":
    print("=" * 60)
    print("MiniMind Scaling Laws Analysis")
    print("=" * 60)

    results = run_scaling_laws()

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    for r in results:
        print(f"  {r['name']:12s} | {r['params_m']:6.2f}M params | final loss: {r['losses'][-1]:.4f} | min loss: {min(r['losses']):.4f}")
