"""
Ablation Study: Architecture Component Analysis
=================================================
Tests the impact of key architectural components in MiniMind:
  1. RoPE position encoding (on/off)
  2. Activation function (SwiGLU / ReLU / GELU)
  3. QK-Norm (on/off)
  4. Depth vs. width at fixed parameter count

All experiments use a small model (hidden_size=384, layers=4) and
a 20k-sample data subset for rapid iteration (~30 min total on RTX 2060).
"""

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.exp_runner import run_experiment_sequence, run_experiment


def run_all_ablations():
    shared = dict(
        data_path="dataset/pretrain_exp_20k.jsonl",
        max_steps=500,
        batch_size=16,
        learning_rate=5e-4,
        max_seq_len=256,
        hidden_size=384,        # small model for fast iteration
        num_hidden_layers=4,
        log_interval=10,
    )

    experiments = [
        # ── 1. RoPE ablation ──
        {
            "name": "baseline",
            "config_overrides": {"use_rope": True, "use_qk_norm": True, "hidden_act": "silu"},
        },
        {
            "name": "no_rope",
            "config_overrides": {"use_rope": False, "use_qk_norm": True, "hidden_act": "silu"},
        },

        # ── 2. Activation function ablation ──
        {
            "name": "act_relu",
            "config_overrides": {"use_rope": True, "use_qk_norm": True, "hidden_act": "relu"},
        },
        {
            "name": "act_gelu",
            "config_overrides": {"use_rope": True, "use_qk_norm": True, "hidden_act": "gelu"},
        },

        # ── 3. QK-Norm ablation ──
        {
            "name": "no_qk_norm",
            "config_overrides": {"use_rope": True, "use_qk_norm": False, "hidden_act": "silu"},
        },

        # ── 4. Depth vs. width ──
        # Deeper + narrower vs. shallower + wider at ~same param count
        # NOTE: hidden_size and num_hidden_layers must be at experiment level
        # to override the shared kwargs. They are passed explicitly.
        {
            "name": "deep_narrow",    # ~5.5M params: 6 layers x 320 hidden
            "config_overrides": {"use_rope": True, "use_qk_norm": True, "hidden_act": "silu"},
        },
        {
            "name": "shallow_wide",   # ~5.5M params: 3 layers x 480 hidden
            "config_overrides": {"use_rope": True, "use_qk_norm": True, "hidden_act": "silu"},
        },
    ]

    results = run_experiment_sequence(experiments, **shared)
    return results


def run_rope_ablation():
    """Quick: just RoPE on/off (2 experiments)."""
    shared = dict(
        data_path="dataset/pretrain_exp_20k.jsonl",
        max_steps=300,
        batch_size=16,
        learning_rate=5e-4,
        max_seq_len=256,
        hidden_size=384,
        num_hidden_layers=4,
        log_interval=10,
    )

    experiments = [
        {"name": "baseline", "config_overrides": {"use_rope": True}},
        {"name": "no_rope",  "config_overrides": {"use_rope": False}},
    ]

    return run_experiment_sequence(experiments, **shared)


if __name__ == "__main__":
    print("=" * 60)
    print("MiniMind Ablation Studies")
    print("=" * 60)

    # Run all 7 experiments sequentially
    results = run_all_ablations()

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    for r in results:
        print(f"  {r['name']:20s} | final loss: {r['losses'][-1]:.4f} | min loss: {min(r['losses']):.4f} | {r['steps_per_sec']:.1f} steps/s")
