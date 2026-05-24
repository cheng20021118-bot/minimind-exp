"""
MiniMind Experiment Runner
==========================
A lightweight training loop for controlled experiments:
  - Supports ablation flags (RoPE, QK-Norm, activation)
  - Logs loss every N steps to CSV
  - No DDP, no checkpoint overhead
  - Designed for quick iteration on RTX 2060

Usage:
    from experiments.exp_runner import run_experiment

    result = run_experiment(
        name="rope_ablation",
        config_overrides={"use_rope": False},
        data_path="dataset/pretrain_exp_20k.jsonl",
        max_steps=500,
    )
"""

import os, sys, math, time, csv, json
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import PretrainDataset
from transformers import AutoTokenizer


# ──────────────────────────────────────────────
# Learning rate: cosine decay (same as trainer)
# ──────────────────────────────────────────────
def get_lr(step, total_steps, lr):
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * step / total_steps)))


# ──────────────────────────────────────────────
# Main experiment entry point
# ──────────────────────────────────────────────
def run_experiment(
    name="exp",
    config_overrides=None,
    data_path="../dataset/pretrain_exp_20k.jsonl",
    max_steps=500,
    batch_size=16,
    learning_rate=5e-4,
    max_seq_len=256,
    hidden_size=512,
    num_hidden_layers=6,
    warmup_steps=50,
    log_interval=10,
    device=None,
    save_model=False,
    save_dir="../out/experiments",
):
    """
    Run a single experiment and return loss history.

    Args:
        name: Experiment name (used for CSV/log file names)
        config_overrides: Dict of MiniMindConfig overrides (e.g. {"use_rope": False})
        data_path: Path to pretrain JSONL data
        max_steps: Number of training steps
        batch_size: Batch size per step
        learning_rate: Peak learning rate
        max_seq_len: Maximum sequence length
        hidden_size: Model hidden dimension (smaller = faster)
        num_hidden_layers: Number of transformer layers
        warmup_steps: Linear warmup steps
        log_interval: Steps between loss logging
        device: Training device
        save_model: Whether to save the trained model weights
        save_dir: Directory to save results

    Returns:
        dict with keys: name, config, steps, losses, steps_per_sec
    """
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    config_overrides = config_overrides or {}

    # ── Build config ──
    lm_config = MiniMindConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        vocab_size=6400,
        max_position_embeddings=max_seq_len,
        flash_attn=False,            # disable flash for compatibility
        **config_overrides
    )

    # ── Load tokenizer ──
    tokenizer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'model'))
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    # ── Load data ──
    # data_path is relative to project root; make absolute
    if not os.path.isabs(data_path):
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        data_path = os.path.join(project_root, data_path.lstrip('/').lstrip('\\'))
    dataset = PretrainDataset(data_path, tokenizer, max_length=max_seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    # ── Build model ──
    model = MiniMindForCausalLM(lm_config).to(device)
    model.train()

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{name}] Model params: {total_params:.2f}M | Device: {device}")
    print(f"[{name}] Config: {dict(lm_config.__dict__, **config_overrides)}")

    # ── Optimizer & scaler ──
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler('cuda', enabled=("cuda" in device))

    # ── Training loop ──
    step, losses = 0, []
    start_time = time.time()
    total_steps = max_steps

    from contextlib import nullcontext
    amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if "cuda" in device else nullcontext()

    data_iter = iter(loader)
    while step < max_steps:
        try:
            input_ids, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            input_ids, labels = next(data_iter)

        input_ids = input_ids.to(device)
        labels = labels.to(device)

        # LR schedule
        lr = get_lr(step, total_steps, learning_rate)
        if step < warmup_steps:
            lr = learning_rate * (step + 1) / warmup_steps
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        # Forward
        with amp_ctx:
            res = model(input_ids, labels=labels)
            loss = res.loss + (res.aux_loss if res.aux_loss is not None else 0)

        # Backward
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        loss_val = loss.item()
        losses.append(loss_val)

        if step % log_interval == 0:
            elapsed = time.time() - start_time
            print(f"  step {step:4d}/{max_steps} | loss {loss_val:.4f} | lr {lr:.2e} | {elapsed:.0f}s")

        step += 1

    total_time = time.time() - start_time
    steps_per_sec = max_steps / total_time
    print(f"[{name}] Done in {total_time:.0f}s ({steps_per_sec:.2f} steps/s)")

    # ── Save CSV ──
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, f"{name}.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss"])
        for i, lv in enumerate(losses):
            writer.writerow([i, lv])

    # Save config metadata
    meta = {
        "name": name,
        "config": {**lm_config.__dict__, **config_overrides},
        "final_loss": losses[-1] if losses else None,
        "min_loss": min(losses) if losses else None,
        "steps": max_steps,
        "total_time_s": total_time,
        "steps_per_sec": round(steps_per_sec, 2),
        "params_m": round(total_params, 2),
    }
    meta_path = os.path.join(save_dir, f"{name}_meta.json")
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, default=str)

    # Optionally save model
    if save_model:
        model_path = os.path.join(save_dir, f"{name}.pth")
        torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, model_path)
        print(f"[{name}] Model saved to {model_path}")

    return {
        "name": name,
        "config": config_overrides,
        "steps": max_steps,
        "losses": losses,
        "steps_per_sec": steps_per_sec,
        "params_m": total_params,
    }


# ──────────────────────────────────────────────
# Run multiple experiments in sequence
# ──────────────────────────────────────────────
def run_experiment_sequence(experiments, data_path="dataset/pretrain_exp_20k.jsonl", **shared_kwargs):
    """
    Run a list of experiments sequentially and collect results.

    experiments: list of dicts with keys: name, config_overrides
                 May also include hidden_size, num_hidden_layers to override shared kwargs
    """
    results = []
    for i, exp in enumerate(experiments):
        print(f"\n{'='*60}")
        print(f"Experiment {i+1}/{len(experiments)}: {exp['name']}")
        print(f"{'='*60}")

        # Allow experiment-specific overrides of shared kwargs
        exp_kwargs = dict(shared_kwargs)
        for k in ['hidden_size', 'num_hidden_layers', 'batch_size', 'learning_rate',
                   'max_steps', 'max_seq_len']:
            if k in exp:
                exp_kwargs[k] = exp[k]

        result = run_experiment(
            name=exp["name"],
            config_overrides=exp.get("config_overrides", {}),
            data_path=data_path,
            **exp_kwargs
        )
        results.append(result)
    return results
