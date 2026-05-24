"""
MLA (Multi-head Latent Attention) Experiment
==============================================
Replaces MiniMind's standard Attention with MLA and compares training
dynamics and KV cache efficiency.

Usage:
    python experiments/run_mla.py
"""

import os, sys, math, copy
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, MiniMindBlock
from experiments.model_mla import MLAAttention
from dataset.lm_dataset import PretrainDataset
from transformers import AutoTokenizer
from experiments.exp_runner import run_experiment, get_lr


def build_mla_model(hidden_size=384, num_hidden_layers=4, max_seq_len=256, **overrides):
    """Build a MiniMind model with MLA replacing standard Attention."""
    config = MiniMindConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        vocab_size=6400,
        max_position_embeddings=max_seq_len,
        flash_attn=False,
        **overrides
    )

    model = MiniMindForCausalLM(config)

    # Replace each layer's Attention with MLAAttention
    for layer in model.model.layers:
        mla = MLAAttention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            kv_lora_rank=config.head_dim * 2,   # 2x compression
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
            dropout=config.dropout,
        ).to(next(layer.self_attn.parameters()).device)
        layer.self_attn = mla

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    # Count MLA-specific params
    mla_params = sum(p.numel() for layer in model.model.layers
                     for p in layer.self_attn.parameters()) / 1e6
    print(f"[MLA] Model params: {total_params:.2f}M (MLA: {mla_params:.2f}M)")

    return model, config


def compute_kv_cache_size(model, seq_len=256, batch=1):
    """Compare KV cache size between standard and MLA attention."""
    with torch.no_grad():
        # Standard attention: 2 * n_kv_heads * head_dim per layer per token
        attn = model.model.layers[0].self_attn
        if hasattr(attn, 'n_local_kv_heads'):
            n_kv = attn.n_local_kv_heads
        elif hasattr(attn, 'n_kv_heads'):
            n_kv = attn.n_kv_heads
        else:
            n_kv = 4
        head_dim = attn.head_dim

        mha_cache = 2 * n_kv * head_dim * seq_len * batch * len(model.model.layers)

        # MLA: kv_lora_rank per layer per token (only the latent)
        if hasattr(attn, 'kv_lora_rank'):
            mla_cache = attn.kv_lora_rank * seq_len * batch * len(model.model.layers)
        else:
            mla_cache = 0

    return {
        "standard_dense_bytes": mha_cache * 2,   # fp16
        "standard_kv_bytes": mha_cache * 2,       # fp16
        "mla_latent_bytes": mla_cache * 2,        # fp16
        "compression_ratio": mha_cache / mla_cache if mla_cache > 0 else 1,
    }


def run_mla_experiment():
    """Run MLA vs Baseline comparison."""
    print("=" * 60)
    print("MLA Experiment: Multi-head Latent Attention vs Standard GQA")
    print("=" * 60)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..',
                                             "dataset/pretrain_exp_20k.jsonl"))
    max_steps = 300
    batch_size = 16
    max_seq_len = 256
    hidden_size = 384
    num_hidden_layers = 4

    # ── Load tokenizer & data ──
    tokenizer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'model'))
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    dataset = PretrainDataset(data_path, tokenizer, max_length=max_seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    data_iter = iter(loader)

    # ── Build MLA model ──
    mla_model, mla_config = build_mla_model(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        max_seq_len=max_seq_len,
    )
    mla_model = mla_model.to(device)
    mla_model.train()

    # ── Build Baseline model (standard GQA) ──
    baseline_config = MiniMindConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        vocab_size=6400,
        max_position_embeddings=max_seq_len,
        flash_attn=False,
    )
    baseline_model = MiniMindForCausalLM(baseline_config).to(device)
    baseline_model.train()

    # ── Compute KV cache comparison ──
    cache_stats = compute_kv_cache_size(mla_model, max_seq_len, batch_size)
    print(f"\nKV Cache Comparison (batch={batch_size}, seq={max_seq_len}):")
    print(f"  Standard KV cache:  {cache_stats['standard_kv_bytes'] / 1e6:.1f} MB")
    print(f"  MLA latent cache:   {cache_stats['mla_latent_bytes'] / 1e6:.1f} MB")
    print(f"  Compression ratio:  {cache_stats['compression_ratio']:.1f}x")

    # ── Training setup ──
    def train_model(model, name, steps):
        optimizer = optim.AdamW(model.parameters(), lr=5e-4)
        scaler = torch.amp.GradScaler('cuda', enabled=("cuda" in device))
        losses = []
        step = 0
        amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if "cuda" in device else nullcontext()

        local_iter = iter(loader)
        while step < steps:
            try:
                input_ids, labels = next(local_iter)
            except StopIteration:
                local_iter = iter(loader)
                input_ids, labels = next(local_iter)

            input_ids = input_ids.to(device)
            labels = labels.to(device)

            lr = get_lr(step, steps, 5e-4)
            if step < 50:
                lr = 5e-4 * (step + 1) / 50
            for pg in optimizer.param_groups:
                pg['lr'] = lr

            with amp_ctx:
                res = model(input_ids, labels=labels)
                loss = res.loss + (res.aux_loss if res.aux_loss is not None else 0)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            losses.append(loss.item())
            if step % 50 == 0:
                print(f"  [{name}] step {step:3d}/{steps} | loss {loss.item():.4f}")
            step += 1

        return losses

    from contextlib import nullcontext

    # ── Train baseline ──
    print(f"\nTraining Baseline (GQA)...")
    baseline_losses = train_model(baseline_model, "Baseline", max_steps)

    # ── Train MLA ──
    print(f"\nTraining MLA...")
    mla_losses = train_model(mla_model, "MLA", max_steps)

    # ── Results ──
    print(f"\n{'='*60}")
    print("MLA vs Baseline Results")
    print(f"{'='*60}")
    print(f"  {'Metric':20s} {'Baseline':12s} {'MLA':12s}")
    print(f"  {'-'*44}")
    print(f"  {'Final Loss':20s} {baseline_losses[-1]:12.4f} {mla_losses[-1]:12.4f}")
    print(f"  {'Min Loss':20s} {min(baseline_losses):12.4f} {min(mla_losses):12.4f}")
    print(f"  {'KV Cache':20s} {cache_stats['standard_kv_bytes']/1e6:8.1f}MB {cache_stats['mla_latent_bytes']/1e6:8.1f}MB")
    print(f"  {'Compression':20s} {'1.0x':>12s} {cache_stats['compression_ratio']:.1f}x")

    # ── Save results ──
    save_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'out/experiments'))
    os.makedirs(save_dir, exist_ok=True)

    import csv, json
    for name, losses in [("baseline_gqa", baseline_losses), ("mla", mla_losses)]:
        with open(os.path.join(save_dir, f"{name}.csv"), 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["step", "loss"])
            for i, lv in enumerate(losses):
                writer.writerow([i, lv])

    meta = {
        "baseline_final_loss": baseline_losses[-1],
        "mla_final_loss": mla_losses[-1],
        "kv_cache_compression_ratio": cache_stats['compression_ratio'],
        "params_m": sum(p.numel() for p in mla_model.parameters()) / 1e6,
        "standard_kv_mb": cache_stats['standard_kv_bytes'] / 1e6,
        "mla_kv_mb": cache_stats['mla_latent_bytes'] / 1e6,
    }
    with open(os.path.join(save_dir, "mla_meta.json"), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    print(f"\nResults saved to {save_dir}")
    return {
        "baseline_losses": baseline_losses,
        "mla_losses": mla_losses,
        "cache_stats": cache_stats,
    }


if __name__ == "__main__":
    results = run_mla_experiment()
