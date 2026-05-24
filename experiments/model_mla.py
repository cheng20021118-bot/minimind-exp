"""
Multi-head Latent Attention (MLA)
===================================
Implementation of the compressed KV-cache attention mechanism from
DeepSeek-V2 (https://arxiv.org/abs/2405.04434).

Key idea: Instead of projecting Q/K/V to full multi-head dimensions and
caching full K/V heads, MLA compresses K and V into a shared latent
vector via a down-projection. Only this latent vector is cached during
decoding, dramatically reducing KV cache size (4-8x).

Architecture comparison:
  Standard MHA:    Q: h*d, K: h*d, V: h*d  → cache 2*h*d per layer
  GQA:             Q: h*d, K: n_kv*d, V: n_kv*d  → cache 2*n_kv*d
  MLA (ours):      Q: h*d, KV latent: d_l  → cache 1*d_l per layer
                    where d_l << h*d (typically d_l ≈ d or 2d)

Usage:
    from experiments.model_mla import MLAAttention
    # Replace Attention with MLAAttention in model config
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLAAttention(nn.Module):
    """
    Multi-head Latent Attention with compressed KV cache.

    Args:
        hidden_size: Model hidden dimension
        num_attention_heads: Number of query heads
        num_key_value_heads: Number of KV heads (for GQA-style, not used in
                             pure MLA but kept for compatibility)
        head_dim: Dimension per head
        kv_lora_rank: Rank of the KV compressed latent (d_c + d_hR in paper).
                      Smaller = more compression. Default: head_dim * 2
        q_lora_rank: Rank for Q compression (optional). Default: None (no Q compression)
        rope_scaling: RoPE config (for position embeddings)
        rms_norm_eps: Epsilon for RMSNorm
        dropout: Attention dropout rate
    """

    def __init__(
        self,
        hidden_size=768,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=None,
        kv_lora_rank=None,
        q_lora_rank=None,
        rope_theta=1000000.0,
        rms_norm_eps=1e-6,
        dropout=0.0,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.n_kv_heads = num_key_value_heads
        self.head_dim = head_dim or (hidden_size // num_attention_heads)

        # MLA latent rank (the compressed dimension for KV)
        # Per DeepSeek-V2: kv_lora_rank = d_c + d_hR
        # where d_c is the "compressed" dim and d_hR is per-head representation
        # We default to head_dim * 2 for reasonable compression
        self.kv_lora_rank = kv_lora_rank or (self.head_dim * 2)

        # Optional Q compression rank
        self.q_lora_rank = q_lora_rank

        # ── KV compression (MLA core) ──
        # Instead of separate k_proj, v_proj, we have a single
        # down-projection that produces a compressed latent:
        #   c_KV = DownProj(x)   shape: [batch, seq, kv_lora_rank]
        #
        # This latent is cached. During forward, it's up-projected
        # to reconstruct K and V components.

        self.kv_down_proj = nn.Linear(hidden_size, self.kv_lora_rank, bias=False)

        # Up-projection from latent to full KV heads
        # K: latent → num_heads * head_dim (or n_kv_heads * head_dim for GQA)
        # V: latent → n_kv_heads * head_dim
        self.k_up_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * self.head_dim, bias=False
        )
        self.v_up_proj = nn.Linear(
            self.kv_lora_rank, self.n_kv_heads * self.head_dim, bias=False
        )

        # ── Q projection ──
        if self.q_lora_rank is not None:
            self.q_down_proj = nn.Linear(hidden_size, self.q_lora_rank, bias=False)
            self.q_up_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        else:
            self.q_proj = nn.Linear(hidden_size, self.num_heads * self.head_dim, bias=False)

        # ── Output projection ──
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden_size, bias=False)

        # ── Normalization ──
        # DeepSeek applies RMSNorm to Q and K before attention (QK-Norm)
        self.q_norm = nn.LayerNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=rms_norm_eps)

        # For RoPE: we need to apply per-head RoPE (absorbed into computation)
        # In MLA, RoPE is applied to part of the latent, not the full K.
        # For simplicity, we apply RoPE after up-projecting K.
        self.rope_theta = rope_theta

        # RoPE frequency precomputation
        self._freqs_cos = None
        self._freqs_sin = None

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.is_causal = True

        # Will be set during forward
        self._seq_len_cos = None
        self._seq_len_sin = None

    def _precompute_rope(self, seq_len, device):
        """Precompute RoPE frequencies for given sequence length."""
        if self._freqs_cos is not None and self._seq_len_cos >= seq_len:
            return self._freqs_cos[:seq_len], self._freqs_sin[:seq_len]

        dim = self.head_dim
        freqs = 1.0 / (self.rope_theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
        t = torch.arange(seq_len, device=device)
        freqs = torch.outer(t, freqs).float()
        self._freqs_cos = torch.cos(freqs)
        self._freqs_sin = torch.sin(freqs)
        self._seq_len_cos = seq_len
        self._seq_len_sin = seq_len
        return self._freqs_cos, self._freqs_sin

    def _apply_rope(self, x, cos, sin):
        """Apply rotary position encoding to x (last dim must be even)."""
        half = x.shape[-1] // 2
        x_rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
        return x * cos + x_rotated * sin

    def forward(self, x, position_embeddings=None, past_key_value=None,
                use_cache=False, attention_mask=None):
        """
        MLA forward pass.

        Args:
            x: Input tensor [batch, seq_len, hidden_size]
            position_embeddings: (cos, sin) tuple for RoPE (optional)
            past_key_value: Cached KV latent tuple (k_rope_part, kv_latent) or None
            use_cache: Whether to return updated cached KV
            attention_mask: Attention mask

        Returns:
            output: [batch, seq_len, hidden_size]
            present_kv: Updated cache (if use_cache)
        """
        bsz, seq_len, _ = x.shape

        # ── 1. Q projection ──
        if self.q_lora_rank is not None:
            q = self.q_up_proj(self.q_down_proj(x))
        else:
            q = self.q_proj(x)
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim)

        # ── 2. KV compression latent ──
        kv_latent = self.kv_down_proj(x)  # [b, s, kv_lora_rank]

        # Cache management: if past_key_value exists, concatenate
        if past_key_value is not None:
            # past latent shape: [batch, past_len, kv_lora_rank]
            past_rope = past_key_value[0]  # RoPE portion of past K
            past_latent = past_key_value[1]  # compressed latent
            kv_latent = torch.cat([past_latent, kv_latent], dim=1)

        present_kv = None
        if use_cache:
            # For caching, we need to store:
            # 1. The full kv_latent (compressed)
            # 2. The RoPE-applied portion of K for the new tokens
            # (In a full MLA implementation, RoPE is absorbed differently,
            # but for simplicity we store the kv_latent and re-compute K)
            present_kv = (None, kv_latent)

        # ── 3. Reconstruct K and V from latent ──
        k = self.k_up_proj(kv_latent)  # [b, s, num_heads * head_dim]
        v = self.v_up_proj(kv_latent)  # [b, s, n_kv_heads * head_dim]

        # Handle GQA by repeating KV heads
        # (MLA normally uses full num_heads for K, but V can use n_kv_heads)
        k = k.view(bsz, kv_latent.shape[1], self.num_heads, self.head_dim)
        v = v.view(bsz, kv_latent.shape[1], self.n_kv_heads, self.head_dim)

        # Repeat KV heads for GQA
        n_rep = self.num_heads // self.n_kv_heads
        if n_rep > 1:
            v = v[:, :, :, None, :].expand(
                bsz, kv_latent.shape[1], self.n_kv_heads, n_rep, self.head_dim
            ).reshape(bsz, kv_latent.shape[1], self.num_heads, self.head_dim)

        # ── 4. Apply RoPE to Q and K ──
        cos, sin = position_embeddings if position_embeddings is not None else \
            self._precompute_rope(max(seq_len, kv_latent.shape[1]), x.device)

        cos_k = cos[:kv_latent.shape[1]].unsqueeze(1)  # [kv_len, 1, head_dim]
        sin_k = sin[:kv_latent.shape[1]].unsqueeze(1)
        cos_q = cos[:seq_len].unsqueeze(1)
        sin_q = sin[:seq_len].unsqueeze(1)

        # QK-Norm before RoPE (following DeepSeek)
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Apply RoPE
        q_rot = self._apply_rope(q, cos_q, sin_q)
        k_rot = self._apply_rope(k, cos_k, sin_k)

        # ── 5. Scaled Dot-Product Attention ──
        q_rot = q_rot.transpose(1, 2)  # [b, n_heads, seq, head_dim]
        k_rot = k_rot.transpose(1, 2)  # [b, n_heads, kv_len, head_dim]
        v = v.transpose(1, 2)  # [b, n_heads, kv_len, head_dim]

        # Use flash attention if available and applicable
        flash = hasattr(F, 'scaled_dot_product_attention')
        if flash and seq_len > 1:
            output = F.scaled_dot_product_attention(
                q_rot, k_rot, v,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=(past_key_value is None and self.is_causal)
            )
        else:
            scores = (q_rot @ k_rot.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if self.is_causal and past_key_value is None:
                causal_mask = torch.triu(
                    torch.full((seq_len, kv_latent.shape[1]), float("-inf"),
                               device=scores.device), diagonal=1)
                scores = scores + causal_mask
            if attention_mask is not None:
                mask = (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
                scores = scores + mask
            output = self.attn_dropout(
                F.softmax(scores.float(), dim=-1).type_as(q_rot)
            ) @ v

        # ── 6. Output projection ──
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))

        return output, present_kv
