from __future__ import annotations

import math

import torch

try:
    from flash_attn.flash_attn_interface import flash_attn_func

    _FLASH_ATTN_AVAILABLE = True
except Exception:
    _FLASH_ATTN_AVAILABLE = False


def flash_attn_llama_forward(self, x, *, mask=None, input_pos=None, **kwargs):
    del mask, kwargs
    batch_size, seq_len, hidden_dim = x.shape
    x_norm = self.q_norm(x)
    qkv = self.qkv(x_norm)
    q, k, v = qkv.split(hidden_dim, dim=-1)
    q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
    k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
    v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
    q, k = self.rope(q, k, input_pos)

    if getattr(self, "kv_cache", None) is not None and self.kv_cache is not None:
        k_val = k.permute(0, 2, 1, 3)
        v_val = v.permute(0, 2, 1, 3)
        max_seq_len = self.kv_cache.k_cache.shape[2]
        kv_heads = self.kv_cache.k_cache.shape[1]

        if input_pos is not None:
            pos = input_pos.clamp(0, max_seq_len - 1)
            if pos.dim() == 1:
                pos = pos.view(batch_size, -1)
        else:
            pos = self.kv_cache.cache_pos[:batch_size].view(batch_size, -1)

        pos_expanded = pos.unsqueeze(1).expand(batch_size, kv_heads, pos.shape[1])
        k_cache_view = self.kv_cache.k_cache.view(batch_size * kv_heads, max_seq_len, self.head_dim)
        v_cache_view = self.kv_cache.v_cache.view(batch_size * kv_heads, max_seq_len, self.head_dim)
        k_view = k_val.reshape(batch_size * kv_heads, pos.shape[1], self.head_dim)
        v_view = v_val.reshape(batch_size * kv_heads, pos.shape[1], self.head_dim)
        pos_view = pos_expanded.reshape(batch_size * kv_heads, pos.shape[1])
        index = pos_view.unsqueeze(-1).expand(-1, -1, self.head_dim)
        k_cache_view.scatter_(1, index, k_view)
        v_cache_view.scatter_(1, index, v_view)
        self.kv_cache.k_cache = k_cache_view.view(batch_size, kv_heads, max_seq_len, self.head_dim)
        self.kv_cache.v_cache = v_cache_view.view(batch_size, kv_heads, max_seq_len, self.head_dim)
        new_pos = pos.max(dim=1).values + 1
        self.kv_cache.cache_pos[:batch_size] = torch.maximum(self.kv_cache.cache_pos[:batch_size], new_pos)
        k = self.kv_cache.k_cache.permute(0, 2, 1, 3)
        v = self.kv_cache.v_cache.permute(0, 2, 1, 3)
        current_seq_len = new_pos.max()
        k = k[:, :current_seq_len, :, :].contiguous()
        v = v[:, :current_seq_len, :, :].contiguous()

    if self.num_kv_heads != self.num_heads:
        repeat = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(repeat, dim=2)
        v = v.repeat_interleave(repeat, dim=2)

    out = flash_attn_func(
        q,
        k,
        v,
        causal=True,
        dropout_p=0.0 if not self.training else self.attn_dropout,
        softmax_scale=1.0 / math.sqrt(self.head_dim),
    )
    out = out.reshape(batch_size, seq_len, hidden_dim)
    return self.output_proj(out)


def inject_flashattention(module) -> bool:
    if not _FLASH_ATTN_AVAILABLE:
        return False

    changed = False
    for layer in getattr(module, "layers", []):
        attn = getattr(layer, "attn", None) or getattr(layer, "self_attn", None)
        if attn is None:
            continue
        try:
            if not hasattr(attn, "_orig_forward"):
                attn._orig_forward = attn.forward
            attn.forward = flash_attn_llama_forward.__get__(attn, attn.__class__)
            changed = True
        except Exception:
            continue
    return changed
