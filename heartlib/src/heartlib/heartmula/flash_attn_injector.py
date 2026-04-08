from __future__ import annotations

import math
import threading
from typing import Optional

import torch

_KERNEL_INIT_LOCK = threading.Lock()
_FLASH_ATTN_FUNC = None
_FLASH_ATTN_AVAILABLE = None
_FLASH_ATTN_LOAD_ERROR = None


def _load_flash_attn_func():
    global _FLASH_ATTN_FUNC, _FLASH_ATTN_AVAILABLE, _FLASH_ATTN_LOAD_ERROR

    if _FLASH_ATTN_AVAILABLE is not None:
        return _FLASH_ATTN_FUNC

    with _KERNEL_INIT_LOCK:
        if _FLASH_ATTN_AVAILABLE is not None:
            return _FLASH_ATTN_FUNC

        try:
            from kernels import get_kernel

            last_error = None
            for repo_id in (
                "kernels-community/vllm-flash-attn3",
                "kernels-community/flash-attn3",
            ):
                try:
                    kernel_module = get_kernel(repo_id)
                    flash_attn_func = getattr(kernel_module, "flash_attn_func", None)
                    if flash_attn_func is None:
                        raise AttributeError(f"{repo_id} does not expose flash_attn_func")
                    _FLASH_ATTN_FUNC = flash_attn_func
                    _FLASH_ATTN_AVAILABLE = True
                    _FLASH_ATTN_LOAD_ERROR = None
                    print(f"HeartMuLa runtime acceleration: loaded FA3 kernel from {repo_id}.")
                    return _FLASH_ATTN_FUNC
                except Exception as exc:
                    last_error = exc

            _FLASH_ATTN_AVAILABLE = False
            _FLASH_ATTN_LOAD_ERROR = last_error
        except Exception as exc:
            _FLASH_ATTN_AVAILABLE = False
            _FLASH_ATTN_LOAD_ERROR = exc

    return _FLASH_ATTN_FUNC


def flash_attn_llama_forward(self, x, *, mask=None, input_pos=None, **kwargs):
    del kwargs
    flash_attn_func = _load_flash_attn_func()
    if flash_attn_func is None:
        raise RuntimeError("FA3 kernel is unavailable")
    b, s_x, _ = x.shape
    y: Optional[torch.Tensor] = x
    q_per_kv = self.num_heads // self.num_kv_heads

    q = self.q_proj(x).view(b, s_x, self.num_kv_heads * q_per_kv, self.head_dim)
    if getattr(self, "pos_embeddings", None) is not None:
        try:
            q = self.pos_embeddings(q, input_pos=input_pos)
        except TypeError:
            q = self.pos_embeddings(q, input_pos)
    q = q.transpose(1, 2)
    if getattr(self, "q_norm", None) is not None:
        q = self.q_norm(q)

    cache_enabled = getattr(self, "cache_enabled", getattr(self, "kv_cache", None) is not None)
    if y is None:
        if self.kv_cache is None or not cache_enabled:
            raise ValueError("Must provide y input or enable kv_cache for streaming decoding")
        k = self.kv_cache.k_cache
        v = self.kv_cache.v_cache
    else:
        s_y = y.shape[1]
        k = self.k_proj(y).view(b, s_y, self.num_kv_heads, self.head_dim)
        v = self.v_proj(y).view(b, s_y, self.num_kv_heads, self.head_dim)
        if getattr(self, "pos_embeddings", None) is not None:
            try:
                k = self.pos_embeddings(k, input_pos=input_pos)
            except TypeError:
                k = self.pos_embeddings(k, input_pos)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if getattr(self, "k_norm", None) is not None:
            k = self.k_norm(k)
        if self.kv_cache is not None and cache_enabled:
            k, v = self.kv_cache.update(k, v)

    if self.num_heads != self.num_kv_heads:
        expand_shape = (b, self.num_kv_heads, q_per_kv, -1, self.head_dim)
        k = k.unsqueeze(2).expand(expand_shape).flatten(1, 2)
        v = v.unsqueeze(2).expand(expand_shape).flatten(1, 2)

    q = q.transpose(1, 2).contiguous()
    k = k.transpose(1, 2).contiguous()
    v = v.transpose(1, 2).contiguous()

    if mask is not None and mask.dtype != torch.bool:
        raise RuntimeError("FA3 kernel path only supports boolean causal masks in HeartMuLa runtime")

    out = flash_attn_func(
        q,
        k,
        v,
        causal=True,
        dropout_p=0.0 if not self.training else self.attn_dropout,
        softmax_scale=1.0 / math.sqrt(self.head_dim),
    )
    if isinstance(out, tuple):
        out = out[0]
    out = out.reshape(b, s_x, -1)
    return self.output_proj(out)


def inject_flashattention(module) -> bool:
    if _load_flash_attn_func() is None:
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


def get_flashattention_status() -> tuple[bool, str | None]:
    _load_flash_attn_func()
    if _FLASH_ATTN_AVAILABLE:
        return True, None
    return False, None if _FLASH_ATTN_LOAD_ERROR is None else str(_FLASH_ATTN_LOAD_ERROR)
