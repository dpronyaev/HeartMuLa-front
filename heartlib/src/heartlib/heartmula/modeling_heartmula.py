import torch
import torch.nn as nn
from .configuration_heartmula import HeartMuLaConfig
from transformers.modeling_utils import PreTrainedModel
import torch
import torch.nn as nn
import torchtune
from torchtune.models import llama3_2
from typing import Tuple
import weakref

from .acceleration import compile_module_with_aoti, enable_cuda_runtime_optimizations
from .flash_attn_injector import get_flashattention_status, inject_flashattention


def llama3_2_3B() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=28,
        num_heads=24,
        num_kv_heads=8,
        embed_dim=3072,
        max_seq_len=8192,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )


def llama3_2_300M() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=3,
        num_heads=8,
        num_kv_heads=4,
        embed_dim=3072,
        max_seq_len=2048,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )


def llama3_2_7B() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=32,
        num_heads=32,
        num_kv_heads=8,
        embed_dim=4096,
        max_seq_len=8192,
        intermediate_dim=14336,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )


def llama3_2_400M() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=4,
        num_heads=8,
        num_kv_heads=4,
        embed_dim=3072,
        max_seq_len=2048,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )  # 减少了num_heads和num_kv_heads之间的倍速，提升了精确度，但降低了效率


FLAVORS = {
    "llama-3B": llama3_2_3B,
    "llama-300M": llama3_2_300M,
    "llama-7B": llama3_2_7B,
    "llama-400M": llama3_2_400M,
}


def _prepare_transformer(model):
    embed_dim = model.tok_embeddings.embedding_dim
    model.tok_embeddings = nn.Identity()
    model.output = nn.Identity()
    return model, embed_dim


def _create_causal_mask(seq_len: int, device: torch.device):
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


def _index_causal_mask(mask: torch.Tensor, input_pos: torch.Tensor):
    r = mask[input_pos, :]
    return r


def _multinomial_sample_one_no_sync(
    probs,
):  # Does multinomial sampling without a cuda synchronization
    q = torch.empty_like(probs).exponential_(1)
    return torch.argmax(probs / q, dim=-1, keepdim=True).to(dtype=torch.int)


def sample_topk(logits: torch.Tensor, topk: int, temperature: float):
    logits = logits / temperature

    filter_value: float = -float("Inf")
    indices_to_remove = logits < torch.topk(logits, topk)[0][..., -1, None]
    scores_processed = logits.masked_fill(indices_to_remove, filter_value)
    scores_processed = torch.nn.functional.log_softmax(scores_processed, dim=-1)
    probs = torch.nn.functional.softmax(scores_processed, dim=-1)

    sample_token = _multinomial_sample_one_no_sync(probs)
    return sample_token


class SmartKVCache(torchtune.modules.kv_cache.KVCache):
    def __init__(self, *args, shared_pos=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.shared_pos = shared_pos

    def update(self, k_val: torch.Tensor, v_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = k_val.shape[0]
        cache_heads = self.k_cache.shape[1]
        max_seq_len = self.k_cache.shape[2]

        if k_val.dim() != 4:
            raise ValueError("k_val must be 4D")

        if k_val.size(1) == cache_heads:
            k = k_val
            v = v_val
        elif k_val.size(2) == cache_heads:
            k = k_val.permute(0, 2, 1, 3)
            v = v_val.permute(0, 2, 1, 3)
        else:
            in_heads = k_val.size(1)
            if in_heads % cache_heads != 0:
                raise ValueError(f"KV heads mismatch: {in_heads} vs {cache_heads}")
            group = in_heads // cache_heads
            k = k_val.view(batch_size, cache_heads, group, k_val.size(2), k_val.size(3)).mean(dim=2)
            v = v_val.view(batch_size, cache_heads, group, v_val.size(2), v_val.size(3)).mean(dim=2)

        seq_len = k.size(2)
        head_dim = k.size(3)
        batch_indices = torch.arange(batch_size, device=k_val.device)
        input_pos = self.shared_pos[:batch_size] if self.shared_pos is not None else None

        if seq_len == 1:
            if input_pos is None:
                pos = self.cache_pos[:batch_size]
            else:
                pos = input_pos.view(-1) if input_pos.dim() == 2 else input_pos
            pos = pos.clamp(0, max_seq_len - 1)
            self.k_cache[batch_indices, :, pos, :] = k.view(batch_size, cache_heads, head_dim)
            self.v_cache[batch_indices, :, pos, :] = v.view(batch_size, cache_heads, head_dim)
            self.cache_pos[:batch_size] = (pos + 1).clamp(0, max_seq_len)
            return self.k_cache, self.v_cache

        pos = self.cache_pos[:batch_size].clone().clamp(0, max_seq_len - 1)
        for idx in range(seq_len):
            self.k_cache[batch_indices, :, pos, :] = k[:, :, idx, :]
            self.v_cache[batch_indices, :, pos, :] = v[:, :, idx, :]
            pos = (pos + 1).clamp(0, max_seq_len - 1)
        self.cache_pos[:batch_size] = pos
        return self.k_cache, self.v_cache

    def reset(self):
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.cache_pos.zero_()


def replace_kv_cache(module: nn.Module, device: torch.device = None, shared_pos: torch.Tensor = None):
    for name, child in module.named_children():
        if isinstance(child, torchtune.modules.kv_cache.KVCache):
            new_cache = SmartKVCache(
                batch_size=child.batch_size,
                max_seq_len=child.k_cache.shape[2],
                num_heads=child.k_cache.shape[1],
                head_dim=child.k_cache.shape[3],
                dtype=child.k_cache.dtype,
                shared_pos=shared_pos,
            )
            new_cache.load_state_dict(child.state_dict())
            target_device = device if device is not None else child.k_cache.device
            new_cache.to(target_device)
            setattr(module, name, new_cache)
        else:
            replace_kv_cache(child, device=device, shared_pos=shared_pos)


class BackboneDecodeWrapper(nn.Module):
    def __init__(self, parent: "HeartMuLa"):
        super().__init__()
        object.__setattr__(self, "_parent_ref", weakref.ref(parent))

    @property
    def parent(self) -> "HeartMuLa":
        parent = self._parent_ref()
        if parent is None:
            raise RuntimeError("HeartMuLa parent has been garbage collected")
        return parent

    def forward(self, hidden_states: torch.Tensor, input_pos: torch.Tensor, mask: torch.Tensor):
        return self.parent.backbone(hidden_states, input_pos=input_pos, mask=mask)


class DecoderPrefixWrapper(nn.Module):
    def __init__(self, parent: "HeartMuLa"):
        super().__init__()
        object.__setattr__(self, "_parent_ref", weakref.ref(parent))

    @property
    def parent(self) -> "HeartMuLa":
        parent = self._parent_ref()
        if parent is None:
            raise RuntimeError("HeartMuLa parent has been garbage collected")
        return parent

    def forward(self, hidden_states: torch.Tensor, input_pos: torch.Tensor, mask: torch.Tensor):
        return self.parent.decoder(
            self.parent.projection(hidden_states),
            input_pos=input_pos,
            mask=mask,
        )


class DecoderStepWrapper(nn.Module):
    def __init__(self, parent: "HeartMuLa"):
        super().__init__()
        object.__setattr__(self, "_parent_ref", weakref.ref(parent))

    @property
    def parent(self) -> "HeartMuLa":
        parent = self._parent_ref()
        if parent is None:
            raise RuntimeError("HeartMuLa parent has been garbage collected")
        return parent

    def forward(self, hidden_states: torch.Tensor, input_pos: torch.Tensor, mask: torch.Tensor):
        return self.parent.decoder(
            self.parent.projection(hidden_states),
            input_pos=input_pos,
            mask=mask,
        )


class HeartMuLa(PreTrainedModel):
    config_class = HeartMuLaConfig

    def __init__(
        self,
        config: HeartMuLaConfig,
    ):
        super(HeartMuLa, self).__init__(config)

        self.config = config

        self.backbone, backbone_dim = _prepare_transformer(
            FLAVORS[config.backbone_flavor]()
        )
        self.decoder, decoder_dim = _prepare_transformer(
            FLAVORS[config.decoder_flavor]()
        )
        self.register_buffer(
            "input_pos_bucket",
            torch.zeros(1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "input_pos_decoder_bucket",
            torch.zeros(1, dtype=torch.long),
            persistent=False,
        )
        replace_kv_cache(self.backbone, shared_pos=self.input_pos_bucket)
        replace_kv_cache(self.decoder, shared_pos=self.input_pos_decoder_bucket)

        self.text_embeddings = nn.Embedding(config.text_vocab_size, backbone_dim)
        self.audio_embeddings = nn.Embedding(
            config.audio_vocab_size * config.audio_num_codebooks, backbone_dim
        )
        self.unconditional_text_embedding = nn.Embedding(1, backbone_dim)

        self.projection = nn.Linear(backbone_dim, decoder_dim, bias=False)
        self.codebook0_head = nn.Linear(
            backbone_dim, config.audio_vocab_size, bias=False
        )
        self.audio_head = nn.Parameter(
            torch.empty(
                config.audio_num_codebooks - 1, decoder_dim, config.audio_vocab_size
            )
        )
        self.muq_linear = nn.Linear(config.muq_dim, backbone_dim)
        self._runtime_flash_attn_enabled = False
        self._runtime_aoti_enabled = False
        self._runtime_aoti_failed = False
        self._decode_backbone_wrapper = BackboneDecodeWrapper(self)
        self._decoder_prefix_wrapper = DecoderPrefixWrapper(self)
        self._decoder_step_wrapper = DecoderStepWrapper(self)
        self.post_init()

    def set_backbone_input_pos(self, input_pos: torch.Tensor):
        if input_pos is None:
            return
        if self.input_pos_bucket.device != input_pos.device:
            self.input_pos_bucket = self.input_pos_bucket.to(input_pos.device)
        batch_size = input_pos.shape[0]
        if self.input_pos_bucket.shape[0] < batch_size:
            raise ValueError("input_pos_bucket too small for batch size")
        if input_pos.dim() == 2:
            self.input_pos_bucket[:batch_size].copy_(input_pos[:, -1])
        else:
            self.input_pos_bucket[:batch_size].copy_(input_pos)

    def set_decoder_input_pos(self, input_pos: torch.Tensor):
        if input_pos is None:
            return
        if self.input_pos_decoder_bucket.device != input_pos.device:
            self.input_pos_decoder_bucket = self.input_pos_decoder_bucket.to(input_pos.device)
        batch_size = input_pos.shape[0]
        if self.input_pos_decoder_bucket.shape[0] < batch_size:
            raise ValueError("input_pos_decoder_bucket too small for batch size")
        if input_pos.dim() == 2:
            self.input_pos_decoder_bucket[:batch_size].copy_(input_pos[:, -1])
        else:
            self.input_pos_decoder_bucket[:batch_size].copy_(input_pos)

    def setup_caches(self, max_batch_size: int):
        dtype = next(self.parameters()).dtype
        device = next(self.parameters()).device

        try:
            self.reset_caches()
        except RuntimeError:
            pass

        self.backbone.setup_caches(max_batch_size, dtype)
        self.decoder.setup_caches(
            max_batch_size,
            dtype,
            decoder_max_seq_len=self.config.audio_num_codebooks,
        )
        if self.input_pos_bucket.shape[0] < max_batch_size:
            self.input_pos_bucket = torch.zeros(max_batch_size, dtype=torch.long, device=device)
            self.register_buffer("input_pos_bucket", self.input_pos_bucket, persistent=False)
        if self.input_pos_decoder_bucket.shape[0] < max_batch_size:
            self.input_pos_decoder_bucket = torch.zeros(max_batch_size, dtype=torch.long, device=device)
            self.register_buffer("input_pos_decoder_bucket", self.input_pos_decoder_bucket, persistent=False)
        replace_kv_cache(self.backbone, device=device, shared_pos=self.input_pos_bucket)
        replace_kv_cache(self.decoder, device=device, shared_pos=self.input_pos_decoder_bucket)

        self.register_buffer(
            "backbone_causal_mask",
            _create_causal_mask(self.backbone.max_seq_len, device),
        )
        self.register_buffer(
            "decoder_causal_mask",
            _create_causal_mask(self.config.audio_num_codebooks, device),
        )

    def configure_runtime_acceleration(
        self,
        *,
        enable_flash_attn: bool = True,
        enable_aoti: bool = True,
        max_batch_size: int = 2,
        max_compile_seq_len: int | None = None,
    ) -> None:
        if not torch.cuda.is_available():
            return

        enable_cuda_runtime_optimizations()

        if enable_flash_attn and not self._runtime_flash_attn_enabled:
            try:
                injected = inject_flashattention(self.backbone)
                injected = inject_flashattention(self.decoder) or injected
                self._runtime_flash_attn_enabled = injected
                if injected:
                    print("HeartMuLa runtime acceleration: FA3 kernel enabled.")
                else:
                    available, error = get_flashattention_status()
                    if not available and error:
                        print(f"HeartMuLa runtime acceleration: FA3 kernel unavailable: {error}")
                    else:
                        print("HeartMuLa runtime acceleration: FA3 kernel available but no layers were patched.")
            except Exception as exc:
                self._runtime_flash_attn_enabled = False
                print(f"HeartMuLa runtime acceleration: FA3 kernel patch failed: {exc}")
        elif enable_flash_attn and self._runtime_flash_attn_enabled:
            print("HeartMuLa runtime acceleration: FA3 kernel already enabled.")
        elif not enable_flash_attn:
            print("HeartMuLa runtime acceleration: FA3 kernel disabled by configuration.")

        if not enable_aoti or self._runtime_aoti_enabled or self._runtime_aoti_failed:
            if not enable_aoti:
                print("HeartMuLa runtime acceleration: AoTI disabled by configuration.")
            elif self._runtime_aoti_enabled:
                print("HeartMuLa runtime acceleration: AoTI already enabled.")
            elif self._runtime_aoti_failed:
                print("HeartMuLa runtime acceleration: AoTI previously failed; using eager fallback.")
            return

        del max_batch_size, max_compile_seq_len
        print(
            "HeartMuLa runtime acceleration: AoTI skipped for decode path because KV-cache mutation "
            "is not torch.export-safe in the current architecture."
        )
        self._runtime_aoti_failed = True

    def _compile_decode_wrappers_with_aoti(
        self,
        *,
        max_batch_size: int,
    ) -> None:
        if self._runtime_aoti_enabled:
            return

        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        hidden_dim = self.text_embeddings.embedding_dim
        batch_dim = torch.export.Dim("batch", min=1, max=max_batch_size)

        backbone_hidden = torch.zeros(
            max_batch_size,
            1,
            hidden_dim,
            device=device,
            dtype=dtype,
        )
        backbone_input_pos = torch.zeros(
            max_batch_size,
            1,
            device=device,
            dtype=torch.long,
        )
        backbone_mask = _index_causal_mask(self.backbone_causal_mask, backbone_input_pos)
        self.set_backbone_input_pos(backbone_input_pos)
        compile_module_with_aoti(
            self._decode_backbone_wrapper,
            sample_args=(backbone_hidden, backbone_input_pos, backbone_mask),
            dynamic_shapes={
                "hidden_states": {0: batch_dim},
                "input_pos": {0: batch_dim},
                "mask": {0: batch_dim},
            },
        )

        prefix_hidden = torch.zeros(
            max_batch_size,
            2,
            hidden_dim,
            device=device,
            dtype=dtype,
        )
        prefix_input_pos = torch.arange(0, 2, device=device, dtype=torch.long).unsqueeze(0).repeat(max_batch_size, 1)
        prefix_mask = _index_causal_mask(self.decoder_causal_mask, prefix_input_pos)
        self.set_decoder_input_pos(prefix_input_pos)
        compile_module_with_aoti(
            self._decoder_prefix_wrapper,
            sample_args=(prefix_hidden, prefix_input_pos, prefix_mask),
            dynamic_shapes={
                "hidden_states": {0: batch_dim},
                "input_pos": {0: batch_dim},
                "mask": {0: batch_dim},
            },
        )

        step_hidden = torch.zeros(
            max_batch_size,
            1,
            hidden_dim,
            device=device,
            dtype=dtype,
        )
        step_input_pos = torch.zeros(
            max_batch_size,
            1,
            device=device,
            dtype=torch.long,
        )
        step_mask = _index_causal_mask(self.decoder_causal_mask, step_input_pos)
        self.set_decoder_input_pos(step_input_pos)
        compile_module_with_aoti(
            self._decoder_step_wrapper,
            sample_args=(step_hidden, step_input_pos, step_mask),
            dynamic_shapes={
                "hidden_states": {0: batch_dim},
                "input_pos": {0: batch_dim},
                "mask": {0: batch_dim},
            },
        )

    def generate_frame(
        self,
        tokens: torch.Tensor,
        tokens_mask: torch.Tensor,
        input_pos: torch.Tensor,
        temperature: float,
        topk: int,
        cfg_scale: float,
        continuous_segments: torch.Tensor = None,
        starts=None,
    ) -> torch.Tensor:
        b, s, _ = tokens.size()

        assert self.backbone.caches_are_enabled(), "backbone caches are not enabled"
        curr_backbone_mask = _index_causal_mask(self.backbone_causal_mask, input_pos)

        uncond_mask = None
        if cfg_scale > 1.0 and b > 1:
            actual_B = b // 2
            uncond_mask = torch.cat(
                [
                    torch.zeros(actual_B, dtype=torch.bool, device=tokens.device),
                    torch.ones(actual_B, dtype=torch.bool, device=tokens.device),
                ]
            )

        embeds = self._embed_tokens(tokens, uncond_mask=uncond_mask)
        masked_embeds = embeds * tokens_mask.unsqueeze(-1)
        h = masked_embeds.sum(dim=2, dtype=embeds.dtype)  # merge
        if continuous_segments is not None:
            continuous_segments = self.muq_linear(continuous_segments)
            if uncond_mask is not None:
                uncond_embed = self.unconditional_text_embedding(
                    torch.zeros(1, device=tokens.device, dtype=torch.long)
                )
                mask_expanded = uncond_mask.view(b, 1).expand_as(continuous_segments)
                continuous_segments = torch.where(
                    mask_expanded, uncond_embed, continuous_segments
                )
            batch_indices = torch.arange(h.shape[0], device=h.device)
            h[batch_indices, starts] = continuous_segments
        if (
            self._runtime_aoti_enabled
            and continuous_segments is None
            and input_pos.shape[1] == 1
        ):
            self.set_backbone_input_pos(input_pos)
            h = self._decode_backbone_wrapper(h, input_pos, curr_backbone_mask)
        else:
            self.set_backbone_input_pos(input_pos)
            h = self.backbone(h, input_pos=input_pos, mask=curr_backbone_mask)
        last_h = h[:, -1, :]  # the last frame
        c0_logits = self.codebook0_head(last_h)  # only predict the audio part

        if cfg_scale > 1.0 and b > 1 and (b % 2 == 0):
            actual_B = b // 2
            cond_logits = c0_logits[:actual_B, :]
            uncond_logits = c0_logits[actual_B:, :]
            guided_logits = uncond_logits + (cond_logits - uncond_logits) * cfg_scale
            c0_sample = sample_topk(guided_logits, topk, temperature)
            c0_sample = c0_sample.repeat(
                2, 1
            )  # repeat to both branches to keep alignment
        else:
            c0_sample = sample_topk(c0_logits, topk, temperature)

        c0_embed = self._embed_audio(0, c0_sample)

        self.decoder.reset_caches()
        curr_h = torch.cat([last_h.unsqueeze(1), c0_embed], dim=1)
        curr_sample = c0_sample.clone()
        curr_pos = (
            torch.arange(0, curr_h.size(1), device=curr_h.device)
            .unsqueeze(0)
            .repeat(curr_h.size(0), 1)
        )
        curr_h = curr_h.to(embeds.dtype)
        curr_decoder_mask = _index_causal_mask(self.decoder_causal_mask, curr_pos)
        if self._runtime_aoti_enabled:
            self.set_decoder_input_pos(curr_pos)
            decoder_h = self._decoder_prefix_wrapper(curr_h, curr_pos, curr_decoder_mask)
        else:
            self.set_decoder_input_pos(curr_pos)
            decoder_h = self.decoder(
                self.projection(curr_h), input_pos=curr_pos, mask=curr_decoder_mask
            )
        for i in range(1, self.config.audio_num_codebooks):
            ci_logits = torch.mm(decoder_h[:, -1, :], self.audio_head[i - 1])
            if cfg_scale > 1.0 and b > 1 and (b % 2 == 0):
                actual_B = b // 2
                cond_ci = ci_logits[:actual_B, :]
                uncond_ci = ci_logits[actual_B:, :]
                guided_ci = uncond_ci + (cond_ci - uncond_ci) * cfg_scale

                ci_sample = sample_topk(guided_ci, topk, temperature)
                ci_sample = ci_sample.repeat(2, 1)
            else:
                ci_sample = sample_topk(ci_logits, topk, temperature)
            ci_embed = self._embed_audio(i, ci_sample)
            curr_h = ci_embed
            curr_sample = torch.cat([curr_sample, ci_sample], dim=1)
            curr_pos = curr_pos[:, -1:] + 1
            if i < self.config.audio_num_codebooks - 1:
                curr_decoder_mask = _index_causal_mask(self.decoder_causal_mask, curr_pos)
                if self._runtime_aoti_enabled:
                    self.set_decoder_input_pos(curr_pos)
                    decoder_h = self._decoder_step_wrapper(curr_h, curr_pos, curr_decoder_mask)
                else:
                    self.set_decoder_input_pos(curr_pos)
                    decoder_h = self.decoder(
                        self.projection(curr_h), input_pos=curr_pos, mask=curr_decoder_mask
                    )

        return curr_sample

    def reset_caches(self):
        self.backbone.reset_caches()
        self.decoder.reset_caches()

    def _embed_local_audio(self, tokens):
        """the token from 0-30"""
        audio_tokens = tokens + (
            self.config.audio_vocab_size
            * torch.arange(self.config.audio_num_codebooks - 1, device=tokens.device)
        )
        audio_embeds = self.audio_embeddings(audio_tokens.view(-1)).reshape(
            tokens.size(0), tokens.size(1), self.config.audio_num_codebooks - 1, -1
        )
        return audio_embeds

    def _embed_audio(self, codebook: int, tokens: torch.Tensor) -> torch.Tensor:
        return self.audio_embeddings(tokens + codebook * self.config.audio_vocab_size)

    def _embed_tokens(
        self, tokens: torch.Tensor, uncond_mask: torch.Tensor | None
    ) -> torch.Tensor:
        B, S, _ = tokens.size()
        text_embeds = self.text_embeddings(tokens[:, :, -1])

        if uncond_mask is not None:
            uncond_text_embed = self.unconditional_text_embedding(
                torch.zeros(1, device=tokens.device, dtype=torch.long)
            )
            mask_expanded = uncond_mask.view(B, 1, 1).expand_as(text_embeds)
            text_embeds = torch.where(
                mask_expanded,
                uncond_text_embed,
                text_embeds,
            )

        text_embeds = text_embeds.unsqueeze(-2)

        audio_tokens = tokens[:, :, :-1] + (
            self.config.audio_vocab_size
            * torch.arange(self.config.audio_num_codebooks, device=tokens.device)
        )
        audio_embeds = self.audio_embeddings(audio_tokens.view(-1)).reshape(
            tokens.size(0), tokens.size(1), self.config.audio_num_codebooks, -1
        )
        return torch.cat([audio_embeds, text_embeds], dim=-2)
