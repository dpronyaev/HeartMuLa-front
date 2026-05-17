import os
import torch
from .models.flow_matching import FlowMatching
from .models.sq_codec import ScalarModel
from .configuration_heartcodec import HeartCodecConfig
from transformers.modeling_utils import PreTrainedModel
import math
import numpy as np
from ..heartmula.acceleration import compile_module_with_aoti, enable_cuda_runtime_optimizations


def _kaiming_init(param: torch.Tensor) -> None:
    if param.ndim >= 2:
        torch.nn.init.kaiming_uniform_(param, a=math.sqrt(5))
    else:
        bound = 1.0 / max(param.numel() ** 0.5, 1)
        torch.nn.init.uniform_(param, -bound, bound)


def _load_checkpoint(checkpoint_path: str) -> "dict | None":
    """Load a checkpoint from a directory, handling single-file and sharded safetensors."""
    import glob
    import json

    # Try single-file safetensors first
    sf_single = os.path.join(checkpoint_path, "model.safetensors")
    if os.path.isfile(sf_single):
        try:
            from safetensors.torch import load_file
            return load_file(sf_single, device="cpu")
        except Exception as exc:
            print(f"[weight_norm] Failed to load {sf_single}: {exc}")

    # Try sharded safetensors via index
    sf_index = os.path.join(checkpoint_path, "model.safetensors.index.json")
    if os.path.isfile(sf_index):
        try:
            from safetensors.torch import load_file
            with open(sf_index, encoding="utf-8") as f:
                index = json.load(f)
            shard_files = sorted(set(index["weight_map"].values()))
            merged: dict = {}
            for shard in shard_files:
                merged.update(load_file(os.path.join(checkpoint_path, shard), device="cpu"))
            return merged
        except Exception as exc:
            print(f"[weight_norm] Failed to load sharded safetensors: {exc}")

    # Try any .safetensors file
    for sf_path in sorted(glob.glob(os.path.join(checkpoint_path, "*.safetensors"))):
        try:
            from safetensors.torch import load_file
            print(f"[weight_norm] Loading checkpoint from {sf_path}")
            return load_file(sf_path, device="cpu")
        except Exception as exc:
            print(f"[weight_norm] Failed to load {sf_path}: {exc}")

    # Try pytorch_model.bin (single or sharded)
    bin_single = os.path.join(checkpoint_path, "pytorch_model.bin")
    if os.path.isfile(bin_single):
        try:
            try:
                return torch.load(bin_single, map_location="cpu", weights_only=True)
            except TypeError:
                return torch.load(bin_single, map_location="cpu")
        except Exception as exc:
            print(f"[weight_norm] Failed to load {bin_single}: {exc}")

    # Try any .bin file
    for bin_path in sorted(glob.glob(os.path.join(checkpoint_path, "*.bin"))):
        try:
            print(f"[weight_norm] Loading checkpoint from {bin_path}")
            try:
                return torch.load(bin_path, map_location="cpu", weights_only=True)
            except TypeError:
                return torch.load(bin_path, map_location="cpu")
        except Exception as exc:
            print(f"[weight_norm] Failed to load {bin_path}: {exc}")

    print(f"[weight_norm] No checkpoint file found in {checkpoint_path}")
    print(f"[weight_norm]   files: {os.listdir(checkpoint_path) if os.path.isdir(checkpoint_path) else 'dir not found'}")
    return None


def _find_in_ckpt(ckpt: dict, name: str, target_shape: tuple) -> "torch.Tensor | None":
    """Try every plausible key variation in the checkpoint for a model parameter name.

    Handles:
    - new weight_norm format (parametrizations.weight.original1) ↔ old format (weight_v/weight_g)
    - scalar_model.* prefix being present or absent in the checkpoint
    """
    # Build candidate key list: try name verbatim, then strip known prefixes, then remap formats
    candidates = []

    def _add(key: str) -> None:
        candidates.append(key)
        # Also try with/without "scalar_model." prefix
        if key.startswith("scalar_model."):
            candidates.append(key[len("scalar_model."):])
        else:
            candidates.append("scalar_model." + key)

    _add(name)

    # Map new → old weight_norm format
    if "parametrizations.weight.original1" in name:
        _add(name.replace("parametrizations.weight.original1", "weight_v"))
    if "parametrizations.weight.original0" in name:
        _add(name.replace("parametrizations.weight.original0", "weight_g"))

    for key in candidates:
        if key in ckpt:
            val = ckpt[key]
            if tuple(val.shape) == target_shape:
                return val
            # For weight_g (scalar magnitude), shape may be (C,1,1) vs (C,) — try squeezing
            if "weight_g" in key or "original0" in name:
                val_sq = val.reshape(target_shape) if val.numel() == math.prod(target_shape) else None
                if val_sq is not None:
                    return val_sq
    return None


def repair_weight_norm_zeros(model: torch.nn.Module, checkpoint_path: str | None = None) -> int:
    """Unconditionally restore all weight_norm and PReLU params from checkpoint.

    HuggingFace's from_pretrained corrupts parameters that exist under both
    scalar_model.* and _scalar_decode_wrapper.scalar_model.* paths because the
    MISSING _scalar_decode_wrapper.* keys may reinitialize the shared tensors
    after the correct values are loaded via scalar_model.*. The corruption is
    non-deterministic (random Kaiming init, oversized values, or zeros) and not
    reliably detectable by checking for NaN/zero alone.

    Strategy: ALWAYS restore from checkpoint. Fall back to heuristics only when
    the checkpoint has no entry for a given parameter.

    Returns total number of parameters restored.
    """
    # Collect all weight_norm param pairs: {base_path: {"0": (name, param), "1": ...}}
    wn_params: dict[str, dict[str, tuple]] = {}
    for name, param in model.named_parameters():
        if "parametrizations.weight.original" in name:
            base = name.rsplit(".original", 1)[0]
            idx = name.rsplit(".original", 1)[1]
            wn_params.setdefault(base, {})[idx] = (name, param)

    _G_MAX_SANE = 1e4  # per-channel magnitude sanity bound for original0

    # Load checkpoint once
    ckpt: dict | None = None
    if checkpoint_path is not None:
        ckpt = _load_checkpoint(checkpoint_path)

    if ckpt is not None:
        wn_ckpt_keys = [k for k in ckpt.keys() if any(s in k for s in ("original0", "original1", "weight_g", "weight_v", "parametrizations"))]
        print(f"[weight_norm] checkpoint: {len(ckpt)} total keys, {len(wn_ckpt_keys)} weight_norm related")
    else:
        print("[weight_norm] no checkpoint; using heuristic fallbacks for all pairs")

    n_v_ckpt = n_v_kaiming = n_g_ckpt = n_g_recomputed = 0
    total_pairs = 0

    for base, pair in wn_params.items():
        if "0" not in pair or "1" not in pair:
            continue
        total_pairs += 1
        name0, p0 = pair["0"]
        name1, p1 = pair["1"]

        # --- Restore original1 (v, direction vector) from checkpoint unconditionally ---
        ckpt_v = _find_in_ckpt(ckpt, name1, tuple(p1.shape)) if ckpt is not None else None
        if ckpt_v is not None:
            with torch.no_grad():
                p1.copy_(ckpt_v.to(dtype=p1.dtype, device=p1.device))
            n_v_ckpt += 1
        else:
            # Fallback: only re-init if clearly broken (NaN / zero / zero rows)
            has_nan1 = torch.isnan(p1).any().item()
            is_zero1 = (not has_nan1) and p1.norm().item() < 1e-8
            if not has_nan1 and not is_zero1 and p1.ndim >= 2:
                row_norms = p1.detach().float().norm(dim=list(range(1, p1.ndim)))
                is_zero1 = is_zero1 or (row_norms < 1e-8).any().item()
            if has_nan1 or is_zero1:
                with torch.no_grad():
                    _kaiming_init(p1)
                print(f"[weight_norm]   {name1} → Kaiming fallback (no ckpt entry)")
                n_v_kaiming += 1

        # --- Restore original0 (g, per-channel magnitude) from checkpoint unconditionally ---
        ckpt_g = _find_in_ckpt(ckpt, name0, tuple(p0.shape)) if ckpt is not None else None
        ckpt_g_sane = (
            ckpt_g is not None
            and not torch.isnan(ckpt_g).any().item()
            and float(ckpt_g.float().abs().max()) <= _G_MAX_SANE
        )
        if ckpt_g_sane:
            with torch.no_grad():
                p0.copy_(ckpt_g.to(dtype=p0.dtype, device=p0.device))
            n_g_ckpt += 1
        else:
            # Fallback: recompute from the (now-correct) v
            has_nan0 = torch.isnan(p0).any().item()
            has_zero0 = (not has_nan0) and p0.norm().item() < 1e-8
            is_oversized0 = (not has_nan0) and float(p0.detach().float().abs().max()) > _G_MAX_SANE
            if has_nan0 or has_zero0 or is_oversized0:
                norm_dims = [d for d in range(p1.ndim) if d != 0]
                new_g = p1.detach().norm(dim=norm_dims, keepdim=True) if norm_dims else p1.detach().abs().clamp(min=1e-8)
                with torch.no_grad():
                    p0.copy_(new_g.to(dtype=p0.dtype, device=p0.device))
                reason = "NaN" if has_nan0 else ("zero" if has_zero0 else "oversized")
                print(f"[weight_norm]   {name0} → recomputed norm (no sane ckpt entry, was {reason})")
                n_g_recomputed += 1

    print(f"[weight_norm] original1: {n_v_ckpt}/{total_pairs} from checkpoint, {n_v_kaiming} Kaiming fallback")
    print(f"[weight_norm] original0: {n_g_ckpt}/{total_pairs} from checkpoint, {n_g_recomputed} recomputed fallback")

    repaired = n_v_ckpt + n_v_kaiming + n_g_ckpt + n_g_recomputed

    # --- Also unconditionally restore PReLU alphas and other non-parametrized activations ---
    # HF MISSING-key handling corrupts these to large values (e.g. 3.5e13 or 4e24).
    _PRELU_MAX_SANE = 1e3
    n_prelu_ckpt = n_prelu_fallback = 0
    for name, param in model.named_parameters():
        if "parametrizations" in name:
            continue
        if not ("activation" in name and "weight" in name):
            continue
        ckpt_val = _find_in_ckpt(ckpt, name, tuple(param.shape)) if ckpt is not None else None
        ckpt_prelu_ok = (
            ckpt_val is not None
            and not torch.isnan(ckpt_val).any().item()
            and not torch.isinf(ckpt_val).any().item()
            and float(ckpt_val.float().abs().max()) <= _PRELU_MAX_SANE
        )
        if ckpt_prelu_ok:
            with torch.no_grad():
                param.copy_(ckpt_val.to(dtype=param.dtype, device=param.device))
            n_prelu_ckpt += 1
        else:
            # Fallback only if clearly broken
            max_val = float(param.detach().float().abs().max())
            if torch.isnan(param).any().item() or torch.isinf(param).any().item() or max_val > _PRELU_MAX_SANE:
                with torch.no_grad():
                    param.fill_(0.25)
                print(f"[weight_norm]   {name} → 0.25 fallback (no sane ckpt entry, was {max_val:.4e})")
                n_prelu_fallback += 1

    if n_prelu_ckpt or n_prelu_fallback:
        print(f"[weight_norm] PReLU: {n_prelu_ckpt} from checkpoint, {n_prelu_fallback} fallback")
    repaired += n_prelu_ckpt + n_prelu_fallback
    return repaired


def reload_scalar_model_from_checkpoint(model: torch.nn.Module, checkpoint_path: str | None = None) -> int:
    """Reload ALL scalar_model parameters from checkpoint, fixing HuggingFace corruption.

    HuggingFace's from_pretrained reinitializes parameters accessible via the
    _scalar_decode_wrapper.scalar_model.* path (which are the same tensors as
    scalar_model.*) because those keys are missing from the checkpoint.  This
    overwrites correctly-loaded values with zeros/random noise, corrupting biases,
    weight_norm parameters, PReLU alphas, and regular conv weights.

    This function does a complete parameter reload via load_state_dict, restoring
    every scalar_model parameter from the checkpoint in one pass.

    Returns the number of parameters successfully restored.
    """
    ckpt = _load_checkpoint(checkpoint_path) if checkpoint_path else None
    if ckpt is None:
        print("[scalar_model] No checkpoint found; skipping full parameter reload.")
        return 0

    prefix = "scalar_model."
    scalar_dict = {k[len(prefix):]: v for k, v in ckpt.items() if k.startswith(prefix)}
    if not scalar_dict:
        print("[scalar_model] No scalar_model.* keys in checkpoint; falling back to weight_norm repair.")
        return repair_weight_norm_zeros(model, checkpoint_path)

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    scalar_dict_device = {
        k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device))
        for k, v in scalar_dict.items()
    }

    missing_keys, unexpected_keys = model.load_state_dict(scalar_dict_device, strict=False)
    restored = len(scalar_dict) - len(missing_keys)
    print(f"[scalar_model] Restored {restored}/{len(scalar_dict)} params from checkpoint")
    if missing_keys:
        print(f"[scalar_model] {len(missing_keys)} params not in checkpoint (kept as-is): {missing_keys[:3]}{'...' if len(missing_keys) > 3 else ''}")
    return restored


class ScalarDecodeWrapper(torch.nn.Module):
    """Thin wrapper so that scalar_model.decode can be independently AoTI-compiled.

    scalar_model is registered as a real submodule so that torch.export can
    trace through it and spaces.aoti_apply can clean up its parameters.
    """

    def __init__(self, scalar_model: "ScalarModel"):
        super().__init__()
        self.scalar_model = scalar_model

    def forward(self, latents: torch.Tensor):
        return self.scalar_model.decode(latents)


class _ExportSafeVQ:
    """Drop-in replacement for ``round_func9`` that avoids
    ``torch.autograd.Function.apply`` — which ``torch.export`` cannot trace.

    The original ``round_func9.forward`` is simply ``torch.round(9*x)/9``.
    This object exposes the same ``.apply(x)`` interface with plain torch ops.
    """

    @staticmethod
    def apply(x: torch.Tensor) -> torch.Tensor:
        return torch.round(9.0 * x) / 9.0


class HeartCodec(PreTrainedModel):
    config_class = HeartCodecConfig

    def __init__(
        self,
        config: HeartCodecConfig,
    ):
        super(HeartCodec, self).__init__(config)

        self.config = config

        self.flow_matching = FlowMatching(
            dim=config.dim,
            codebook_size=config.codebook_size,
            decay=config.decay,
            commitment_weight=config.commitment_weight,
            threshold_ema_dead_code=config.threshold_ema_dead_code,
            use_cosine_sim=config.use_cosine_sim,
            codebook_dim=config.codebook_dim,
            num_quantizers=config.num_quantizers,
            attention_head_dim=config.attention_head_dim,
            in_channels=config.in_channels,
            norm_type=config.norm_type,
            num_attention_heads=config.num_attention_heads,
            num_layers=config.num_layers,
            num_layers_2=config.num_layers_2,
            out_channels=config.out_channels,
        )
        self.scalar_model = ScalarModel(
            num_bands=config.num_bands,
            sample_rate=config.sample_rate,
            causal=config.causal,
            num_samples=config.num_samples,
            downsample_factors=config.downsample_factors,
            downsample_kernel_sizes=config.downsample_kernel_sizes,
            upsample_factors=config.upsample_factors,
            upsample_kernel_sizes=config.upsample_kernel_sizes,
            latent_hidden_dim=config.latent_hidden_dim,
            default_kernel_size=config.default_kernel_size,
            delay_kernel_size=config.delay_kernel_size,
            init_channel=config.init_channel,
            res_kernel_size=config.res_kernel_size,
        )
        self.post_init()

        self.sample_rate = config.sample_rate
        self._runtime_aoti_enabled = False
        self._runtime_aoti_failed = False
        self._runtime_aoti_estimator_enabled = False
        self._runtime_aoti_scalar_enabled = False
        self._scalar_decode_wrapper = ScalarDecodeWrapper(self.scalar_model)

    def configure_runtime_acceleration(
        self,
        *,
        enable_flash_attn: bool = True,
        enable_aoti: bool = True,
        max_batch_size: int = 2,
        max_compile_seq_len: int | None = None,
    ) -> None:
        del enable_flash_attn
        if not torch.cuda.is_available():
            return

        enable_cuda_runtime_optimizations()

        if not enable_aoti or self._runtime_aoti_enabled or self._runtime_aoti_failed:
            if not enable_aoti:
                print("HeartCodec runtime acceleration: AoTI disabled by configuration.")
            elif self._runtime_aoti_enabled:
                print("HeartCodec runtime acceleration: AoTI already enabled.")
            elif self._runtime_aoti_failed:
                print("HeartCodec runtime acceleration: AoTI previously failed; using eager fallback.")
            return

        try:
            compiled_count = self._compile_runtime_modules_with_aoti(
                max_batch_size=max_batch_size,
                max_compile_seq_len=max_compile_seq_len,
            )
            self._runtime_aoti_enabled = compiled_count > 0
            self._runtime_aoti_failed = compiled_count == 0
            print(
                "HeartCodec runtime acceleration: AoTI status "
                f"(compiled={compiled_count}, estimator={self._runtime_aoti_estimator_enabled}, "
                f"scalar_decode={self._runtime_aoti_scalar_enabled})."
            )
        except Exception as exc:
            print(f"HeartCodec AoTI compile disabled: {exc}")
            self._runtime_aoti_failed = True

    def _compile_runtime_modules_with_aoti(
        self,
        *,
        max_batch_size: int,
        max_compile_seq_len: int | None,
    ) -> int:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        sample_seq_len = 744
        max_seq_len = max(sample_seq_len, max_compile_seq_len or sample_seq_len)
        batch_dim = torch.export.Dim("codec_batch", min=1, max=max_batch_size)
        seq_dim = torch.export.Dim("codec_seq", min=256, max=max_seq_len)
        audio_batch_dim = torch.export.Dim(
            "codec_audio_batch", min=1, max=max_batch_size * 2
        )
        audio_seq_dim = torch.export.Dim("codec_audio_seq", min=256, max=max_seq_len)

        estimator_hidden = torch.zeros(
            max_batch_size,
            sample_seq_len,
            self.flow_matching.estimator.in_channels,
            device=device,
            dtype=dtype,
        )
        estimator_timestep = torch.zeros(
            max_batch_size,
            device=device,
            dtype=dtype,
        )
        compiled_count = 0
        try:
            compile_module_with_aoti(
                self.flow_matching.estimator,
                sample_args=(),
                sample_kwargs={
                    "hidden_states": estimator_hidden,
                    "timestep": estimator_timestep,
                },
                dynamic_shapes={
                    "hidden_states": {0: batch_dim, 1: seq_dim},
                    "timestep": {0: batch_dim},
                },
            )
            self._runtime_aoti_estimator_enabled = True
            compiled_count += 1
            print("HeartCodec runtime acceleration: estimator AoTI enabled.")
        except Exception as exc:
            self._runtime_aoti_estimator_enabled = False
            print(f"HeartCodec runtime acceleration: estimator AoTI disabled: {exc}")

        scalar_latents = torch.zeros(
            max_batch_size * 2,
            self.flow_matching.latent_dim // 2,
            sample_seq_len,
            device=device,
            dtype=dtype,
        )
        # Replace vq (torch.autograd.Function) with export-safe equivalent
        # before tracing, then restore afterwards for eager fallback safety.
        original_vq = self.scalar_model.vq
        self.scalar_model.vq = _ExportSafeVQ()
        try:
            compile_module_with_aoti(
                self._scalar_decode_wrapper,
                sample_args=(),
                sample_kwargs={"latents": scalar_latents},
                dynamic_shapes={
                    "latents": {0: audio_batch_dim, 2: audio_seq_dim},
                },
            )
            self._runtime_aoti_scalar_enabled = True
            compiled_count += 1
            print("HeartCodec runtime acceleration: scalar decode AoTI enabled.")
        except Exception as exc:
            self.scalar_model.vq = original_vq
            self._runtime_aoti_scalar_enabled = False
            print(f"HeartCodec runtime acceleration: scalar decode AoTI disabled: {exc}")

        return compiled_count

    @torch.inference_mode()
    def detokenize(
        self,
        codes,
        duration=29.76,
        num_steps=20,
        disable_progress=False,
        guidance_scale=1.5,
    ):
        codes = codes.unsqueeze(0).to(self.device)
        first_latent = torch.randn(
            codes.shape[0], int(duration * 25), 256, dtype=self.dtype
        ).to(
            self.device
        )  # B, T, 64
        first_latent_length = 0
        first_latent_codes_length = 0
        min_samples = int(duration * 12.5)
        hop_samples = min_samples // 93 * 80
        ovlp_samples = min_samples - hop_samples
        ovlp_frames = ovlp_samples * 2
        codes_len = codes.shape[-1]  #
        target_len = int(
            (codes_len - first_latent_codes_length) / 12.5 * self.sample_rate
        )

        # code repeat
        if codes_len < min_samples:
            while codes.shape[-1] < min_samples:
                codes = torch.cat([codes, codes], -1)
            codes = codes[:, :, 0:min_samples]
        codes_len = codes.shape[-1]
        if (codes_len - ovlp_frames) % hop_samples > 0:
            len_codes = (
                math.ceil((codes_len - ovlp_samples) / float(hop_samples)) * hop_samples
                + ovlp_samples
            )
            while codes.shape[-1] < len_codes:
                codes = torch.cat([codes, codes], -1)
            codes = codes[:, :, 0:len_codes]
        latent_length = int(duration * 25)
        latent_list = []

        for sinx in range(0, codes.shape[-1] - hop_samples + 1, hop_samples):
            codes_input = []
            codes_input.append(codes[:, :, sinx : sinx + min_samples])
            if sinx == 0 or ovlp_frames == 0:
                incontext_length = first_latent_length
                latents = self.flow_matching.inference_codes(
                    codes_input,
                    first_latent,
                    latent_length,
                    incontext_length,
                    guidance_scale=guidance_scale,
                    num_steps=num_steps,
                    disable_progress=disable_progress,
                    scenario="other_seg",
                )
                latent_list.append(latents)
            else:
                true_latent = latent_list[-1][:, -ovlp_frames:, :]
                len_add_to_latent = latent_length - true_latent.shape[1]  #
                incontext_length = true_latent.shape[1]
                true_latent = torch.cat(
                    [
                        true_latent,
                        torch.randn(
                            true_latent.shape[0],
                            len_add_to_latent,
                            true_latent.shape[-1],
                            dtype=self.dtype,
                        ).to(self.device),
                    ],
                    1,
                )
                latents = self.flow_matching.inference_codes(
                    codes_input,
                    true_latent,
                    latent_length,
                    incontext_length,
                    guidance_scale=guidance_scale,
                    num_steps=num_steps,
                    disable_progress=disable_progress,
                    scenario="other_seg",
                )
                latent_list.append(latents)

        # latent_list = [l.float() for l in latent_list]
        latent_list[0] = latent_list[0][:, first_latent_length:, :]
        min_samples = int(duration * self.sample_rate)
        hop_samples = min_samples // 93 * 80
        ovlp_samples = min_samples - hop_samples

        output = None
        for i in range(len(latent_list)):
            latent = latent_list[i]
            bsz, t, f = latent.shape

            latent = latent.reshape(
                latent.shape[0], latent.shape[1], 2, latent.shape[2] // 2
            ).permute(0, 2, 1, 3)
            latent = latent.reshape(
                latent.shape[0] * 2, latent.shape[2], latent.shape[3]
            )
            cur_output = (
                self.scalar_model.decode(latent.transpose(1, 2)).squeeze(0).squeeze(1)
            )  # 1 512 256

            cur_output = cur_output[:, 0:min_samples].detach().cpu()  # B, T
            if cur_output.dim() == 3:
                cur_output = cur_output[0]

            if output is None:
                output = cur_output
            else:
                if ovlp_samples == 0:
                    output = torch.cat([output, cur_output], -1)
                else:
                    ov_win = torch.from_numpy(np.linspace(0, 1, ovlp_samples)[None, :])
                    ov_win = torch.cat([ov_win, 1 - ov_win], -1)
                    output[:, -ovlp_samples:] = (
                        output[:, -ovlp_samples:] * ov_win[:, -ovlp_samples:]
                        + cur_output[:, 0:ovlp_samples] * ov_win[:, 0:ovlp_samples]
                    )
                    output = torch.cat([output, cur_output[:, ovlp_samples:]], -1)
        output = output[:, 0:target_len]
        return output
