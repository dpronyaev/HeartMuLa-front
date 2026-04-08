from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
from torch.utils._pytree import tree_map


def get_spaces_aoti_runtime():
    try:
        import spaces  # type: ignore
    except ImportError:
        return None

    required = ("aoti_capture", "aoti_compile", "aoti_apply")
    if not all(hasattr(spaces, name) for name in required):
        return None
    return spaces


def enable_cuda_runtime_optimizations() -> None:
    if not torch.cuda.is_available():
        return

    try:
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(False)
    except Exception:
        pass

    try:
        torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass

    try:
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


def compile_module_with_aoti(
    module: torch.nn.Module,
    *,
    sample_args: Tuple[Any, ...],
    sample_kwargs: Optional[Dict[str, Any]] = None,
    dynamic_shapes: Optional[Dict[str, Dict[int, Any]]] = None,
):
    spaces = get_spaces_aoti_runtime()
    if spaces is None:
        raise RuntimeError("spaces.aoti_* APIs are unavailable")

    sample_kwargs = sample_kwargs or {}

    with torch.inference_mode():
        with spaces.aoti_capture(module) as call:
            module(*sample_args, **sample_kwargs)

        export_kwargs: Dict[str, Any] = {
            "args": call.args,
            "kwargs": call.kwargs,
        }
        if dynamic_shapes:
            if call.kwargs:
                dynamic_shape_args = tree_map(lambda _: None, call.args)
                dynamic_shape_tree = tree_map(lambda _: None, call.kwargs)
                for name, spec in dynamic_shapes.items():
                    if name in dynamic_shape_tree:
                        dynamic_shape_tree[name] = spec
                export_kwargs["dynamic_shapes"] = (dynamic_shape_args, dynamic_shape_tree)
            else:
                export_kwargs["dynamic_shapes"] = dynamic_shapes

        exported = torch.export.export(module, **export_kwargs)
        compiled_module = spaces.aoti_compile(exported)
        spaces.aoti_apply(compiled_module, module)

    return module
