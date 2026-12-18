#!/usr/bin/env python3
"""Qwen4-35B-A3B NUMA-Pinned CPU-RAM PLE Offload, MoE Freeze & Selective LoRA Utilities.

Designed for training `QVăn-35B` in Native BF16 on a single NVIDIA H100 NVL (94 GB VRAM)
paired with 1 TB CPU RAM:
  1. Offloads the 20.5B n-gram PLE table (~40.96 GB BF16, 128 shards under
     `model.language_model.layers.*.ple.ple_embedding.ngram_embedding`) to pinned CPU RAM
     bound to Card 1's NUMA node while keeping the 35B MoE + Attention/DeltaNet backbone
     (~67 GB BF16) resident in H100 VRAM.
  2. Freezes 100% of MoE routed experts (`mlp.experts*`), routers (`mlp.gate*`),
     shared experts (`mlp.shared_expert*`), PLE/n-gram tables, and MTP layers.
  3. Selects LoRA targets ONLY on Attention (`self_attn.{q,k,v,o}_proj`) and
     Gated DeltaNet (`linear_attn.{in_proj_qkv,in_proj_z,out_proj}`) while skipping the
     last `skip_last_n_layers` (2-4) transformer layers so `ProsodyHiddenProjector`
     hidden states for `VieNeu-TTS-v3-Turbo` (48 kHz) remain unshifted.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger("qvan.qwen4_offload")

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

QWEN4_ATTN_LEAF_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")
QWEN4_DELTANET_LEAF_NAMES = ("in_proj_qkv", "in_proj_z", "out_proj")
QWEN4_FROZEN_SUBSTRINGS = (
    ".mlp.experts",
    ".mlp.gate",
    ".mlp.shared_expert",
    ".ple.",
    "ngram_embedding",
    "ple_embedding",
    "mtp.",
    ".mtp.",
)


def _move_tensors(obj: Any, device: torch.device | str, non_blocking: bool = True) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device=device, non_blocking=non_blocking)
    if isinstance(obj, tuple):
        return tuple(_move_tensors(x, device, non_blocking) for x in obj)
    if isinstance(obj, list):
        return [_move_tensors(x, device, non_blocking) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tensors(v, device, non_blocking) for k, v in obj.items()}
    return obj


def _first_tensor_device(args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.device | None:
    def _scan(obj: Any) -> torch.device | None:
        if isinstance(obj, torch.Tensor):
            return obj.device
        if isinstance(obj, (tuple, list)):
            for x in obj:
                d = _scan(x)
                if d is not None:
                    return d
        if isinstance(obj, dict):
            for v in obj.values():
                d = _scan(v)
                if d is not None:
                    return d
        return None

    return _scan(args) or _scan(kwargs)


def build_qwen4_ple_cpu_device_map(
    model_name_or_path: str,
    gpu_index: int = 0,
    offload_mtp_to_cpu: bool = True,
) -> dict[str, int | str]:
    """Build an explicit HuggingFace `device_map` that keeps PLE n-gram shards & MTP on CPU RAM.

    Reads `model.safetensors.index.json` when available so `from_pretrained` never spikes
    the 40.96 GB PLE table onto GPU VRAM even momentarily during checkpoint loading.
    """
    import json
    from pathlib import Path

    dmap: dict[str, int | str] = {"": gpu_index}
    idx_path = Path(model_name_or_path) / "model.safetensors.index.json"
    if not idx_path.is_file():
        # Standard Qwen4-35B-A3B layout fallback
        dmap["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"] = "cpu"
        if offload_mtp_to_cpu:
            dmap["mtp"] = "cpu"
        return dmap

    wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
    # Collect exact top-level modules and PLE ngram container paths
    ngram_parents: set[str] = set()
    has_mtp = False
    for key in wm:
        if "ngram_embedding" in key:
            prefix = key.split("ngram_embedding", 1)[0] + "ngram_embedding"
            ngram_parents.add(prefix)
        elif key.startswith("mtp."):
            has_mtp = True

    if ngram_parents:
        # Dynamically map every top-level / model.* / model.language_model.* child to GPU,
        # drilling down ONLY into layers that contain `.ple.` so `ngram_embedding` lands on CPU
        # without ever missing new submodules like `hyper_connection_mixer` or `rotary_emb`.
        dmap = {}
        top_children = {k.split(".", 1)[0] for k in wm}
        for top in sorted(top_children):
            if top == "model":
                continue
            if top == "mtp":
                dmap["mtp"] = "cpu" if offload_mtp_to_cpu else gpu_index
            else:
                dmap[top] = gpu_index

        model_children = {k.split(".", 2)[1] for k in wm if k.startswith("model.")}
        for mch in sorted(model_children):
            if mch != "language_model":
                dmap[f"model.{mch}"] = gpu_index

        lm_children = {k.split(".", 3)[2] for k in wm if k.startswith("model.language_model.")}
        for lmch in sorted(lm_children):
            if lmch != "layers":
                dmap[f"model.language_model.{lmch}"] = gpu_index
        # Always include standard non-parameter / optional children safely
        dmap.setdefault("model.language_model.embed_tokens", gpu_index)
        dmap.setdefault("model.language_model.hyper_connection_mixer", gpu_index)
        dmap.setdefault("model.language_model.norm", gpu_index)
        dmap.setdefault("lm_head", gpu_index)
        if has_mtp:
            dmap["mtp"] = "cpu" if offload_mtp_to_cpu else gpu_index

        layer_ids: set[int] = set()
        ple_layer_ids: set[int] = set()
        for key in wm:
            m = _LAYER_INDEX_RE.search(key)
            if m and key.startswith("model.language_model.layers."):
                lid = int(m.group(1))
                layer_ids.add(lid)
                if ".ple." in key:
                    ple_layer_ids.add(lid)

        for lid in sorted(layer_ids):
            base_l = f"model.language_model.layers.{lid}"
            if lid in ple_layer_ids:
                # Map every non-ngram direct child of this layer to GPU and ngram_embedding to CPU
                child_names: set[str] = set()
                for key in wm:
                    if key.startswith(base_l + "."):
                        rest = key[len(base_l) + 1 :]
                        first = rest.split(".", 1)[0]
                        child_names.add(first)
                for ch in sorted(child_names):
                    if ch == "ple":
                        # Inside ple: keep small conv/norm/proj on GPU, put ngram_embedding on CPU
                        ple_children: set[str] = set()
                        for key in wm:
                            if key.startswith(base_l + ".ple."):
                                rest = key[len(base_l + ".ple.") :]
                                ple_children.add(rest.split(".", 1)[0])
                        for pch in sorted(ple_children):
                            if pch == "ple_embedding":
                                pe_children: set[str] = set()
                                for key in wm:
                                    if key.startswith(base_l + ".ple.ple_embedding."):
                                        rest = key[len(base_l + ".ple.ple_embedding.") :]
                                        pe_children.add(rest.split(".", 1)[0])
                                for pech in sorted(pe_children):
                                    dmap[f"{base_l}.ple.ple_embedding.{pech}"] = (
                                        "cpu" if pech == "ngram_embedding" else gpu_index
                                    )
                            else:
                                dmap[f"{base_l}.ple.{pch}"] = gpu_index
                    else:
                        dmap[f"{base_l}.{ch}"] = gpu_index
            else:
                dmap[base_l] = gpu_index

    return dmap


def offload_qwen4_ple_to_cpu_pinned(
    model: nn.Module,
    target_gpu_device: torch.device | str | None = None,
    pin_memory: bool = True,
) -> dict[str, Any]:
    """Ensure all PLE / n-gram embedding shards live on pinned CPU RAM, frozen, with zero-copy hooks.

    Works both after `device_map` loading (pins existing CPU weights and guarantees frozen state)
    and on arbitrary PyTorch models (moves `ngram_embedding` modules off GPU if needed).
    """
    offloaded_modules: list[str] = []
    offloaded_params = 0
    offloaded_bytes = 0
    pinned_ok = 0
    hooks: list[Any] = []

    cuda_available = torch.cuda.is_available()
    default_gpu = torch.device(target_gpu_device) if target_gpu_device is not None else (
        torch.device("cuda:0") if cuda_available else torch.device("cpu")
    )

    for name, mod in model.named_modules():
        if not name.endswith("ngram_embedding"):
            continue
        # If accelerate attached a CPU-offload AlignDevicesHook, `mod.weight` is a `meta` placeholder
        # while the real 40.96 GB BF16 tensor lives in `mod._hf_hook.weights_map["weight"]` on CPU.
        # Materialize the real CPU tensor directly onto `mod` (pinned, frozen) and remove the hook
        # so transformers' native `Qwen4MoeTextNGramEmbedding.forward` runs zero-overhead CPU lookup!
        hf_hook = getattr(mod, "_hf_hook", None)
        if hf_hook is not None and getattr(hf_hook, "weights_map", None) is not None:
            wmap = hf_hook.weights_map
            materialized: dict[str, torch.Tensor] = {}
            for p_name, _ in list(mod.named_parameters(recurse=False)):
                if p_name in wmap:
                    materialized[p_name] = wmap[p_name].detach().to("cpu")
            try:
                from accelerate.hooks import remove_hook_from_module

                remove_hook_from_module(mod, recurse=False)
            except Exception as exc:
                logger.debug("remove_hook_from_module skipped (%s)", exc)
            for p_name, cpu_t in materialized.items():
                setattr(mod, p_name, nn.Parameter(cpu_t, requires_grad=False))

        has_meta = any(p.device.type == "meta" for p in mod.parameters())
        if not has_meta:
            mod.to("cpu")
        for p in mod.parameters():
            if p.device.type == "meta":
                continue
            p.requires_grad_(False)
            offloaded_params += p.numel()
            offloaded_bytes += p.numel() * p.element_size()
            if pin_memory and cuda_available and p.device.type == "cpu" and not p.is_pinned():
                try:
                    p.data = p.data.pin_memory()
                    pinned_ok += 1
                except Exception as exc:
                    logger.debug("Could not pin %s param (%s)", name, exc)
        for b_name, buf in mod.named_buffers():
            if buf.device.type not in ("cpu", "meta"):
                setattr(mod, b_name, buf.cpu())

        # Transformers 5.28+ `Qwen4MoeTextNGramEmbedding.forward` natively executes
        # `self.ngram_embedding(ngram_ids.to(execution_device)).to(ngram_ids.device)`
        # whenever `ngram_embedding.weight` lives on CPU. Only attach custom hooks for
        # non-Qwen4 / mock test wrappers that lack native CPU-execution routing.
        parent_is_native_qwen4 = any(
            m.__class__.__name__ == "Qwen4MoeTextNGramEmbedding"
            for _, m in model.named_modules()
        )
        if not hasattr(mod, "_hf_hook") and not parent_is_native_qwen4:
            state: dict[str, torch.device] = {"return_device": default_gpu}

            def _pre_hook(
                _m: nn.Module,
                args: tuple[Any, ...],
                kwargs: dict[str, Any],
                _st: dict[str, torch.device] = state,
            ) -> tuple[tuple[Any, ...], dict[str, Any]]:
                in_dev = _first_tensor_device(args, kwargs)
                if in_dev is not None and in_dev.type == "cuda":
                    _st["return_device"] = in_dev
                return _move_tensors(args, "cpu", non_blocking=False), _move_tensors(kwargs, "cpu", non_blocking=False)

            def _post_hook(
                _m: nn.Module,
                _args: tuple[Any, ...],
                output: Any,
                _st: dict[str, torch.device] = state,
            ) -> Any:
                ret_dev = _st["return_device"]
                if ret_dev.type == "cuda":
                    return _move_tensors(output, ret_dev, non_blocking=True)
                return output

            hooks.append(mod.register_forward_pre_hook(_pre_hook, with_kwargs=True))
            hooks.append(mod.register_forward_hook(_post_hook))

        offloaded_modules.append(name)

    # Safety sweep: ensure NO active non-ngram / non-mtp submodule accidentally stayed on CPU
    # (e.g., hyper_connection_mixer, norms, or buffers omitted from weight_map).
    moved_stragglers: list[str] = []
    if cuda_available and default_gpu.type == "cuda":
        for mod_name, mod in model.named_modules():
            if not mod_name:
                continue
            if (
                "ngram_embedding" in mod_name
                or mod_name == "mtp"
                or mod_name.startswith("mtp.")
                or ".mtp." in mod_name
            ):
                continue
            # Only inspect leaf-level direct parameters & buffers (recurse=False)
            needs_gpu = any(
                p.device.type == "cpu" for _, p in mod.named_parameters(recurse=False)
            ) or any(
                b.device.type == "cpu" for _, b in mod.named_buffers(recurse=False)
            )
            if needs_gpu:
                if any("ngram_embedding" in ch_n for ch_n, _ in mod.named_modules()):
                    # Keep child `ngram_embedding` on CPU RAM, but move direct buffers (e.g. ngram_heads_vocab_sizes) to GPU
                    for b_name, buf in list(mod.named_buffers(recurse=False)):
                        if buf.device.type == "cpu":
                            mod.register_buffer(b_name, buf.to(default_gpu))
                else:
                    if getattr(mod, "_hf_hook", None) is not None:
                        try:
                            from accelerate.hooks import remove_hook_from_module

                            remove_hook_from_module(mod, recurse=False)
                        except Exception:
                            pass
                    mod.to(default_gpu)
                    moved_stragglers.append(mod_name)

    report = {
        "offloaded_modules": offloaded_modules,
        "offloaded_params_B": round(offloaded_params / 1e9, 3),
        "offloaded_ram_gb": round(offloaded_bytes / (1024**3), 2),
        "pinned_tensors": pinned_ok,
        "custom_hooks_registered": len(hooks),
        "moved_cpu_stragglers_to_gpu": moved_stragglers,
    }
    logger.info("Qwen4 PLE CPU-RAM offload summary: %s", report)
    return report


def get_num_text_layers(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        tcfg = getattr(cfg, "text_config", cfg)
        if hasattr(tcfg, "num_hidden_layers"):
            return int(tcfg.num_hidden_layers)
    max_idx = -1
    for name, _ in model.named_modules():
        if "mtp" in name or "visual" in name:
            continue
        m = _LAYER_INDEX_RE.search(name)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def select_qwen4_lora_target_modules(
    model: nn.Module,
    skip_last_n_layers: int = 4,
    include_attn: bool = True,
    include_deltanet: bool = True,
) -> list[str]:
    """Return exact full module paths for LoRA on Qwen4-35B-A3B.

    Strictly guarantees:
      - ONLY `self_attn.{q,k,v,o}_proj` and `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`
      - ONLY on `language_model` layers `[0, num_layers - skip_last_n_layers)`
      - NEVER touches MoE experts, MoE router, shared experts, vision tower, PLE, or MTP.
    """
    num_layers = get_num_text_layers(model)
    max_trainable_layer = max(0, num_layers - max(0, skip_last_n_layers))

    allowed_leaves: set[str] = set()
    if include_attn:
        allowed_leaves.update(QWEN4_ATTN_LEAF_NAMES)
    if include_deltanet:
        allowed_leaves.update(QWEN4_DELTANET_LEAF_NAMES)

    targets: list[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(bad in name for bad in QWEN4_FROZEN_SUBSTRINGS):
            continue
        if "visual" in name or "vision" in name or "mtp" in name:
            continue
        m = _LAYER_INDEX_RE.search(name)
        if not m:
            continue
        layer_idx = int(m.group(1))
        if layer_idx >= max_trainable_layer:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in allowed_leaves:
            continue
        if leaf in QWEN4_ATTN_LEAF_NAMES and ".self_attn." not in name:
            continue
        if leaf in QWEN4_DELTANET_LEAF_NAMES and ".linear_attn." not in name:
            continue
        targets.append(name)

    logger.info(
        "Selected %d Qwen4 LoRA target modules across layers [0..%d] (skipped last %d of %d layers).",
        len(targets),
        max(0, max_trainable_layer - 1),
        skip_last_n_layers,
        num_layers,
    )
    return targets


def freeze_qwen4_moe_and_verify(model: nn.Module) -> dict[str, Any]:
    """Hard-freeze 100% of MoE experts, routers, shared experts, PLE, and MTP; verify invariants."""
    frozen_moe_params = 0
    frozen_ple_params = 0
    trainable_params = 0
    violations: list[str] = []

    for name, p in model.named_parameters():
        is_moe = (".mlp.experts" in name) or (".mlp.gate" in name) or (".mlp.shared_expert" in name)
        is_ple = (".ple." in name) or ("ngram_embedding" in name) or ("ple_embedding" in name)
        is_mtp = name.startswith("mtp.") or ".mtp." in name
        if is_moe or is_ple or is_mtp:
            p.requires_grad_(False)
            if is_moe:
                frozen_moe_params += p.numel()
            if is_ple:
                frozen_ple_params += p.numel()
        if p.requires_grad:
            trainable_params += p.numel()
            if is_moe or is_ple or is_mtp:
                violations.append(name)

    if violations:
        raise RuntimeError(f"Qwen4 freeze invariant violated on parameters: {violations[:10]}")

    return {
        "frozen_moe_params_B": round(frozen_moe_params / 1e9, 3),
        "frozen_ple_params_B": round(frozen_ple_params / 1e9, 3),
        "trainable_params_M": round(trainable_params / 1e6, 3),
        "violations": 0,
    }
