import ast
import logging
import re
from collections.abc import Mapping
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from musubi_tuner import convert_lora
import musubi_tuner.networks.lora as lora
from musubi_tuner.modules.tp_utils import all_reduce, broadcast, get_tp_group, get_tp_rank, get_tp_size


logger = logging.getLogger(__name__)

MINIMAX_H3_TARGET_REPLACE_MODULES = ["DiTBlock"]
MINIMAX_H3_DEFAULT_TARGET_PATTERN = r"blocks\.\d+\.(?:attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))"
_DEFAULT_EXCLUDE_PATTERN = rf"(?!{MINIMAX_H3_DEFAULT_TARGET_PATTERN}$).*"
# Diffusers-format H3 LoRA keys, the format of the third-party training adapters and of
# ai-toolkit / diffusion-pipe LoRAs: `diffusion_model.blocks.N.attn.qkv_proj.lora_A.weight`
_DIFFUSERS_KEY_PREFIXES = ("diffusion_model.", "transformer.")

_TP_QKV_RE = re.compile(r"^lora_unet_blocks_\d+_attn_qkv_proj$")
_TP_FC1_RE = re.compile(r"^lora_unet_blocks_\d+_mlp_fc1$")
_TP_OUT_PROJ_RE = re.compile(r"^lora_unet_blocks_\d+_attn_out_proj$")
_TP_FC2_RE = re.compile(r"^lora_unet_blocks_\d+_mlp_fc2$")

_TP_NETWORK_CLASSES: dict[type, type] = {}


def _tp_module_role(lora_name: str) -> Optional[str]:
    if _TP_QKV_RE.match(lora_name):
        return "qkv_proj"
    if _TP_FC1_RE.match(lora_name):
        return "fc1"
    if _TP_OUT_PROJ_RE.match(lora_name):
        return "out_proj"
    if _TP_FC2_RE.match(lora_name):
        return "fc2"
    return None


def _is_nccl_group() -> bool:
    return dist.is_initialized() and dist.get_backend(get_tp_group()) == "nccl"


def _tp_broadcast_tensor_(tensor: torch.Tensor, src: int = 0) -> None:
    if get_tp_size() <= 1:
        return
    with torch.no_grad():
        if tensor.device.type == "cpu" and _is_nccl_group():
            cuda_dev = torch.device("cuda", torch.cuda.current_device())
            buf = broadcast(tensor.detach().to(cuda_dev), src=src)
            tensor.copy_(buf.to("cpu"))
        else:
            broadcast(tensor.detach(), src=src)


def _tp_all_gather_tensor(tensor: torch.Tensor) -> torch.Tensor:
    tp_size = get_tp_size()
    local = tensor.detach().contiguous()
    if tp_size <= 1:
        return local.cpu()
    if local.device.type == "cpu" and _is_nccl_group():
        local = local.to(torch.device("cuda", torch.cuda.current_device()))
    gathered = torch.empty((tp_size, *local.shape), dtype=local.dtype, device=local.device)
    dist.all_gather_into_tensor(gathered, local.unsqueeze(0), group=get_tp_group())
    return gathered.cpu()


def _resolve_tp_from_model(unet: Optional[nn.Module]) -> tuple[int, int]:
    model_tp_size = getattr(getattr(unet, "config", None), "tp_size", None) if unet is not None else None
    active_tp_size = get_tp_size()
    if model_tp_size is not None:
        if model_tp_size > 1 and active_tp_size != model_tp_size:
            raise RuntimeError(
                f"MiniMax-H3 LoRA model tp_size={model_tp_size} requires init_tp({model_tp_size}) "
                f"(got get_tp_size()={active_tp_size})"
            )
        tp_size = model_tp_size
    else:
        tp_size = active_tp_size
    tp_rank = 0 if tp_size == 1 else get_tp_rank()
    return tp_size, tp_rank


def tag_and_sync_tp_lora(
    network: lora.LoRANetwork,
    *,
    broadcast_replicated: bool = True,
    strict_targets: bool = False,
) -> None:
    """Tag ``_tp_replicated`` on LoRA parameters and optionally broadcast replicated weights from rank 0."""
    tp_size = getattr(network, "_tp_size", get_tp_size())
    if tp_size <= 1:
        return
    if strict_targets and network.text_encoder_loras:
        raise RuntimeError("MiniMax-H3 TP LoRA does not support text_encoder_loras when tp_size > 1")

    for mod in network.unet_loras:
        role = _tp_module_role(mod.lora_name)
        if role in {"qkv_proj", "fc1"}:
            mod.lora_down.weight._tp_replicated = True
            mod.lora_up.weight._tp_replicated = False
            if broadcast_replicated:
                _tp_broadcast_tensor_(mod.lora_down.weight, src=0)
        elif role in {"out_proj", "fc2"}:
            mod.lora_down.weight._tp_replicated = False
            mod.lora_up.weight._tp_replicated = True
            if broadcast_replicated:
                _tp_broadcast_tensor_(mod.lora_up.weight, src=0)
        else:
            if strict_targets:
                raise RuntimeError(
                    f"MiniMax-H3 TP LoRA target {mod.lora_name!r} is outside the supported DiTBlock TP targets "
                    "(attn.qkv_proj, attn.out_proj, mlp.fc1, mlp.fc2)"
                )
            # Replicated non-DiTBlock modules (e.g. token_refiner during inference/merge)
            # already receive identical inputs and produce identical gradients, so they must
            # not be all-reduced with SUM.
            mod.lora_down.weight._tp_replicated = False
            mod.lora_up.weight._tp_replicated = False
            if broadcast_replicated:
                _tp_broadcast_tensor_(mod.lora_down.weight, src=0)
                _tp_broadcast_tensor_(mod.lora_up.weight, src=0)


def sync_tp_gradients(network: nn.Module) -> None:
    """All-reduce (SUM) gradients once for TP-replicated LoRA parameters."""
    if get_tp_size() <= 1:
        return
    for param in network.parameters():
        if getattr(param, "_tp_replicated", False) and param.grad is not None:
            all_reduce(param.grad, op=dist.ReduceOp.SUM)


def gather_tp_lora_state_dict(network: lora.LoRANetwork) -> Dict[str, torch.Tensor]:
    """Gather and un-interleave a TP-sharded LoRA state_dict into single-GPU layout (must run on all TP ranks)."""
    tp_size = getattr(network, "_tp_size", get_tp_size())
    sd = network.state_dict()
    if tp_size <= 1:
        return {k: v.detach().cpu().clone() for k, v in sd.items()}

    gathered_sd: Dict[str, torch.Tensor] = {}
    for key, tensor in sd.items():
        if "." not in key:
            gathered_sd[key] = tensor.detach().cpu().clone()
            continue
        lora_name, suffix = key.split(".", 1)
        role = _tp_module_role(lora_name)

        if role in {"qkv_proj", "fc1"} and suffix == "lora_up.weight":
            groups = 3 if role == "qkv_proj" else 2
            stacked = _tp_all_gather_tensor(tensor)  # [tp_size, groups * local_dim, r]
            r = stacked.shape[2]
            gathered_sd[key] = (
                stacked.reshape(tp_size, groups, -1, r).permute(1, 0, 2, 3).reshape(-1, r).contiguous()
            )
        elif role in {"out_proj", "fc2"} and suffix == "lora_down.weight":
            stacked = _tp_all_gather_tensor(tensor)  # [tp_size, r, local_in]
            r = stacked.shape[1]
            gathered_sd[key] = stacked.permute(1, 0, 2).reshape(r, -1).contiguous()
        else:
            gathered_sd[key] = tensor.detach().cpu().clone()

    return gathered_sd


def prepare_tp_save_state_dict(network: lora.LoRANetwork) -> None:
    """Collective gather across all TP ranks before rank 0 calls ``save_weights`` / ``save_model``."""
    tp_size = getattr(network, "_tp_size", get_tp_size())
    if tp_size <= 1:
        return
    gathered = gather_tp_lora_state_dict(network)
    if get_tp_rank() == 0:
        network._tp_gathered_state_dict = gathered
    else:
        network._tp_gathered_state_dict = None


def slice_tp_lora_state_dict(
    weights_sd: Mapping[str, torch.Tensor],
    tp_size: Optional[int] = None,
    tp_rank: Optional[int] = None,
    *,
    expected_shapes: Optional[Mapping[str, tuple[int, ...]]] = None,
    config=None,
) -> Dict[str, torch.Tensor]:
    """Slice an unsharded native ``lora_unet_*`` state dict for ``(tp_size, tp_rank)``."""
    resolved_tp_size = get_tp_size() if tp_size is None else tp_size
    if resolved_tp_size <= 0:
        raise ValueError(f"MiniMax-H3 tp_size must be positive, got {resolved_tp_size}")
    if resolved_tp_size == 1:
        return dict(weights_sd)

    if tp_rank is None:
        if get_tp_size() != resolved_tp_size:
            raise RuntimeError(
                f"MiniMax-H3 slice_tp_lora_state_dict with tp_size={resolved_tp_size} requires "
                f"init_tp({resolved_tp_size}) or explicit tp_rank (got get_tp_size()={get_tp_size()})"
            )
        resolved_tp_rank = get_tp_rank()
    else:
        resolved_tp_rank = tp_rank
    if not 0 <= resolved_tp_rank < resolved_tp_size:
        raise ValueError(f"MiniMax-H3 tp_rank must be in [0, {resolved_tp_size}), got {resolved_tp_rank}")

    local_attn_dim = full_attn_dim = local_ffn_dim = full_ffn_dim = None
    if config is not None:
        local_attn_dim = (config.num_attention_heads // resolved_tp_size) * config.attention_head_dim
        full_attn_dim = config.num_attention_heads * config.attention_head_dim
        local_ffn_dim = config.ffn_hidden_size // resolved_tp_size
        full_ffn_dim = config.ffn_hidden_size

    out: Dict[str, torch.Tensor] = {}
    for key, tensor in weights_sd.items():
        if "." not in key:
            out[key] = tensor
            continue
        lora_name, suffix = key.split(".", 1)
        role = _tp_module_role(lora_name)

        if role in {"qkv_proj", "fc1"} and suffix == "lora_up.weight":
            groups = 3 if role == "qkv_proj" else 2
            if expected_shapes is not None and key in expected_shapes:
                exp = expected_shapes[key]
                if tuple(tensor.shape) == exp:
                    out[key] = tensor
                    continue
                if tensor.shape[0] != exp[0] * resolved_tp_size or tuple(tensor.shape[1:]) != exp[1:]:
                    out[key] = tensor
                    continue
            elif config is not None:
                local_dim = local_attn_dim if role == "qkv_proj" else local_ffn_dim
                full_dim = full_attn_dim if role == "qkv_proj" else full_ffn_dim
                if tensor.shape[0] == groups * local_dim:
                    out[key] = tensor
                    continue
                if tensor.shape[0] != groups * full_dim:
                    raise ValueError(
                        f"MiniMax-H3 {key} shape {tuple(tensor.shape)} dim 0 expected {groups * full_dim} "
                        f"(or already-sliced {groups * local_dim})"
                    )
            elif tensor.shape[0] % (groups * resolved_tp_size) != 0:
                raise ValueError(
                    f"MiniMax-H3 {key} dim 0 ({tensor.shape[0]}) is not divisible by "
                    f"{groups} * tp_size ({groups * resolved_tp_size})"
                )

            out[key] = (
                tensor.reshape(groups, resolved_tp_size, -1, *tensor.shape[1:])[:, resolved_tp_rank]
                .reshape(-1, *tensor.shape[1:])
                .clone(memory_format=torch.contiguous_format)
            )

        elif role in {"out_proj", "fc2"} and suffix == "lora_down.weight":
            if expected_shapes is not None and key in expected_shapes:
                exp = expected_shapes[key]
                if tuple(tensor.shape) == exp:
                    out[key] = tensor
                    continue
                if tensor.ndim < 2 or tensor.shape[1] != exp[1] * resolved_tp_size or tensor.shape[0] != exp[0]:
                    out[key] = tensor
                    continue
            elif config is not None:
                local_dim = local_attn_dim if role == "out_proj" else local_ffn_dim
                full_dim = full_attn_dim if role == "out_proj" else full_ffn_dim
                if tensor.ndim >= 2 and tensor.shape[1] == local_dim:
                    out[key] = tensor
                    continue
                if tensor.ndim < 2 or tensor.shape[1] != full_dim:
                    raise ValueError(
                        f"MiniMax-H3 {key} shape {tuple(tensor.shape)} dim 1 expected {full_dim} "
                        f"(or already-sliced {local_dim})"
                    )
            elif tensor.ndim < 2 or tensor.shape[1] % resolved_tp_size != 0:
                raise ValueError(
                    f"MiniMax-H3 {key} shape {tuple(tensor.shape)} dim 1 is not divisible by tp_size ({resolved_tp_size})"
                )

            out[key] = tensor.chunk(resolved_tp_size, dim=1)[resolved_tp_rank].clone(memory_format=torch.contiguous_format)

        else:
            out[key] = tensor

    return out


def _get_tp_network_class(base_cls: type) -> type:
    if base_cls in _TP_NETWORK_CLASSES:
        return _TP_NETWORK_CLASSES[base_cls]

    class _TPLoRANetwork(base_cls):
        def _expected_tp_shapes(self) -> Dict[str, tuple[int, ...]]:
            shapes: Dict[str, tuple[int, ...]] = {}
            for mod in self.unet_loras:
                shapes[f"{mod.lora_name}.lora_down.weight"] = tuple(mod.lora_down.weight.shape)
                shapes[f"{mod.lora_name}.lora_up.weight"] = tuple(mod.lora_up.weight.shape)
            return shapes

        def sync_tp_gradients(self) -> None:
            sync_tp_gradients(self)

        def prepare_tp_save_state_dict(self) -> None:
            prepare_tp_save_state_dict(self)

        def state_dict(self, *args, **kwargs):
            override = getattr(self, "_tp_save_override", None)
            if override is not None:
                return override
            return super().state_dict(*args, **kwargs)

        def save_weights(self, *args, **kwargs):
            if getattr(self, "_tp_size", 1) > 1:
                gathered = getattr(self, "_tp_gathered_state_dict", None)
                if gathered is None:
                    raise RuntimeError(
                        "MiniMax-H3 TP LoRA save_weights() requires calling prepare_tp_save_state_dict() "
                        "across all TP ranks before save_weights() on rank 0"
                    )
                self._tp_gathered_state_dict = None
                self._tp_save_override = gathered
                try:
                    return super().save_weights(*args, **kwargs)
                finally:
                    self._tp_save_override = None
            return super().save_weights(*args, **kwargs)

        def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
            if getattr(self, "_tp_size", 1) > 1:
                state_dict = slice_tp_lora_state_dict(
                    state_dict,
                    tp_size=self._tp_size,
                    tp_rank=self._tp_rank,
                    expected_shapes=self._expected_tp_shapes(),
                )
            result = super().load_state_dict(state_dict, strict=strict, **kwargs)
            if getattr(self, "_tp_size", 1) > 1:
                tag_and_sync_tp_lora(self, broadcast_replicated=False, strict_targets=False)
            return result

        def merge_to(self, text_encoders, unet, weights_sd, dtype=None, device=None, *args, **kwargs):
            if getattr(self, "_tp_size", 1) > 1:
                weights_sd = slice_tp_lora_state_dict(
                    weights_sd,
                    tp_size=self._tp_size,
                    tp_rank=self._tp_rank,
                    expected_shapes=self._expected_tp_shapes(),
                )
            return super().merge_to(text_encoders, unet, weights_sd, dtype, device, *args, **kwargs)

    _TPLoRANetwork.__name__ = f"TP{base_cls.__name__}"
    _TPLoRANetwork.__qualname__ = f"TP{base_cls.__qualname__}"
    _TP_NETWORK_CLASSES[base_cls] = _TPLoRANetwork
    return _TPLoRANetwork


def _maybe_wrap_tp_network(
    network: lora.LoRANetwork,
    *,
    unet: Optional[nn.Module],
    broadcast_replicated: bool,
    strict_targets: bool,
) -> lora.LoRANetwork:
    tp_size, tp_rank = _resolve_tp_from_model(unet)
    if tp_size <= 1:
        return network
    network.__class__ = _get_tp_network_class(type(network))
    network._tp_size = tp_size
    network._tp_rank = tp_rank
    network._tp_gathered_state_dict = None
    network._tp_save_override = None
    tag_and_sync_tp_lora(network, broadcast_replicated=broadcast_replicated, strict_targets=strict_targets)
    return network


def convert_lora_state_dict(weights_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Return ``weights_sd`` in the native ``lora_unet_*`` key format.

    Native state dicts pass through untouched. Diffusers-format ones (``diffusion_model.`` or
    ``transformer.`` prefix, ``lora_A``/``lora_B``, no alpha) are renamed to the Musubi keys
    with ``alpha = rank`` filled in, the same treatment ``hv_train_network`` gives HunyuanVideo
    LoRAs. Every H3 LoRA entry point (``--base_weights``, ``--lora_weight`` on each of its
    routes) goes through here so the third-party adapters load without a manual conversion.
    """
    if not weights_sd:
        return weights_sd
    first_key = next(iter(weights_sd))
    if first_key.startswith("lora_"):
        return weights_sd
    if first_key.startswith(_DIFFUSERS_KEY_PREFIXES):
        logger.info("Converting MiniMax-H3 LoRA weights from the Diffusers key format to the native format")
        return convert_lora.convert_from_diffusers("lora_unet_", weights_sd)
    return weights_sd


def _pattern_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = ast.literal_eval(value)
    return list(value)


def create_arch_network(
    multiplier: float,
    network_dim: Optional[int],
    network_alpha: Optional[float],
    vae: nn.Module,
    text_encoders: List[nn.Module],
    unet: nn.Module,
    neuron_dropout: Optional[float] = None,
    **kwargs,
):
    exclude_patterns = _pattern_list(kwargs.get("exclude_patterns"))
    exclude_patterns.append(_DEFAULT_EXCLUDE_PATTERN)
    kwargs["exclude_patterns"] = exclude_patterns
    network = lora.create_network(
        MINIMAX_H3_TARGET_REPLACE_MODULES,
        "lora_unet",
        multiplier,
        network_dim,
        network_alpha,
        vae,
        text_encoders,
        unet,
        neuron_dropout=neuron_dropout,
        **kwargs,
    )
    if not network.unet_loras:
        raise RuntimeError("MiniMax-H3 LoRA found zero target modules; check the target include/exclude patterns")
    return _maybe_wrap_tp_network(network, unet=unet, broadcast_replicated=True, strict_targets=True)


def create_arch_network_from_weights(
    multiplier: float,
    weights_sd: Dict[str, torch.Tensor],
    text_encoders: Optional[List[nn.Module]] = None,
    unet: Optional[nn.Module] = None,
    for_inference: bool = False,
    **kwargs,
) -> lora.LoRANetwork:
    # Search every Linear of the model, not just the DiTBlock targets of the training default:
    # the modules are created from the weights, so a saved LoRA decides its own coverage, and
    # third-party LoRAs (ai-toolkit and the training adapters) also carry token_refiner modules.
    network = lora.create_network_from_weights(
        None,
        multiplier,
        weights_sd,
        text_encoders,
        unet,
        for_inference,
        **kwargs,
    )
    return _maybe_wrap_tp_network(network, unet=unet, broadcast_replicated=False, strict_targets=False)