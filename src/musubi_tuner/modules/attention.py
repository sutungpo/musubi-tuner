# Unified attention function supporting various implementations

from dataclasses import dataclass
import os
import warnings
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt
from typing import Optional, Union

try:
    import flash_attn
    from flash_attn.flash_attn_interface import _flash_attn_forward
    from flash_attn.flash_attn_interface import flash_attn_varlen_func
    from flash_attn.flash_attn_interface import flash_attn_func
except ImportError:
    flash_attn = None
    flash_attn_varlen_func = None
    _flash_attn_forward = None
    flash_attn_func = None

try:
    import flash_attn_interface  # FlashAttention 3 (Hopper)
except ImportError:
    flash_attn_interface = None

try:
    from sageattention import sageattn_varlen, sageattn
except ImportError:
    sageattn_varlen = None
    sageattn = None

try:
    import xformers.ops as xops
except ImportError:
    xops = None


# ---------------------------------------------------------------------------------------------
# Memory-saving SDPA for pre-Ampere GPUs (T4 / V100 / RTX 20xx, sm < 80).
#
# On these GPUs PyTorch's fused SDPA kernels reject bfloat16, so SDPA silently falls back to the
# "math" kernel, which materializes the full [B, H, S, S] score matrix (20+ GiB at S ~ 14k).
#   1) Preferred: run the memory-efficient (tiled, O(S) memory) kernel in float16. Inputs are clamped
#      to the fp16 range first (bf16 has fp32 range, fp16 does not), the output is cast back to bf16.
#      V is NOT rescaled: the output is a convex combination of V rows, so it cannot overflow if V
#      fits, and rescaling would shrink backward gradients into fp16 underflow territory.
#   2) Fallback: query-chunked attention, each chunk wrapped in activation checkpointing so only one
#      [B, H, chunk, S] block is alive at a time (forward and backward).
# Optional Triton-Turing path (tried first): set MUSUBI_TRITON_TURING=1. Uses a Triton FlashAttention-2
# fwd+bwd kernel (triton_attention.py, next to this file; needs the Triton-Turing fork). It self-tests on first use and
# falls back to the paths below if unavailable, if a mask/dropout is used, or if head_dim is unsupported.
# Env vars: MUSUBI_T4_FP16_SDPA=0 disables the fp16 path, MUSUBI_SDPA_CHUNK=<int> sets the chunk size
# (default 2048 query tokens), MUSUBI_SDPA_CHUNK=0 disables chunking.
# ---------------------------------------------------------------------------------------------
_T4_FP16_SDPA = os.environ.get("MUSUBI_T4_FP16_SDPA", "1") != "0"
_SDPA_CHUNK = int(os.environ.get("MUSUBI_SDPA_CHUNK", "2048"))
_FP16_LIMIT = 60000.0
_pre_ampere_cache = {}
_USE_TRITON_TURING = os.environ.get("MUSUBI_TRITON_TURING", "0") == "1"
_triton_mod = None
_triton_failed = False

try:
    from torch.nn.attention import sdpa_kernel as _sdpa_kernel, SDPBackend as _SDPBackend
except ImportError:  # torch < 2.3
    _sdpa_kernel = None
    _SDPBackend = None


def _is_pre_ampere_bf16(q: torch.Tensor) -> bool:
    if q.dtype != torch.bfloat16 or not q.is_cuda:
        return False
    idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    if idx not in _pre_ampere_cache:
        _pre_ampere_cache[idx] = torch.cuda.get_device_capability(idx) < (8, 0)
    return _pre_ampere_cache[idx]


def _try_triton_turing(q, k, v):
    global _triton_mod, _triton_failed
    if _triton_failed:
        return None
    try:
        if _triton_mod is None:
            try:
                from . import triton_attention as _m
            except ImportError:
                import triton_attention as _m
            _triton_mod = _m
        if not _triton_mod.triton_turing_supported(q, k, v):
            return None
        return _triton_mod.triton_turing_attention(q, k, v)
    except Exception as e:
        if "out of memory" in str(e).lower():
            raise
        _triton_failed = True
        warnings.warn(f"[attention] Triton-Turing path disabled: {e!r}")
        return None


def _sdpa_fp16_efficient(q, k, v, attn_mask, dropout_p):
    qh = q.clamp(-_FP16_LIMIT, _FP16_LIMIT).to(torch.float16)
    kh = k.clamp(-_FP16_LIMIT, _FP16_LIMIT).to(torch.float16)
    vh = v.clamp(-_FP16_LIMIT, _FP16_LIMIT).to(torch.float16)
    mask = attn_mask
    if mask is not None and mask.dtype != torch.bool:
        mask = mask.clamp(min=-_FP16_LIMIT).to(torch.float16)  # -inf/bf16-min -> finite, avoids NaN rows
    if _sdpa_kernel is not None:
        with _sdpa_kernel(_SDPBackend.EFFICIENT_ATTENTION):
            out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, dropout_p=dropout_p)
    else:
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=False, enable_mem_efficient=True):
            out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, dropout_p=dropout_p)
    return out.to(q.dtype)


def _sdpa_chunk_fn(qc, k, v, mask, dropout_p):
    return F.scaled_dot_product_attention(qc, k, v, attn_mask=mask, dropout_p=dropout_p)


def _sdpa_chunked(q, k, v, attn_mask, dropout_p, chunk):
    # q, k, v: [B, H, L, D]. Splits over query tokens; math kernel only sees [B, H, chunk, S].
    Lq = q.shape[-2]
    use_ckpt = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
    outs = []
    for s in range(0, Lq, chunk):
        e = min(s + chunk, Lq)
        m = attn_mask
        if m is not None and m.dim() >= 2 and m.shape[-2] == Lq:
            m = m[..., s:e, :]
        qc = q[..., s:e, :]
        if use_ckpt:
            o = _ckpt(_sdpa_chunk_fn, qc, k, v, m, dropout_p, use_reentrant=False)
        else:
            o = _sdpa_chunk_fn(qc, k, v, m, dropout_p)
        outs.append(o)
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=-2)


def sdpa(q, k, v, attn_mask=None, dropout_p=0.0):
    """Drop-in for F.scaled_dot_product_attention on [B, H, L, D] tensors, memory-safe on T4."""
    if not _is_pre_ampere_bf16(q):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)

    if _USE_TRITON_TURING and attn_mask is None and dropout_p == 0.0:
        out = _try_triton_turing(q, k, v)
        if out is not None:
            return out

    if _T4_FP16_SDPA:
        try:
            return _sdpa_fp16_efficient(q, k, v, attn_mask, dropout_p)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                raise
            # kernel constraints not met (alignment, mask shape, ...) -> chunked fallback below

    if _SDPA_CHUNK > 0 and q.shape[-2] > _SDPA_CHUNK:
        return _sdpa_chunked(q, k, v, attn_mask, dropout_p, _SDPA_CHUNK)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)


@dataclass
class AttentionParams:
    attn_mode: Optional[str] = None
    split_attn: bool = False
    img_len: Optional[int] = None
    attention_mask: Optional[torch.Tensor] = None
    seqlens: Optional[torch.Tensor] = None
    cu_seqlens: Optional[torch.Tensor] = None
    max_seqlen: Optional[int] = None

    def __post_init__(self):
        if self.attn_mode == "sdpa":
            self.attn_mode = "torch"

    @staticmethod
    def create_attention_params(attn_mode: Optional[str], split_attn: bool) -> "AttentionParams":
        return AttentionParams(attn_mode, split_attn)

    @staticmethod
    def create_attention_params_from_mask(
        attn_mode: Optional[str], split_attn: bool, img_len: Optional[int], attention_mask: Optional[torch.Tensor]
    ) -> "AttentionParams":
        if attention_mask is None:
            # No attention mask provided: assume all tokens are valid
            return AttentionParams(attn_mode, split_attn, None, None, None, None, None)
        else:
            # Note: attention_mask is only for text tokens, not including image tokens
            seqlens = attention_mask.sum(dim=1).to(torch.int32) + img_len  # [B]
            max_seqlen = attention_mask.shape[1] + img_len

            if split_attn:
                # cu_seqlens is not needed for split attention
                return AttentionParams(attn_mode, split_attn, img_len, attention_mask, seqlens, None, max_seqlen)

            # Convert attention mask to cumulative sequence lengths for flash attention
            batch_size = attention_mask.shape[0]
            cu_seqlens = torch.zeros([2 * batch_size + 1], dtype=torch.int32, device=attention_mask.device)
            for i in range(batch_size):
                cu_seqlens[2 * i + 1] = i * max_seqlen + seqlens[i]  # end of valid tokens for query
                cu_seqlens[2 * i + 2] = (i + 1) * max_seqlen  # end of all tokens for query

            # Expand attention mask to include image tokens
            attention_mask = torch.nn.functional.pad(attention_mask, (img_len, 0), value=1)  # [B, img_len + L]

            # attention bias for xformers
            if attn_mode == "xformers":
                seqlens_list = seqlens.cpu().tolist()
                attention_mask = xops.fmha.attn_bias.BlockDiagonalMask.from_seqlens(
                    seqlens_list, seqlens_list, device=attention_mask.device
                )
            elif attn_mode == "torch":
                attention_mask = attention_mask[:, None, None, :].to(torch.bool)  # [B, 1, 1, img_len + L]

            return AttentionParams(attn_mode, split_attn, img_len, attention_mask, seqlens, cu_seqlens, max_seqlen)


def _flash3_output(result):
    # older FlashAttention 3 releases return (out, softmax_lse); newer ones return out only
    return result[0] if isinstance(result, tuple) else result


def attention(
    qkv_or_q: Union[torch.Tensor, list],
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    attn_params: Optional[AttentionParams] = None,
    drop_rate: float = 0.0,
) -> torch.Tensor:
    """
    Compute scaled dot-product attention with variable sequence lengths.

    Handles batches with different sequence lengths by splitting and
    processing each sequence individually.

    Args:
        qkv_or_q: Query tensor [B, L, H, D]. or list of such tensors.
        k: Key tensor [B, L, H, D].
        v: Value tensor [B, L, H, D].
        attn_param: Attention parameters including mask and sequence lengths.
        drop_rate: Attention dropout rate.

    Returns:
        Attention output tensor [B, L, H*D].
    """
    if isinstance(qkv_or_q, list):
        q, k, v = qkv_or_q
        q: torch.Tensor = q
        qkv_or_q.clear()
        del qkv_or_q
    else:
        q: torch.Tensor = qkv_or_q
        del qkv_or_q
        assert k is not None and v is not None, "k and v must be provided if qkv_or_q is a tensor"
    if attn_params is None:
        attn_params = AttentionParams.create_attention_params("torch", False)

    # GQA: q may carry more heads than k/v (e.g. Krea 2 = 48 query / 12 kv heads). flash and
    # sageattn group heads natively inside the kernel (verified), so they ignore this. For the
    # torch (SDPA) path we expand k/v to q's head count below instead of passing enable_gqa=True,
    # because enable_gqa forces SDPA onto the slow math kernel (~7x slower than the fused kernels
    # at K2 scale); the repeat is numerically identical. Revert to enable_gqa=True once PyTorch's
    # fused (flash / mem-efficient) kernels gain native GQA support. (q/k/v here are [B, L, H, D].)
    enable_gqa = q.shape[-2] != k.shape[-2]

    # If split attn is False, attention mask is provided and all sequence lengths are same, we can trim the sequence
    seqlen_trimmed = False
    # Trim if all seqlens are the same, for attention modes other than flash or sageattn (which can handle masks efficiently)
    if (
        not attn_params.split_attn
        and attn_params.attention_mask is not None
        and attn_params.seqlens is not None
        and (attn_params.attn_mode != "flash" and attn_params.attn_mode != "sageattn")
    ):
        if torch.all(attn_params.seqlens == attn_params.seqlens[0]):
            seqlen = attn_params.seqlens[0].item()
            q = q[:, :seqlen]
            k = k[:, :seqlen]
            v = v[:, :seqlen]
            max_seqlen = attn_params.max_seqlen
            attn_params = AttentionParams.create_attention_params(attn_params.attn_mode, False)  # do not in-place modify
            attn_params.max_seqlen = max_seqlen  # keep max_seqlen for padding
            seqlen_trimmed = True

    # Determine tensor layout based on attention implementation
    if attn_params.attn_mode == "torch" or (
        attn_params.attn_mode == "sageattn" and (attn_params.split_attn or attn_params.cu_seqlens is None)
    ):
        transpose_fn = lambda x: x.transpose(1, 2)  # [B, H, L, D] for SDPA and sageattn with fixed length
        # pad on sequence length dimension
        pad_fn = lambda x, pad_to: torch.nn.functional.pad(x, (0, 0, 0, pad_to - x.shape[-2]), value=0)
    else:
        transpose_fn = lambda x: x  # [B, L, H, D] for other implementations
        # pad on sequence length dimension
        pad_fn = lambda x, pad_to: torch.nn.functional.pad(x, (0, 0, 0, 0, 0, pad_to - x.shape[-3]), value=0)

    # Process each batch element with its valid sequence lengths
    if attn_params.split_attn:
        if attn_params.seqlens is None:
            # If no seqlens provided, assume all tokens are valid
            attn_params = AttentionParams.create_attention_params(attn_params.attn_mode, True)  # do not in-place modify
            attn_params.seqlens = torch.tensor([q.shape[1]] * q.shape[0], device=q.device)
            attn_params.max_seqlen = q.shape[1]
        q = [transpose_fn(q[i : i + 1, : attn_params.seqlens[i]]) for i in range(len(q))]
        k = [transpose_fn(k[i : i + 1, : attn_params.seqlens[i]]) for i in range(len(k))]
        v = [transpose_fn(v[i : i + 1, : attn_params.seqlens[i]]) for i in range(len(v))]
    else:
        q = transpose_fn(q)
        k = transpose_fn(k)
        v = transpose_fn(v)

    if attn_params.attn_mode == "torch":
        if attn_params.split_attn:
            x = []
            for i in range(len(q)):
                qi, ki, vi = q[i], k[i], v[i]
                if enable_gqa:  # expand k/v heads to avoid SDPA's slow enable_gqa math path
                    g = qi.shape[1] // ki.shape[1]  # [B, H, L, D] -> heads at dim 1
                    ki = ki.repeat_interleave(g, dim=1)
                    vi = vi.repeat_interleave(g, dim=1)
                x_i = sdpa(qi, ki, vi, dropout_p=drop_rate)
                q[i] = None
                k[i] = None
                v[i] = None
                x.append(pad_fn(x_i, attn_params.max_seqlen))  # B, H, L, D
            x = torch.cat(x, dim=0)
            q, k, v = None, None, None

        else:
            if enable_gqa:  # expand k/v heads to avoid SDPA's slow enable_gqa math path
                g = q.shape[1] // k.shape[1]  # [B, H, L, D] -> heads at dim 1
                k = k.repeat_interleave(g, dim=1)
                v = v.repeat_interleave(g, dim=1)
            x = sdpa(q, k, v, attn_mask=attn_params.attention_mask, dropout_p=drop_rate)
            q, k, v = None, None, None

    elif attn_params.attn_mode == "xformers":
        if attn_params.split_attn:
            x = []
            for i in range(len(q)):
                qi, ki, vi = q[i], k[i], v[i]
                if enable_gqa:  # expand k/v heads to q's count; xformers 4D has no native GQA ([B, L, H, D] -> dim 2)
                    g = qi.shape[2] // ki.shape[2]
                    ki = ki.repeat_interleave(g, dim=2)
                    vi = vi.repeat_interleave(g, dim=2)
                x_i = xops.memory_efficient_attention(qi, ki, vi, p=drop_rate)
                q[i] = None
                k[i] = None
                v[i] = None
                x.append(pad_fn(x_i, attn_params.max_seqlen))  # B, L, H, D
            x = torch.cat(x, dim=0)
            q, k, v = None, None, None

        else:
            if enable_gqa:  # expand k/v heads to q's count; xformers 4D has no native GQA ([B, L, H, D] -> dim 2)
                g = q.shape[2] // k.shape[2]
                k = k.repeat_interleave(g, dim=2)
                v = v.repeat_interleave(g, dim=2)
            x = xops.memory_efficient_attention(q, k, v, attn_bias=attn_params.attention_mask, p=drop_rate)
            q, k, v = None, None, None

    elif attn_params.attn_mode == "sageattn":
        if attn_params.split_attn:
            x = []
            for i in range(len(q)):
                # HND seems to cause an error
                x_i = sageattn(q[i], k[i], v[i])  # B, H, L, D. No dropout support
                q[i] = None
                k[i] = None
                v[i] = None
                x.append(pad_fn(x_i, attn_params.max_seqlen))  # B, H, L, D
            x = torch.cat(x, dim=0)
            q, k, v = None, None, None
        elif attn_params.cu_seqlens is None:  # all tokens are valid
            x = sageattn(q, k, v)  # B, L, H, D. No dropout support
            q, k, v = None, None, None
        else:
            # Reshape to [(bxs), a, d]
            batch_size, seqlen = q.shape[0], q.shape[1]
            # reshape (not view): callers may pass non-contiguous q/k/v (e.g. Krea 2 transposes
            # [B,H,L,D]->[B,L,H,D] after RoPE); reshape copies only when needed, view-equivalent otherwise.
            q = q.reshape(q.shape[0] * q.shape[1], *q.shape[2:])  # [B*L, H, D]
            k = k.reshape(k.shape[0] * k.shape[1], *k.shape[2:])  # [B*L, H, D]
            v = v.reshape(v.shape[0] * v.shape[1], *v.shape[2:])  # [B*L, H, D]

            # Assume cu_seqlens_q == cu_seqlens_kv and max_seqlen_q == max_seqlen_kv. No dropout support
            x = sageattn_varlen(
                q, k, v, attn_params.cu_seqlens, attn_params.cu_seqlens, attn_params.max_seqlen, attn_params.max_seqlen
            )
            q, k, v = None, None, None

            # Reshape x with shape [(bxs), a, d] to [b, s, a, d]
            x = x.view(batch_size, seqlen, x.shape[-2], x.shape[-1])  # B, L, H, D

    elif attn_params.attn_mode == "flash":
        if attn_params.split_attn:
            x = []
            for i in range(len(q)):
                # HND seems to cause an error
                x_i = flash_attn_func(q[i], k[i], v[i], drop_rate)  # B, L, H, D
                q[i] = None
                k[i] = None
                v[i] = None
                x.append(pad_fn(x_i, attn_params.max_seqlen))  # B, L, H, D
            x = torch.cat(x, dim=0)
            q, k, v = None, None, None
        elif attn_params.cu_seqlens is None:  # all tokens are valid
            x = flash_attn_func(q, k, v, drop_rate)  # B, L, H, D
            q, k, v = None, None, None
        else:
            # Reshape to [(bxs), a, d]
            batch_size, seqlen = q.shape[0], q.shape[1]
            # reshape (not view): callers may pass non-contiguous q/k/v (e.g. Krea 2 transposes
            # [B,H,L,D]->[B,L,H,D] after RoPE); reshape copies only when needed, view-equivalent otherwise.
            q = q.reshape(q.shape[0] * q.shape[1], *q.shape[2:])  # [B*L, H, D]
            k = k.reshape(k.shape[0] * k.shape[1], *k.shape[2:])  # [B*L, H, D]
            v = v.reshape(v.shape[0] * v.shape[1], *v.shape[2:])  # [B*L, H, D]

            # Assume cu_seqlens_q == cu_seqlens_kv and max_seqlen_q == max_seqlen_kv
            x = flash_attn_varlen_func(
                q, k, v, attn_params.cu_seqlens, attn_params.cu_seqlens, attn_params.max_seqlen, attn_params.max_seqlen, drop_rate
            )
            q, k, v = None, None, None

            # Reshape x with shape [(bxs), a, d] to [b, s, a, d]
            x = x.view(batch_size, seqlen, x.shape[-2], x.shape[-1])  # B, L, H, D

    elif attn_params.attn_mode == "flash3":
        # FlashAttention 3 groups GQA heads in the kernel like flash; it has no dropout support
        if flash_attn_interface is None:
            raise RuntimeError("FlashAttention 3 was selected but flash_attn_interface is not installed")
        if attn_params.split_attn:
            x = []
            for i in range(len(q)):
                x_i = _flash3_output(flash_attn_interface.flash_attn_func(q[i], k[i], v[i]))  # B, L, H, D
                q[i] = None
                k[i] = None
                v[i] = None
                x.append(pad_fn(x_i, attn_params.max_seqlen))  # B, L, H, D
            x = torch.cat(x, dim=0)
            q, k, v = None, None, None
        elif attn_params.cu_seqlens is None:  # all tokens are valid
            x = _flash3_output(flash_attn_interface.flash_attn_func(q, k, v))  # B, L, H, D
            q, k, v = None, None, None
        else:
            # Reshape to [(bxs), a, d]
            batch_size, seqlen = q.shape[0], q.shape[1]
            q = q.reshape(q.shape[0] * q.shape[1], *q.shape[2:])  # [B*L, H, D]
            k = k.reshape(k.shape[0] * k.shape[1], *k.shape[2:])  # [B*L, H, D]
            v = v.reshape(v.shape[0] * v.shape[1], *v.shape[2:])  # [B*L, H, D]

            # Assume cu_seqlens_q == cu_seqlens_kv and max_seqlen_q == max_seqlen_kv
            x = _flash3_output(
                flash_attn_interface.flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    cu_seqlens_q=attn_params.cu_seqlens,
                    cu_seqlens_k=attn_params.cu_seqlens,
                    max_seqlen_q=attn_params.max_seqlen,
                    max_seqlen_k=attn_params.max_seqlen,
                )
            )
            q, k, v = None, None, None

            # Reshape x with shape [(bxs), a, d] to [b, s, a, d]
            x = x.view(batch_size, seqlen, x.shape[-2], x.shape[-1])  # B, L, H, D

    else:
        raise ValueError(f"Unsupported attention mode: {attn_params.attn_mode}")

    x = transpose_fn(x)  # [B, L, H, D]
    x = x.reshape(x.shape[0], x.shape[1], -1)  # [B, L, H*D]

    if seqlen_trimmed:
        x = torch.nn.functional.pad(x, (0, 0, 0, attn_params.max_seqlen - x.shape[1]), value=0)  # pad back to max_seqlen

    return x