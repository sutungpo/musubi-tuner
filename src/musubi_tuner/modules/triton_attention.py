# FlashAttention-2 (non-causal, no mask) for Turing / T4 (sm75) using the Triton-Turing fork.
#
# - Inputs are [B, H, N, D] bf16/fp16 tensors (q, k, v with the same N and H, i.e. plain MHA).
# - bf16 is clamped and cast to fp16 OUTSIDE the kernels, so everything runs on the fp16 tensor cores
#   (no need for TRITON_SM75_BF16_DOT_AS_F16). Output / gradients are cast back to the input dtype.
# - Backward: dO is rescaled by a power of two (lossless) so small LoRA gradients do not underflow in fp16.
# - Sequence lengths that are not a multiple of the block size are handled with masks.
# - First use runs a tiny self-test (fwd + bwd vs fp32 reference); on mismatch the path disables itself.
#
# Kernel structure follows the FA2 tutorial (06-fused-attention) of Triton; backward is split into
# dK/dV and dQ kernels, as recommended by the Triton-Turing README for 64 KB shared memory.

import warnings

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False

_FP16_LIMIT = 60000.0
_SUPPORTED_HEAD_DIMS = (16, 32, 64, 128)


if HAS_TRITON:

    # Configs from the Triton-Turing tutorial (06-fused-attention.py), sm75 / HEAD_DIM=128 / 64 KB shared memory:
    #  fwd: BLOCK_N>=64 -> num_stages<=2, 128x32 -> num_stages<=3 (higher depths are clamped to identical code).
    #  bwd: dK/dV kernel 64x64, 8 warps, 1 stage; dQ kernel 64 (q rows) x 32 (k cols), 4 warps, 3 stages.
    # Configs that do not fit are skipped by the autotuner.
    _FWD_CONFIGS = [
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=3),
    ]
    _BWD_KV_CONFIGS = [
        triton.Config({"BLOCK_N": 64, "BLOCK_M": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_N": 64, "BLOCK_M": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_M": 64}, num_warps=4, num_stages=2),
    ]
    _BWD_Q_CONFIGS = [
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
    ]

    @triton.autotune(configs=_FWD_CONFIGS, key=["N_BUCKET", "HEAD_DIM"])
    @triton.jit
    def _fwd_kernel(
        Q, K, V, O, M, sm_scale, H, N_CTX, N_BUCKET,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        start_m = tl.program_id(0)
        bh = tl.program_id(1)
        base = bh.to(tl.int64) * N_CTX * HEAD_DIM  # all tensors are contiguous [B, H, N, D]
        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        m_mask = offs_m < N_CTX

        q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        qk_scale = sm_scale * 1.44269504  # log2(e)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for start_n in range(0, N_CTX, BLOCK_N):
            cur_n = start_n + offs_n
            n_mask = cur_n < N_CTX
            k = tl.load(K + base + cur_n[:, None] * HEAD_DIM + offs_d[None, :], mask=n_mask[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * qk_scale
            qk = tl.where(n_mask[None, :], qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(V + base + cur_n[:, None] * HEAD_DIM + offs_d[None, :], mask=n_mask[:, None], other=0.0)
            acc = tl.dot(p.to(tl.float16), v, acc)
            m_i = m_ij

        acc = acc / l_i[:, None]
        lse = m_i + tl.log2(l_i)  # log2-domain logsumexp
        tl.store(M + bh.to(tl.int64) * N_CTX + offs_m, lse, mask=m_mask)
        tl.store(O + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], acc.to(tl.float16), mask=m_mask[:, None])

    @triton.jit
    def _bwd_preprocess(
        O, DO, Delta, N_CTX, BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        start_m = tl.program_id(0)
        bh = tl.program_id(1)
        base = bh.to(tl.int64) * N_CTX * HEAD_DIM
        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        m_mask = offs_m < N_CTX
        ptrs = base + offs_m[:, None] * HEAD_DIM + offs_d[None, :]
        o = tl.load(O + ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        do = tl.load(DO + ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        delta = tl.sum(o * do, axis=1)
        tl.store(Delta + bh.to(tl.int64) * N_CTX + offs_m, delta, mask=m_mask)

    @triton.autotune(configs=_BWD_KV_CONFIGS, key=["N_BUCKET", "HEAD_DIM"])
    @triton.jit
    def _bwd_dkdv(
        Q, K, V, DO, M, Delta, DK, DV, sm_scale, H, N_CTX, N_BUCKET,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        start_n = tl.program_id(0)
        bh = tl.program_id(1)
        base = bh.to(tl.int64) * N_CTX * HEAD_DIM
        row_base = bh.to(tl.int64) * N_CTX
        offs_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        n_mask = offs_n < N_CTX

        k = tl.load(K + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=n_mask[:, None], other=0.0)
        v = tl.load(V + base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=n_mask[:, None], other=0.0)
        dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        qk_scale = sm_scale * 1.44269504

        for start_m in range(0, N_CTX, BLOCK_M):
            cur_m = start_m + offs_m
            m_mask = cur_m < N_CTX
            q = tl.load(Q + base + cur_m[:, None] * HEAD_DIM + offs_d[None, :], mask=m_mask[:, None], other=0.0)
            do = tl.load(DO + base + cur_m[:, None] * HEAD_DIM + offs_d[None, :], mask=m_mask[:, None], other=0.0)
            lse = tl.load(M + row_base + cur_m, mask=m_mask, other=0.0)
            delta = tl.load(Delta + row_base + cur_m, mask=m_mask, other=0.0)

            qkT = tl.dot(k, tl.trans(q)) * qk_scale  # [BLOCK_N, BLOCK_M]
            pT = tl.math.exp2(qkT - lse[None, :])
            pT = tl.where(m_mask[None, :], pT, 0.0)
            dv = tl.dot(pT.to(tl.float16), do, dv)
            dpT = tl.dot(v, tl.trans(do))
            dsT = pT * (dpT - delta[None, :])
            dk = tl.dot(dsT.to(tl.float16), q, dk)

        dk = dk * sm_scale
        out_ptrs = base + offs_n[:, None] * HEAD_DIM + offs_d[None, :]
        tl.store(DK + out_ptrs, dk, mask=n_mask[:, None])
        tl.store(DV + out_ptrs, dv, mask=n_mask[:, None])

    @triton.autotune(configs=_BWD_Q_CONFIGS, key=["N_BUCKET", "HEAD_DIM"])
    @triton.jit
    def _bwd_dq(
        Q, K, V, DO, M, Delta, DQ, sm_scale, H, N_CTX, N_BUCKET,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        start_m = tl.program_id(0)
        bh = tl.program_id(1)
        base = bh.to(tl.int64) * N_CTX * HEAD_DIM
        row_base = bh.to(tl.int64) * N_CTX
        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        m_mask = offs_m < N_CTX

        q = tl.load(Q + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=m_mask[:, None], other=0.0)
        lse = tl.load(M + row_base + offs_m, mask=m_mask, other=0.0)
        delta = tl.load(Delta + row_base + offs_m, mask=m_mask, other=0.0)
        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        qk_scale = sm_scale * 1.44269504

        for start_n in range(0, N_CTX, BLOCK_N):
            cur_n = start_n + offs_n
            n_mask = cur_n < N_CTX
            k = tl.load(K + base + cur_n[:, None] * HEAD_DIM + offs_d[None, :], mask=n_mask[:, None], other=0.0)
            v = tl.load(V + base + cur_n[:, None] * HEAD_DIM + offs_d[None, :], mask=n_mask[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * qk_scale
            p = tl.math.exp2(qk - lse[:, None])
            p = tl.where(n_mask[None, :], p, 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq = tl.dot(ds.to(tl.float16), k, dq)

        dq = dq * sm_scale
        tl.store(DQ + base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], dq, mask=m_mask[:, None])


def _bucket(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


def _to_fp16_contig(x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.float16:
        x = x.clamp(-_FP16_LIMIT, _FP16_LIMIT)  # bf16 has fp32 range, fp16 does not
    return x.to(torch.float16).contiguous()


def _fwd(q, k, v, sm_scale):
    B, H, N, D = q.shape
    o = torch.empty_like(q)
    M = torch.empty((B * H, N), device=q.device, dtype=torch.float32)
    grid = lambda META: (triton.cdiv(N, META["BLOCK_M"]), B * H)
    _fwd_kernel[grid](q, k, v, o, M, sm_scale, H, N, _bucket(N), HEAD_DIM=D)
    return o, M


def _bwd(q, k, v, o, M, do, sm_scale):
    B, H, N, D = q.shape
    delta = torch.empty_like(M)
    _bwd_preprocess[(triton.cdiv(N, 64), B * H)](o, do, delta, N, BLOCK_M=64, HEAD_DIM=D)
    dq = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    dk = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    dv = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    grid_kv = lambda META: (triton.cdiv(N, META["BLOCK_N"]), B * H)
    _bwd_dkdv[grid_kv](q, k, v, do, M, delta, dk, dv, sm_scale, H, N, _bucket(N), HEAD_DIM=D)
    grid_q = lambda META: (triton.cdiv(N, META["BLOCK_M"]), B * H)
    _bwd_dq[grid_q](q, k, v, do, M, delta, dq, sm_scale, H, N, _bucket(N), HEAD_DIM=D)
    return dq, dk, dv


class _TritonTuringAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sm_scale):
        in_dtype = q.dtype
        qh, kh, vh = _to_fp16_contig(q), _to_fp16_contig(k), _to_fp16_contig(v)
        with torch.cuda.device(q.device):
            o, M = _fwd(qh, kh, vh, sm_scale)
        ctx.save_for_backward(qh, kh, vh, o, M)
        ctx.sm_scale = sm_scale
        ctx.in_dtype = in_dtype
        return o.to(in_dtype)

    @staticmethod
    def backward(ctx, do):
        qh, kh, vh, o, M = ctx.saved_tensors
        in_dtype = ctx.in_dtype
        # Rescale dO by a power of two so max|dO| is in [1, 2): lossless, avoids fp16 underflow of tiny gradients.
        amax = do.detach().abs().amax().float()
        s = torch.exp2(-torch.floor(torch.log2(amax.clamp_min(1e-30))))
        s = s.clamp(max=4096.0 if do.dtype == torch.float16 else 2.0**60)
        dos = (do * s.to(do.dtype)).clamp(-_FP16_LIMIT, _FP16_LIMIT).to(torch.float16).contiguous()
        with torch.cuda.device(qh.device):
            dq, dk, dv = _bwd(qh, kh, vh, o, M, dos, ctx.sm_scale)
        inv_s = 1.0 / s
        dq = dq.mul_(inv_s).to(in_dtype)
        dk = dk.mul_(inv_s).to(in_dtype)
        dv = dv.mul_(inv_s).to(in_dtype)
        return dq, dk, dv, None


def triton_turing_attention(q, k, v):
    """q, k, v: [B, H, N, D] (bf16 or fp16). Returns [B, H, N, D] in the input dtype."""
    return _TritonTuringAttn.apply(q, k, v, float(q.shape[-1]) ** -0.5)


_selftest_cache = {}


def _selftest(device, head_dim) -> bool:
    key = (str(device), head_dim)
    if key in _selftest_cache:
        return _selftest_cache[key]
    ok = False
    try:
        with torch.enable_grad(), torch.cuda.device(device):
            g = torch.Generator(device=device)
            g.manual_seed(0)
            B, H, N = 1, 2, 200  # 200 is not a multiple of any block size -> exercises masking
            mk = lambda sc: (torch.randn(B, H, N, head_dim, device=device, generator=g) * sc).to(torch.bfloat16)
            q0, k0, v0, go = mk(1.0), mk(1.0), mk(1.0), mk(1e-4)  # tiny dO exercises the gradient rescale
            q, k, v = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
            out = triton_turing_attention(q, k, v)
            out.backward(go)
            qr, kr, vr = [t.float().clone().requires_grad_(True) for t in (q0, k0, v0)]
            ref = torch.softmax((qr @ kr.transpose(-1, -2)) * head_dim**-0.5, -1) @ vr
            ref.backward(go.float())

            def err(a, b):
                return ((a.float() - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()

            errs = [err(out, ref), err(q.grad, qr.grad), err(k.grad, kr.grad), err(v.grad, vr.grad)]
            ok = all(e < 5e-2 for e in errs)
            if not ok:
                warnings.warn(f"[triton_turing] self-test mismatch (out,dq,dk,dv rel err = {errs}); disabling Triton attention.")
    except Exception as e:  # compile error, missing backend, ...
        warnings.warn(f"[triton_turing] self-test failed: {e!r}; disabling Triton attention.")
    _selftest_cache[key] = ok
    return ok


def triton_turing_supported(q, k, v) -> bool:
    return (
        HAS_TRITON
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.dim() == 4
        and q.shape == k.shape == v.shape  # plain MHA, same q/k length
        and q.shape[-1] in _SUPPORTED_HEAD_DIMS
        and _selftest(q.device, q.shape[-1])
    )
