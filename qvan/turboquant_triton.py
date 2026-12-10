"""Fused Triton GPU Kernels for Google Research TurboQuant KV-Cache Compression.

Accelerates all 3 TurboQuant stages (Randomized Hadamard FWHT + Analytical Lloyd-Max
quantization + 1-Bit QJL unbiased residual sketch) in a SINGLE fused GPU kernel launch
per tensor (eliminating ~60 PyTorch kernel launches & intermediate HBM round-trips per
attention layer per decode token).

Architecture Coverage (head_dim in {64, 128, 256, 512}):
  - VME-1.1 (12B Looped Gemma-4): sliding (256) & global (512) attention + isolated Pass-1 Core KV
  - VME-LTF-Large-1.1 (24B Looped Magistral): 40 attention layers (128) + isolated Pass-1 Core KV
  - VME-A3B-Large-1.1 (30B-A3B Hybrid Mamba-MoE): Attention layers only (128); Mamba SSM stays F32
  - QVăn-30B (Qwen3.8-27B Hybrid Linear/Full): 16 Full-Attention layers (256); 48 Linear states intact

2D Kronecker Hadamard Design (Ultra-Low SRAM, Tensor Core Native):
  Because Sylvester-Hadamard matrices factorize exactly as H_{R*C} = H_R ⊗ H_C and H_C^T = H_C,
  for any row-major matrix M of shape [R, C]:
      vec(H_R @ (M @ H_C)) == H_{R*C} @ vec(M) == fwht_normalized(vec(M))
  - D = 256 -> R = 16, C = 16 (H_16 takes only 1 KB SRAM!)
  - D = 512 -> R = 32, C = 16 (H_32 + H_16 takes only 5 KB SRAM vs 1 MB dense H_512!)
  - D = 64, 128 -> direct H_D with num_stages=1 (16 KB / 64 KB SRAM).
  Every path maintains 100% bit-exact `TurboQuantBlock` schema compatibility with PyTorch reference.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_HADAMARD_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def is_triton_turboquant_available(device: torch.device | str | None = None) -> bool:
    if not _HAS_TRITON or not torch.cuda.is_available():
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    return True


def get_orthonormal_hadamard(dim: int, device: torch.device, pad_to: int | None = None) -> torch.Tensor:
    """Return cached orthonormal Sylvester-Hadamard matrix H_D (optionally zero-padded to pad_to x pad_to)."""
    assert (dim & (dim - 1)) == 0 and dim > 0, f"Hadamard requires power-of-2 dim, got {dim}"
    out_dim = dim if pad_to is None else int(pad_to)
    assert out_dim >= dim
    key = (dim, out_dim, str(device))
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < dim:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
    h = h * (1.0 / math.sqrt(dim))
    if out_dim > dim:
        padded = torch.zeros((out_dim, out_dim), dtype=torch.float32)
        padded[:dim, :dim] = h
        h = padded
    h = h.to(device=device, dtype=torch.float32).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


if _HAS_TRITON:

    # ------------------------------------------------------------------
    # Path A: Direct Hadamard Kernels for D in {64, 128} (batched BLOCK_M)
    # ------------------------------------------------------------------
    @triton.jit
    def _tq_quantize_direct_kernel(
        X_ptr,
        H_ptr,
        D1_ptr,
        D2_ptr,
        C_ptr,
        B_ptr,
        CODES_ptr,
        NORMS_ptr,
        QJL_ptr,
        RNORMS_ptr,
        N_ROWS,
        ORIG_DIM: tl.constexpr,
        PAD_DIM: tl.constexpr,
        NUM_BOUNDS: tl.constexpr,
        USE_QJL: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < N_ROWS
        offs_d = tl.arange(0, PAD_DIM)
        mask_orig = offs_d < ORIG_DIM

        x = tl.load(
            X_ptr + offs_m[:, None] * ORIG_DIM + offs_d[None, :],
            mask=mask_m[:, None] & mask_orig[None, :],
            other=0.0,
        ).to(tl.float32)

        norms = tl.maximum(tl.sqrt(tl.sum(x * x, axis=1)), 1e-6)
        tl.store(NORMS_ptr + offs_m, norms.to(tl.float16), mask=mask_m)
        unit_x = x / norms[:, None]

        d1 = tl.load(D1_ptr + offs_d).to(tl.float32)
        H = tl.load(H_ptr + offs_d[:, None] * PAD_DIM + offs_d[None, :]).to(tl.float32)

        rot = tl.dot(unit_x * d1[None, :], H, allow_tf32=False)
        sqrt_d = tl.sqrt(tl.full((), PAD_DIM, tl.float32))
        z = rot * sqrt_d

        codes = tl.zeros((BLOCK_M, PAD_DIM), dtype=tl.int32)
        for bi in tl.static_range(NUM_BOUNDS):
            bval = tl.load(B_ptr + bi).to(tl.float32)
            codes += (z > bval).to(tl.int32)

        tl.store(
            CODES_ptr + offs_m[:, None] * PAD_DIM + offs_d[None, :],
            codes.to(tl.uint8),
            mask=mask_m[:, None],
        )

        if USE_QJL:
            z_hat = tl.load(C_ptr + codes).to(tl.float32)
            x_hat = tl.dot(z_hat / sqrt_d, H, allow_tf32=False) * d1[None, :] * norms[:, None]
            residual = x - x_hat
            r_norm = tl.sqrt(tl.sum(residual * residual, axis=1))
            tl.store(RNORMS_ptr + offs_m, r_norm.to(tl.float16), mask=mask_m)
            d2 = tl.load(D2_ptr + offs_d).to(tl.float32)
            sketch = tl.dot(residual * d2[None, :], H, allow_tf32=False)
            sign_bits = (sketch >= 0.0).to(tl.uint8)
            tl.store(
                QJL_ptr + offs_m[:, None] * PAD_DIM + offs_d[None, :],
                sign_bits,
                mask=mask_m[:, None],
            )

    @triton.jit
    def _tq_dequant_packed2_direct_kernel(
        LM_PACKED_ptr,
        NORMS_ptr,
        QJL_PACKED_ptr,
        RNORMS_ptr,
        H_ptr,
        D1_ptr,
        D2_ptr,
        C_ptr,
        OUT_ptr,
        N_ROWS,
        ORIG_DIM: tl.constexpr,
        PAD_DIM: tl.constexpr,
        LM_BITS: tl.constexpr,
        USE_QJL: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < N_ROWS
        offs_d = tl.arange(0, PAD_DIM)
        mask_orig = offs_d < ORIG_DIM

        per_byte: tl.constexpr = 8 // LM_BITS
        lm_stride: tl.constexpr = PAD_DIM // per_byte
        byte_idx = offs_d // per_byte
        bit_shift = (offs_d % per_byte) * LM_BITS
        bit_mask: tl.constexpr = (1 << LM_BITS) - 1

        packed_lm = tl.load(
            LM_PACKED_ptr + offs_m[:, None] * lm_stride + byte_idx[None, :],
            mask=mask_m[:, None],
            other=0,
        ).to(tl.int32)
        codes = (packed_lm >> bit_shift[None, :]) & bit_mask

        norms = tl.load(NORMS_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        d1 = tl.load(D1_ptr + offs_d).to(tl.float32)
        H = tl.load(H_ptr + offs_d[:, None] * PAD_DIM + offs_d[None, :]).to(tl.float32)

        z_hat = tl.load(C_ptr + codes).to(tl.float32)
        inv_sqrt_d = 1.0 / tl.sqrt(tl.full((), PAD_DIM, tl.float32))
        x_hat = tl.dot(z_hat * inv_sqrt_d, H, allow_tf32=False) * d1[None, :] * norms[:, None]

        if USE_QJL:
            qjl_stride: tl.constexpr = PAD_DIM // 8
            q_byte_idx = offs_d // 8
            q_bit_shift = offs_d % 8
            packed_qjl = tl.load(
                QJL_PACKED_ptr + offs_m[:, None] * qjl_stride + q_byte_idx[None, :],
                mask=mask_m[:, None],
                other=0,
            ).to(tl.int32)
            signs = (((packed_qjl >> q_bit_shift[None, :]) & 1).to(tl.float32)) * 2.0 - 1.0
            r_norms = tl.load(RNORMS_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            d2 = tl.load(D2_ptr + offs_d).to(tl.float32)
            qjl_scale = r_norms * (1.2533141373155001 * inv_sqrt_d)
            x_hat = x_hat + tl.dot(signs, H, allow_tf32=False) * d2[None, :] * qjl_scale[:, None]

        tl.store(
            OUT_ptr + offs_m[:, None] * ORIG_DIM + offs_d[None, :],
            x_hat,
            mask=mask_m[:, None] & mask_orig[None, :],
        )

    @triton.jit
    def _tq_dequant_packed3_direct_kernel(
        LM_PACKED_ptr,
        NORMS_ptr,
        H_ptr,
        D1_ptr,
        C_ptr,
        OUT_ptr,
        N_ROWS,
        ORIG_DIM: tl.constexpr,
        PAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < N_ROWS
        offs_d = tl.arange(0, PAD_DIM)
        mask_orig = offs_d < ORIG_DIM

        n_groups: tl.constexpr = PAD_DIM // 8
        row_bytes: tl.constexpr = n_groups * 3
        grp = offs_d // 8
        slot = offs_d % 8
        base_off = offs_m[:, None] * row_bytes + (grp[None, :] * 3)

        b0 = tl.load(LM_PACKED_ptr + base_off, mask=mask_m[:, None], other=0).to(tl.int32)
        b1 = tl.load(LM_PACKED_ptr + base_off + 1, mask=mask_m[:, None], other=0).to(tl.int32)
        b2 = tl.load(LM_PACKED_ptr + base_off + 2, mask=mask_m[:, None], other=0).to(tl.int32)
        bits24 = b0 | (b1 << 8) | (b2 << 16)
        codes = (bits24 >> (slot[None, :] * 3)) & 0x7

        norms = tl.load(NORMS_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        d1 = tl.load(D1_ptr + offs_d).to(tl.float32)
        H = tl.load(H_ptr + offs_d[:, None] * PAD_DIM + offs_d[None, :]).to(tl.float32)

        z_hat = tl.load(C_ptr + codes).to(tl.float32)
        inv_sqrt_d = 1.0 / tl.sqrt(tl.full((), PAD_DIM, tl.float32))
        x_hat = tl.dot(z_hat * inv_sqrt_d, H, allow_tf32=False) * d1[None, :] * norms[:, None]

        tl.store(
            OUT_ptr + offs_m[:, None] * ORIG_DIM + offs_d[None, :],
            x_hat,
            mask=mask_m[:, None] & mask_orig[None, :],
        )

    # ------------------------------------------------------------------
    # Path B: 2D Kronecker Hadamard Kernels for D in {128 (16x8), 256 (16x16), 512 (32x16)}
    # Uses <= 5 KB SRAM total and up to 10x fewer FLOPs than dense H_D!
    # ------------------------------------------------------------------
    @triton.jit
    def _tq_quantize_kron_kernel(
        X_ptr,
        HR_ptr,
        HC_ptr,
        D1_ptr,
        D2_ptr,
        C_ptr,
        B_ptr,
        CODES_ptr,
        NORMS_ptr,
        QJL_ptr,
        RNORMS_ptr,
        ORIG_DIM: tl.constexpr,
        R_DIM: tl.constexpr,
        C_DIM: tl.constexpr,
        C_PAD: tl.constexpr,
        NUM_BOUNDS: tl.constexpr,
        USE_QJL: tl.constexpr,
    ):
        row_id = tl.program_id(0)
        offs_r = tl.arange(0, R_DIM)
        offs_c = tl.arange(0, C_PAD)
        mask_c = offs_c < C_DIM
        offs_flat = offs_r[:, None] * C_DIM + offs_c[None, :]
        PAD_DIM: tl.constexpr = R_DIM * C_DIM
        mask_valid = mask_c[None, :]
        mask_orig = mask_valid & (offs_flat < ORIG_DIM)

        x = tl.load(X_ptr + row_id * ORIG_DIM + offs_flat, mask=mask_orig, other=0.0).to(tl.float32)
        norm = tl.maximum(tl.sqrt(tl.sum(x * x)), 1e-6)
        tl.store(NORMS_ptr + row_id, norm.to(tl.float16))
        unit_x = x / norm

        d1 = tl.load(D1_ptr + offs_flat, mask=mask_valid, other=0.0).to(tl.float32)
        HR = tl.load(HR_ptr + offs_r[:, None] * R_DIM + offs_r[None, :]).to(tl.float32)
        HC = tl.load(HC_ptr + offs_c[:, None] * C_PAD + offs_c[None, :]).to(tl.float32)

        # 2D Kronecker FWHT: H_R @ ((unit_x * d1) @ H_C)
        rot = tl.dot(HR, tl.dot(unit_x * d1, HC, allow_tf32=False), allow_tf32=False)
        sqrt_d = tl.sqrt(tl.full((), PAD_DIM, tl.float32))
        z = rot * sqrt_d

        codes = tl.zeros((R_DIM, C_PAD), dtype=tl.int32)
        for bi in tl.static_range(NUM_BOUNDS):
            bval = tl.load(B_ptr + bi).to(tl.float32)
            codes += (z > bval).to(tl.int32)

        tl.store(CODES_ptr + row_id * PAD_DIM + offs_flat, codes.to(tl.uint8), mask=mask_valid)

        if USE_QJL:
            z_hat = tl.where(mask_valid, tl.load(C_ptr + codes, mask=mask_valid, other=0.0).to(tl.float32), 0.0)
            x_hat = tl.dot(HR, tl.dot(z_hat / sqrt_d, HC, allow_tf32=False), allow_tf32=False) * d1 * norm
            residual = tl.where(mask_valid, x - x_hat, 0.0)
            r_norm = tl.sqrt(tl.sum(residual * residual))
            tl.store(RNORMS_ptr + row_id, r_norm.to(tl.float16))

            d2 = tl.load(D2_ptr + offs_flat, mask=mask_valid, other=0.0).to(tl.float32)
            sketch = tl.dot(HR, tl.dot(residual * d2, HC, allow_tf32=False), allow_tf32=False)
            sign_bits = (sketch >= 0.0).to(tl.uint8)
            tl.store(QJL_ptr + row_id * PAD_DIM + offs_flat, sign_bits, mask=mask_valid)

    @triton.jit
    def _tq_dequant_packed2_kron_kernel(
        LM_PACKED_ptr,
        NORMS_ptr,
        QJL_PACKED_ptr,
        RNORMS_ptr,
        HR_ptr,
        HC_ptr,
        D1_ptr,
        D2_ptr,
        C_ptr,
        OUT_ptr,
        ORIG_DIM: tl.constexpr,
        R_DIM: tl.constexpr,
        C_DIM: tl.constexpr,
        C_PAD: tl.constexpr,
        LM_BITS: tl.constexpr,
        USE_QJL: tl.constexpr,
    ):
        row_id = tl.program_id(0)
        offs_r = tl.arange(0, R_DIM)
        offs_c = tl.arange(0, C_PAD)
        mask_c = offs_c < C_DIM
        offs_flat = offs_r[:, None] * C_DIM + offs_c[None, :]
        PAD_DIM: tl.constexpr = R_DIM * C_DIM
        mask_valid = mask_c[None, :]
        mask_orig = mask_valid & (offs_flat < ORIG_DIM)

        per_byte: tl.constexpr = 8 // LM_BITS
        lm_stride: tl.constexpr = PAD_DIM // per_byte
        byte_idx = offs_flat // per_byte
        bit_shift = (offs_flat % per_byte) * LM_BITS
        bit_mask: tl.constexpr = (1 << LM_BITS) - 1

        packed_lm = tl.load(LM_PACKED_ptr + row_id * lm_stride + byte_idx, mask=mask_valid, other=0).to(tl.int32)
        codes = (packed_lm >> bit_shift) & bit_mask

        norm = tl.load(NORMS_ptr + row_id).to(tl.float32)
        d1 = tl.load(D1_ptr + offs_flat, mask=mask_valid, other=0.0).to(tl.float32)
        HR = tl.load(HR_ptr + offs_r[:, None] * R_DIM + offs_r[None, :]).to(tl.float32)
        HC = tl.load(HC_ptr + offs_c[:, None] * C_PAD + offs_c[None, :]).to(tl.float32)

        z_hat = tl.where(mask_valid, tl.load(C_ptr + codes, mask=mask_valid, other=0.0).to(tl.float32), 0.0)
        inv_sqrt_d = 1.0 / tl.sqrt(tl.full((), PAD_DIM, tl.float32))
        x_hat = tl.dot(HR, tl.dot(z_hat * inv_sqrt_d, HC, allow_tf32=False), allow_tf32=False) * d1 * norm

        if USE_QJL:
            qjl_stride: tl.constexpr = PAD_DIM // 8
            q_byte_idx = offs_flat // 8
            q_bit_shift = offs_flat % 8
            packed_qjl = tl.load(QJL_PACKED_ptr + row_id * qjl_stride + q_byte_idx, mask=mask_valid, other=0).to(tl.int32)
            signs = tl.where(mask_valid, (((packed_qjl >> q_bit_shift) & 1).to(tl.float32)) * 2.0 - 1.0, 0.0)
            r_norm = tl.load(RNORMS_ptr + row_id).to(tl.float32)
            d2 = tl.load(D2_ptr + offs_flat, mask=mask_valid, other=0.0).to(tl.float32)
            qjl_scale = r_norm * (1.2533141373155001 * inv_sqrt_d)
            x_hat = x_hat + tl.dot(HR, tl.dot(signs, HC, allow_tf32=False), allow_tf32=False) * d2 * qjl_scale

        tl.store(OUT_ptr + row_id * ORIG_DIM + offs_flat, x_hat, mask=mask_orig)

    @triton.jit
    def _tq_dequant_packed3_kron_kernel(
        LM_PACKED_ptr,
        NORMS_ptr,
        HR_ptr,
        HC_ptr,
        D1_ptr,
        C_ptr,
        OUT_ptr,
        ORIG_DIM: tl.constexpr,
        R_DIM: tl.constexpr,
        C_DIM: tl.constexpr,
        C_PAD: tl.constexpr,
    ):
        row_id = tl.program_id(0)
        offs_r = tl.arange(0, R_DIM)
        offs_c = tl.arange(0, C_PAD)
        mask_c = offs_c < C_DIM
        offs_flat = offs_r[:, None] * C_DIM + offs_c[None, :]
        PAD_DIM: tl.constexpr = R_DIM * C_DIM
        mask_valid = mask_c[None, :]
        mask_orig = mask_valid & (offs_flat < ORIG_DIM)

        row_bytes: tl.constexpr = (PAD_DIM // 8) * 3
        grp = offs_flat // 8
        slot = offs_flat % 8
        base_off = row_id * row_bytes + (grp * 3)

        b0 = tl.load(LM_PACKED_ptr + base_off, mask=mask_valid, other=0).to(tl.int32)
        b1 = tl.load(LM_PACKED_ptr + base_off + 1, mask=mask_valid, other=0).to(tl.int32)
        b2 = tl.load(LM_PACKED_ptr + base_off + 2, mask=mask_valid, other=0).to(tl.int32)
        bits24 = b0 | (b1 << 8) | (b2 << 16)
        codes = (bits24 >> (slot * 3)) & 0x7

        norm = tl.load(NORMS_ptr + row_id).to(tl.float32)
        d1 = tl.load(D1_ptr + offs_flat, mask=mask_valid, other=0.0).to(tl.float32)
        HR = tl.load(HR_ptr + offs_r[:, None] * R_DIM + offs_r[None, :]).to(tl.float32)
        HC = tl.load(HC_ptr + offs_c[:, None] * C_PAD + offs_c[None, :]).to(tl.float32)

        z_hat = tl.where(mask_valid, tl.load(C_ptr + codes, mask=mask_valid, other=0.0).to(tl.float32), 0.0)
        inv_sqrt_d = 1.0 / tl.sqrt(tl.full((), PAD_DIM, tl.float32))
        x_hat = tl.dot(HR, tl.dot(z_hat * inv_sqrt_d, HC, allow_tf32=False), allow_tf32=False) * d1 * norm

        tl.store(OUT_ptr + row_id * ORIG_DIM + offs_flat, x_hat, mask=mask_orig)


def _kron_dims(pad_dim: int) -> tuple[int, int, int] | None:
    if pad_dim == 128:
        return (16, 8, 16)
    if pad_dim == 256:
        return (16, 16, 16)
    if pad_dim == 512:
        return (32, 16, 16)
    if pad_dim == 1024:
        return (32, 32, 32)
    return None


@torch.no_grad()
def triton_turboquant_quantize_raw(
    x: torch.Tensor,
    *,
    d1: torch.Tensor,
    d2: torch.Tensor,
    centroids: torch.Tensor,
    boundaries: torch.Tensor,
    pad_dim: int,
    use_qjl: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run fused Triton quantization returning `(codes_u8, norms_f16, qjl_bits_u8, res_norms_f16)`."""
    orig_shape = x.shape[:-1]
    orig_dim = int(x.shape[-1])
    x_2d = x.reshape(-1, orig_dim).contiguous()
    n_rows = int(x_2d.shape[0])
    device = x_2d.device

    codes = torch.empty((n_rows, pad_dim), dtype=torch.uint8, device=device)
    norms = torch.empty((n_rows,), dtype=torch.float16, device=device)
    qjl_bits = torch.empty((n_rows, pad_dim), dtype=torch.uint8, device=device) if use_qjl else codes
    res_norms = torch.empty((n_rows,), dtype=torch.float16, device=device) if use_qjl else norms

    kd = _kron_dims(pad_dim)
    if kd is not None:
        r_dim, c_dim, c_pad = kd
        HR = get_orthonormal_hadamard(r_dim, device)
        HC = get_orthonormal_hadamard(c_dim, device, pad_to=c_pad)
        _tq_quantize_kron_kernel[(n_rows,)](
            x_2d,
            HR,
            HC,
            d1,
            d2,
            centroids,
            boundaries,
            codes,
            norms,
            qjl_bits,
            res_norms,
            ORIG_DIM=orig_dim,
            R_DIM=r_dim,
            C_DIM=c_dim,
            C_PAD=c_pad,
            NUM_BOUNDS=int(boundaries.numel()),
            USE_QJL=bool(use_qjl),
            num_warps=4,
            num_stages=1,
        )
    else:
        H = get_orthonormal_hadamard(pad_dim, device)
        block_m = 32 if n_rows >= 32 else 16
        grid = (triton.cdiv(n_rows, block_m),)
        _tq_quantize_direct_kernel[grid](
            x_2d,
            H,
            d1,
            d2,
            centroids,
            boundaries,
            codes,
            norms,
            qjl_bits,
            res_norms,
            n_rows,
            ORIG_DIM=orig_dim,
            PAD_DIM=pad_dim,
            NUM_BOUNDS=int(boundaries.numel()),
            USE_QJL=bool(use_qjl),
            BLOCK_M=block_m,
            num_warps=4,
            num_stages=1,
        )

    return (
        codes.reshape(*orig_shape, pad_dim),
        norms.reshape(*orig_shape, 1),
        qjl_bits.reshape(*orig_shape, pad_dim) if use_qjl else None,
        res_norms.reshape(*orig_shape, 1) if use_qjl else None,
    )


@torch.no_grad()
def triton_turboquant_dequantize_packed(
    lm_packed: torch.Tensor,
    norms: torch.Tensor,
    qjl_packed: torch.Tensor | None,
    res_norms: torch.Tensor | None,
    *,
    d1: torch.Tensor,
    d2: torch.Tensor,
    centroids: torch.Tensor,
    orig_dim: int,
    pad_dim: int,
    lm_bits: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Zero-intermediate-unpack fused Triton dequantization directly from bit-packed `TurboQuantBlock`."""
    orig_shape = norms.shape[:-1]
    n_rows = int(norms.numel())
    device = lm_packed.device
    lm_2d = lm_packed.reshape(n_rows, -1).contiguous()
    norms_1d = norms.reshape(n_rows).contiguous()
    out_2d = torch.empty((n_rows, orig_dim), dtype=out_dtype, device=device)

    use_qjl = qjl_packed is not None and res_norms is not None
    qjl_2d = qjl_packed.reshape(n_rows, -1).contiguous() if use_qjl and qjl_packed is not None else lm_2d
    rn_1d = res_norms.reshape(n_rows).contiguous() if use_qjl and res_norms is not None else norms_1d

    kd = _kron_dims(pad_dim)
    if kd is not None:
        r_dim, c_dim, c_pad = kd
        HR = get_orthonormal_hadamard(r_dim, device)
        HC = get_orthonormal_hadamard(c_dim, device, pad_to=c_pad)
        if lm_bits == 3 and not use_qjl:
            _tq_dequant_packed3_kron_kernel[(n_rows,)](
                lm_2d,
                norms_1d,
                HR,
                HC,
                d1,
                centroids,
                out_2d,
                ORIG_DIM=orig_dim,
                R_DIM=r_dim,
                C_DIM=c_dim,
                C_PAD=c_pad,
                num_warps=4,
                num_stages=1,
            )
        elif lm_bits in (1, 2, 4):
            _tq_dequant_packed2_kron_kernel[(n_rows,)](
                lm_2d,
                norms_1d,
                qjl_2d,
                rn_1d,
                HR,
                HC,
                d1,
                d2,
                centroids,
                out_2d,
                ORIG_DIM=orig_dim,
                R_DIM=r_dim,
                C_DIM=c_dim,
                C_PAD=c_pad,
                LM_BITS=lm_bits,
                USE_QJL=use_qjl,
                num_warps=4,
                num_stages=1,
            )
        else:
            raise ValueError(f"Unsupported fused packed Triton config: lm_bits={lm_bits}, use_qjl={use_qjl}")
    else:
        H = get_orthonormal_hadamard(pad_dim, device)
        block_m = 32 if n_rows >= 32 else 16
        grid = (triton.cdiv(n_rows, block_m),)
        if lm_bits == 3 and not use_qjl:
            _tq_dequant_packed3_direct_kernel[grid](
                lm_2d,
                norms_1d,
                H,
                d1,
                centroids,
                out_2d,
                n_rows,
                ORIG_DIM=orig_dim,
                PAD_DIM=pad_dim,
                BLOCK_M=block_m,
                num_warps=4,
                num_stages=1,
            )
        elif lm_bits in (1, 2, 4):
            _tq_dequant_packed2_direct_kernel[grid](
                lm_2d,
                norms_1d,
                qjl_2d,
                rn_1d,
                H,
                d1,
                d2,
                centroids,
                out_2d,
                n_rows,
                ORIG_DIM=orig_dim,
                PAD_DIM=pad_dim,
                LM_BITS=lm_bits,
                USE_QJL=use_qjl,
                BLOCK_M=block_m,
                num_warps=4,
                num_stages=1,
            )
        else:
            raise ValueError(f"Unsupported fused packed Triton config: lm_bits={lm_bits}, use_qjl={use_qjl}")

    return out_2d.reshape(*orig_shape, orig_dim)
