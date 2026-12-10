"""Google Research TurboQuant KV-Cache Compression for VME-1.0 (12-24-12 Looped Transformer).

Implements the 3-stage data-oblivious vector quantization algorithm (TurboQuant):
  1. Randomized Orthogonal Rotation via Fast Walsh-Hadamard Transform (FWHT) with
     deterministic per-layer Rademacher signs D in {-1, +1}^d to eliminate outlier channels.
  2. Optimal Scalar Quantization (analytical Gaussian Lloyd-Max centroids on unit-sphere
     rotated coordinates) using (b - 1) bits for Keys and b bits for Values.
  3. 1-Bit QJL (Quick Johnson-Lindenstrauss) Residual Sign-Bit Correction on Keys so that
     reconstructed inner products <q, k_hat> remain unbiased for attention logits.

Key VME-1.0 Integration Property:
  Because VME-1.0 isolates Pass-1 Core KV states (`_vme_pass1_core_cache`, raw Prelude scale)
  from Pass-2 Core KV states (`past_key_values`, RMSNorm_loop unit scale), each cache
  maintains its own independent TurboQuant state and per-vector L2 norms — preventing
  cross-pass distribution interference while compressing resting KV VRAM by ~4.8x-5.2x.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

# Exact analytical Lloyd-Max centroids for standard normal N(0, 1)
# Source: Max (1960) / Lloyd (1982) optimal Gaussian scalar quantizers
_LLOYD_MAX_CENTROIDS: dict[int, tuple[float, ...]] = {
    1: (-0.79788456, 0.79788456),
    2: (-1.51041761, -0.45278004, 0.45278004, 1.51041761),
    3: (
        -2.15194568,
        -1.34390926,
        -0.75600525,
        -0.24509416,
        0.24509416,
        0.75600525,
        1.34390926,
        2.15194568,
    ),
    4: (
        -2.732578,
        -2.069018,
        -1.618049,
        -1.256224,
        -0.942345,
        -0.656757,
        -0.388042,
        -0.128395,
        0.128395,
        0.388042,
        0.656757,
        0.942345,
        1.256224,
        1.618049,
        2.069018,
        2.732578,
    ),
}

_SQRT_PI_OVER_2 = math.sqrt(math.pi / 2.0)


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def fwht_normalized(x: torch.Tensor) -> torch.Tensor:
    """Vectorized orthonormal Fast Walsh-Hadamard Transform along the last dimension.

    Satisfies `fwht_normalized(fwht_normalized(x)) == x` (exact involution & orthogonal).
    Requires `x.shape[-1]` to be a power of 2.
    """
    d = x.shape[-1]
    assert (d & (d - 1)) == 0 and d > 0, f"FWHT requires power-of-2 dimension, got {d}"
    h = x.reshape(-1, d)
    step = 1
    while step < d:
        h = h.view(-1, d // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.cat([a + b, a - b], dim=-1)
        step *= 2
    return (h * (1.0 / math.sqrt(d))).reshape(x.shape)


def _pack_lowbit(indices: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes in [0, 2^bits - 1] along last dim into uint8 bytes."""
    assert bits in (1, 2, 4), f"Supported packing bitwidths: 1, 2, 4; got {bits}"
    per_byte = 8 // bits
    orig_d = indices.shape[-1]
    pad = (per_byte - (orig_d % per_byte)) % per_byte
    if pad:
        indices = torch.nn.functional.pad(indices, (0, pad), value=0)
    reshaped = indices.to(torch.uint8).reshape(*indices.shape[:-1], -1, per_byte)
    packed = torch.zeros(reshaped.shape[:-1], dtype=torch.uint8, device=indices.device)
    for slot in range(per_byte):
        packed |= reshaped[..., slot] << (slot * bits)
    return packed


def _unpack_lowbit(packed: torch.Tensor, bits: int, orig_dim: int) -> torch.Tensor:
    """Unpack uint8 bytes back into integer codes in [0, 2^bits - 1] of length `orig_dim`."""
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    parts = [((packed >> (slot * bits)) & mask) for slot in range(per_byte)]
    unpacked = torch.stack(parts, dim=-1).reshape(*packed.shape[:-1], -1)
    return unpacked[..., :orig_dim]


def _pack_3bit(indices: torch.Tensor) -> torch.Tensor:
    """Pack 3-bit codes (8 values -> 3 bytes) cleanly along the last dimension."""
    orig_d = indices.shape[-1]
    pad = (8 - (orig_d % 8)) % 8
    if pad:
        indices = torch.nn.functional.pad(indices, (0, pad), value=0)
    g = indices.to(torch.int32).reshape(*indices.shape[:-1], -1, 8)
    bits24 = (
        g[..., 0]
        | (g[..., 1] << 3)
        | (g[..., 2] << 6)
        | (g[..., 3] << 9)
        | (g[..., 4] << 12)
        | (g[..., 5] << 15)
        | (g[..., 6] << 18)
        | (g[..., 7] << 21)
    )
    b0 = (bits24 & 0xFF).to(torch.uint8)
    b1 = ((bits24 >> 8) & 0xFF).to(torch.uint8)
    b2 = ((bits24 >> 16) & 0xFF).to(torch.uint8)
    return torch.stack([b0, b1, b2], dim=-1).reshape(*indices.shape[:-1], -1)


def _unpack_3bit(packed: torch.Tensor, orig_dim: int) -> torch.Tensor:
    """Unpack 3-bit packed uint8 stream back to integer codes of length `orig_dim`."""
    b = packed.to(torch.int32).reshape(*packed.shape[:-1], -1, 3)
    bits24 = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    vals = torch.stack([(bits24 >> (3 * i)) & 0x7 for i in range(8)], dim=-1)
    return vals.reshape(*packed.shape[:-1], -1)[..., :orig_dim].to(torch.uint8)


def pack_codes(indices: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 3:
        return _pack_3bit(indices)
    return _pack_lowbit(indices, bits)


def unpack_codes(packed: torch.Tensor, bits: int, orig_dim: int) -> torch.Tensor:
    if bits == 3:
        return _unpack_3bit(packed, orig_dim)
    return _unpack_lowbit(packed, bits, orig_dim)


@dataclass
class TurboQuantBlock:
    """Compressed TurboQuant representation of a [B, H, T, D] Key or Value tensor."""

    lm_packed: torch.Tensor  # uint8 packed Lloyd-Max indices
    norms: torch.Tensor  # float16 [B, H, T, 1] vector L2 norms
    qjl_packed: torch.Tensor | None  # uint8 1-bit QJL residual signs (for Keys)
    res_norms: torch.Tensor | None  # float16 [B, H, T, 1] residual L2 norms (for Keys)
    orig_dim: int
    padded_dim: int
    lm_bits: int
    dtype: torch.dtype

    def nbytes(self) -> int:
        total = self.lm_packed.numel() * self.lm_packed.element_size()
        total += self.norms.numel() * self.norms.element_size()
        if self.qjl_packed is not None:
            total += self.qjl_packed.numel() * self.qjl_packed.element_size()
        if self.res_norms is not None:
            total += self.res_norms.numel() * self.res_norms.element_size()
        return int(total)

    def bf16_equivalent_bytes(self) -> int:
        # [B, H, T, orig_dim] * 2 bytes
        b, h, t, _ = self.norms.shape
        return int(b * h * t * self.orig_dim * 2)

    @property
    def seq_len(self) -> int:
        return int(self.norms.shape[-2])

    def concat(self, other: "TurboQuantBlock") -> "TurboQuantBlock":
        return TurboQuantBlock(
            lm_packed=torch.cat([self.lm_packed, other.lm_packed], dim=-2),
            norms=torch.cat([self.norms, other.norms], dim=-2),
            qjl_packed=(
                torch.cat([self.qjl_packed, other.qjl_packed], dim=-2)
                if (self.qjl_packed is not None and other.qjl_packed is not None)
                else None
            ),
            res_norms=(
                torch.cat([self.res_norms, other.res_norms], dim=-2)
                if (self.res_norms is not None and other.res_norms is not None)
                else None
            ),
            orig_dim=self.orig_dim,
            padded_dim=self.padded_dim,
            lm_bits=self.lm_bits,
            dtype=self.dtype,
        )

    def tail(self, keep_tokens: int) -> "TurboQuantBlock":
        return TurboQuantBlock(
            lm_packed=self.lm_packed[:, :, -keep_tokens:, :].contiguous(),
            norms=self.norms[:, :, -keep_tokens:, :].contiguous(),
            qjl_packed=(
                self.qjl_packed[:, :, -keep_tokens:, :].contiguous()
                if self.qjl_packed is not None
                else None
            ),
            res_norms=(
                self.res_norms[:, :, -keep_tokens:, :].contiguous()
                if self.res_norms is not None
                else None
            ),
            orig_dim=self.orig_dim,
            padded_dim=self.padded_dim,
            lm_bits=self.lm_bits,
            dtype=self.dtype,
        )


class TurboQuantCodec:
    """Data-oblivious Hadamard + Lloyd-Max + 1-Bit QJL codec for KV vectors.

    Automatically dispatches to the fused Triton GPU kernels (`architecture.turboquant_triton`)
    on CUDA when `use_triton=True` and `pad_dim <= 512`, eliminating ~60 PyTorch kernel launches
    per layer per decode step while maintaining bit-exact `TurboQuantBlock` format parity.
    """

    def __init__(self, *, bits: int = 3, use_qjl: bool = True, seed: int = 2026, use_triton: bool = True) -> None:
        if bits < 2 or bits > 4:
            raise ValueError(f"TurboQuantCodec supports bits in {{2, 3, 4}}, got {bits}")
        self.bits = bits
        self.use_qjl = bool(use_qjl)
        self.lm_bits = (bits - 1) if self.use_qjl else bits
        self.seed = int(seed)
        self.use_triton = bool(use_triton)
        self._sign_cache: dict[tuple[int, str, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._centroid_cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_signs(self, dim: int, device: torch.device, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (dim, str(device), layer_idx)
        cached = self._sign_cache.get(key)
        if cached is not None:
            return cached
        g = torch.Generator(device="cpu")
        g.manual_seed(self.seed + layer_idx * 9973 + dim * 31)
        d1 = (torch.randint(0, 2, (dim,), generator=g) * 2 - 1).to(dtype=torch.float32, device=device)
        d2 = (torch.randint(0, 2, (dim,), generator=g) * 2 - 1).to(dtype=torch.float32, device=device)
        self._sign_cache[key] = (d1, d2)
        return d1, d2

    def _get_centroids(self, lm_bits: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (lm_bits, str(device))
        cached = self._centroid_cache.get(key)
        if cached is not None:
            return cached
        c = torch.tensor(_LLOYD_MAX_CENTROIDS[lm_bits], dtype=torch.float32, device=device)
        boundaries = 0.5 * (c[:-1] + c[1:])
        self._centroid_cache[key] = (c, boundaries)
        return c, boundaries

    @torch.no_grad()
    def quantize(self, x: torch.Tensor, *, layer_idx: int = 0) -> TurboQuantBlock:
        orig_dtype = x.dtype
        orig_dim = int(x.shape[-1])
        pad_dim = _next_pow2(orig_dim)

        if self.use_triton and x.is_cuda and pad_dim <= 512:
            from qvan.turboquant_triton import is_triton_turboquant_available, triton_turboquant_quantize_raw

            if is_triton_turboquant_available(x.device):
                d1, d2 = self._get_signs(pad_dim, x.device, layer_idx)
                centroids, boundaries = self._get_centroids(self.lm_bits, x.device)
                codes, norms, qjl_bits, res_norms = triton_turboquant_quantize_raw(
                    x,
                    d1=d1,
                    d2=d2,
                    centroids=centroids,
                    boundaries=boundaries,
                    pad_dim=pad_dim,
                    use_qjl=self.use_qjl,
                )
                lm_packed = pack_codes(codes, self.lm_bits)
                qjl_packed = _pack_lowbit(qjl_bits, 1) if qjl_bits is not None else None
                return TurboQuantBlock(
                    lm_packed=lm_packed,
                    norms=norms,
                    qjl_packed=qjl_packed,
                    res_norms=res_norms,
                    orig_dim=orig_dim,
                    padded_dim=pad_dim,
                    lm_bits=self.lm_bits,
                    dtype=orig_dtype,
                )

        xf = x.float()
        if pad_dim > orig_dim:
            xf = torch.nn.functional.pad(xf, (0, pad_dim - orig_dim), value=0.0)

        d1, d2 = self._get_signs(pad_dim, xf.device, layer_idx)
        centroids, boundaries = self._get_centroids(self.lm_bits, xf.device)

        norms = xf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        unit_x = xf / norms
        # Stage 1: Randomized Orthogonal Hadamard Rotation
        rot = fwht_normalized(unit_x * d1)
        # Scale by sqrt(pad_dim) so coordinates ~ N(0, 1)
        z = rot * math.sqrt(pad_dim)

        # Stage 2: Optimal Lloyd-Max Scalar Quantization
        codes = torch.bucketize(z, boundaries).to(torch.uint8)
        lm_packed = pack_codes(codes, self.lm_bits)

        qjl_packed: torch.Tensor | None = None
        res_norms: torch.Tensor | None = None
        if self.use_qjl:
            # Stage 3: 1-bit QJL Residual Sign-Bit Correction for unbiased inner products
            z_hat = centroids[codes.long()]
            rot_hat = z_hat / math.sqrt(pad_dim)
            x_hat = fwht_normalized(rot_hat) * d1 * norms
            residual = xf - x_hat
            r_norm = residual.norm(dim=-1, keepdim=True)
            sketch = fwht_normalized(residual * d2)
            sign_bits = (sketch >= 0).to(torch.uint8)
            qjl_packed = _pack_lowbit(sign_bits, 1)
            res_norms = r_norm.to(torch.float16)

        return TurboQuantBlock(
            lm_packed=lm_packed,
            norms=norms.to(torch.float16),
            qjl_packed=qjl_packed,
            res_norms=res_norms,
            orig_dim=orig_dim,
            padded_dim=pad_dim,
            lm_bits=self.lm_bits,
            dtype=orig_dtype,
        )

    @torch.no_grad()
    def dequantize(self, block: TurboQuantBlock, *, layer_idx: int = 0) -> torch.Tensor:
        device = block.lm_packed.device
        pad_dim = block.padded_dim
        d1, d2 = self._get_signs(pad_dim, device, layer_idx)
        centroids, _ = self._get_centroids(block.lm_bits, device)

        if self.use_triton and device.type == "cuda" and pad_dim <= 512:
            from qvan.turboquant_triton import is_triton_turboquant_available, triton_turboquant_dequantize_packed

            if is_triton_turboquant_available(device) and (
                (block.lm_bits == 3 and block.qjl_packed is None) or block.lm_bits in (1, 2, 4)
            ):
                return triton_turboquant_dequantize_packed(
                    block.lm_packed,
                    block.norms,
                    block.qjl_packed,
                    block.res_norms,
                    d1=d1,
                    d2=d2,
                    centroids=centroids,
                    orig_dim=block.orig_dim,
                    pad_dim=pad_dim,
                    lm_bits=block.lm_bits,
                    out_dtype=block.dtype,
                )

        codes = unpack_codes(block.lm_packed, block.lm_bits, pad_dim).long()
        z_hat = centroids[codes]
        rot_hat = z_hat / math.sqrt(pad_dim)
        x_hat = fwht_normalized(rot_hat) * d1 * block.norms.float()

        if block.qjl_packed is not None and block.res_norms is not None:
            sign_bits = _unpack_lowbit(block.qjl_packed, 1, pad_dim).float()
            signs = sign_bits * 2.0 - 1.0  # {-1, +1}
            # Unbiased inverse QJL residual reconstruction: sqrt(pi/2) / sqrt(d) * ||r|| * R_2^{-1}(sign)
            r_hat = fwht_normalized(signs) * d2 * (block.res_norms.float() * (_SQRT_PI_OVER_2 / math.sqrt(pad_dim)))
            x_hat = x_hat + r_hat

        return x_hat[..., : block.orig_dim].to(block.dtype)


# ---------------------------------------------------------------------------
# Hugging Face `DynamicCache` Drop-In Subclass (Transformers 5.26+ Compatible)
# ---------------------------------------------------------------------------

try:
    from transformers.cache_utils import DynamicCache, DynamicLayer, DynamicSlidingWindowLayer

    _HAS_HF_DYNAMIC_CACHE = True
except ImportError:  # pragma: no cover
    _HAS_HF_DYNAMIC_CACHE = False


if _HAS_HF_DYNAMIC_CACHE:

    class TurboQuantDynamicLayer(DynamicLayer):
        """Full-attention DynamicLayer storing Keys & Values in TurboQuant compressed blocks."""

        def __init__(self, *, layer_idx: int, key_codec: TurboQuantCodec, val_codec: TurboQuantCodec) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.key_codec = key_codec
            self.val_codec = val_codec
            self.k_block: TurboQuantBlock | None = None
            self.v_block: TurboQuantBlock | None = None

        def get_seq_length(self) -> int:
            return 0 if self.k_block is None else self.k_block.seq_len

        def update(
            self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if not self.is_initialized:
                self.dtype, self.device = key_states.dtype, key_states.device
                self.is_initialized = True

            k_new = self.key_codec.quantize(key_states, layer_idx=self.layer_idx)
            v_new = self.val_codec.quantize(value_states, layer_idx=self.layer_idx)
            self.k_block = k_new if self.k_block is None else self.k_block.concat(k_new)
            self.v_block = v_new if self.v_block is None else self.v_block.concat(v_new)

            k_full = self.key_codec.dequantize(self.k_block, layer_idx=self.layer_idx)
            v_full = self.val_codec.dequantize(self.v_block, layer_idx=self.layer_idx)
            return k_full, v_full

        def crop(self, max_length: int) -> None:
            if self.k_block is not None and self.k_block.seq_len > max_length:
                # Keep prefix [0:max_length]
                self.k_block = TurboQuantBlock(
                    lm_packed=self.k_block.lm_packed[:, :, :max_length, :].contiguous(),
                    norms=self.k_block.norms[:, :, :max_length, :].contiguous(),
                    qjl_packed=(
                        self.k_block.qjl_packed[:, :, :max_length, :].contiguous()
                        if self.k_block.qjl_packed is not None
                        else None
                    ),
                    res_norms=(
                        self.k_block.res_norms[:, :, :max_length, :].contiguous()
                        if self.k_block.res_norms is not None
                        else None
                    ),
                    orig_dim=self.k_block.orig_dim,
                    padded_dim=self.k_block.padded_dim,
                    lm_bits=self.k_block.lm_bits,
                    dtype=self.k_block.dtype,
                )
            if self.v_block is not None and self.v_block.seq_len > max_length:
                self.v_block = TurboQuantBlock(
                    lm_packed=self.v_block.lm_packed[:, :, :max_length, :].contiguous(),
                    norms=self.v_block.norms[:, :, :max_length, :].contiguous(),
                    qjl_packed=None,
                    res_norms=None,
                    orig_dim=self.v_block.orig_dim,
                    padded_dim=self.v_block.padded_dim,
                    lm_bits=self.v_block.lm_bits,
                    dtype=self.v_block.dtype,
                )

    class TurboQuantSlidingWindowLayer(DynamicSlidingWindowLayer):
        """Sliding-window DynamicLayer storing bounded KV window in TurboQuant compressed blocks."""

        def __init__(
            self,
            sliding_window: int,
            *,
            layer_idx: int,
            key_codec: TurboQuantCodec,
            val_codec: TurboQuantCodec,
        ) -> None:
            super().__init__(sliding_window=sliding_window)
            self.layer_idx = layer_idx
            self.key_codec = key_codec
            self.val_codec = val_codec
            self.k_block: TurboQuantBlock | None = None
            self.v_block: TurboQuantBlock | None = None

        def get_seq_length(self) -> int:
            return int(self.cumulative_length)

        def update(
            self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if not self.is_initialized:
                self.dtype, self.device = key_states.dtype, key_states.device
                self.is_initialized = True

            self.cumulative_length += int(key_states.shape[-2])
            k_new = self.key_codec.quantize(key_states, layer_idx=self.layer_idx)
            v_new = self.val_codec.quantize(value_states, layer_idx=self.layer_idx)

            full_k_blk = k_new if self.k_block is None else self.k_block.concat(k_new)
            full_v_blk = v_new if self.v_block is None else self.v_block.concat(v_new)

            k_full = self.key_codec.dequantize(full_k_blk, layer_idx=self.layer_idx)
            v_full = self.val_codec.dequantize(full_v_blk, layer_idx=self.layer_idx)

            keep = max(1, self.sliding_window - 1)
            if not self.record_past and full_k_blk.seq_len > keep:
                self.k_block = full_k_blk.tail(keep)
                self.v_block = full_v_blk.tail(keep)
            else:
                self.k_block = full_k_blk
                self.v_block = full_v_blk
            return k_full, v_full

    class TurboQuantDynamicCache(DynamicCache):
        """Drop-in Gemma-4 / HF DynamicCache using Google Research TurboQuant KV compression."""

        def __init__(
            self,
            config: Any = None,
            *,
            key_bits: int = 3,
            value_bits: int = 3,
            seed: int = 2026,
            use_triton: bool = True,
        ) -> None:
            self.turboquant_key_bits = int(key_bits)
            self.turboquant_value_bits = int(value_bits)
            self.turboquant_seed = int(seed)
            self.turboquant_use_triton = bool(use_triton)
            self._key_codec = TurboQuantCodec(bits=key_bits, use_qjl=True, seed=seed, use_triton=use_triton)
            self._val_codec = TurboQuantCodec(bits=value_bits, use_qjl=False, seed=seed + 10007, use_triton=use_triton)
            super().__init__(config=config)
            # Replace pre-created DynamicLayer / DynamicSlidingWindowLayer with TurboQuant variants.
            # Preserve LinearAttentionLayer / DummyLayer (48 Qwen3.8 Linear Gated-DeltaNet layers) untouched!
            replaced = []
            for idx, layer in enumerate(self.layers):
                if isinstance(layer, DynamicSlidingWindowLayer):
                    replaced.append(
                        TurboQuantSlidingWindowLayer(
                            sliding_window=layer.sliding_window,
                            layer_idx=idx,
                            key_codec=self._key_codec,
                            val_codec=self._val_codec,
                        )
                    )
                elif type(layer) is DynamicLayer:
                    replaced.append(
                        TurboQuantDynamicLayer(
                            layer_idx=idx,
                            key_codec=self._key_codec,
                            val_codec=self._val_codec,
                        )
                    )
                else:
                    replaced.append(layer)
            self.layers = replaced
            if getattr(self, "layer_class_to_replicate", None) is not None:
                self.layer_class_to_replicate = lambda: TurboQuantDynamicLayer(
                    layer_idx=len(self.layers),
                    key_codec=self._key_codec,
                    val_codec=self._val_codec,
                )

        def append_new_layers(self, layer_idx: int) -> None:
            while len(self.layers) <= layer_idx:
                idx = len(self.layers)
                self.layers.append(
                    TurboQuantDynamicLayer(
                        layer_idx=idx,
                        key_codec=self._key_codec,
                        val_codec=self._val_codec,
                    )
                )

        def memory_stats(self) -> dict[str, Any]:
            comp_bytes = 0
            bf16_bytes = 0
            active_layers = 0
            for layer in self.layers:
                kb = getattr(layer, "k_block", None)
                vb = getattr(layer, "v_block", None)
                if kb is not None and vb is not None:
                    active_layers += 1
                    comp_bytes += kb.nbytes() + vb.nbytes()
                    bf16_bytes += kb.bf16_equivalent_bytes() + vb.bf16_equivalent_bytes()
            # Include isolated Pass-1 Core cache if attached by VME-1.0
            p1_cache = getattr(self, "_vme_pass1_core_cache", None)
            if p1_cache is not None and hasattr(p1_cache, "memory_stats"):
                p1 = p1_cache.memory_stats()
                comp_bytes += int(p1["compressed_bytes"])
                bf16_bytes += int(p1["bf16_equivalent_bytes"])
            ratio = round(bf16_bytes / max(1, comp_bytes), 3) if comp_bytes > 0 else 0.0
            return {
                "active_layers": active_layers,
                "key_bits": self.turboquant_key_bits,
                "value_bits": self.turboquant_value_bits,
                "compressed_bytes": comp_bytes,
                "compressed_mb": round(comp_bytes / (1024**2), 3),
                "bf16_equivalent_bytes": bf16_bytes,
                "bf16_equivalent_mb": round(bf16_bytes / (1024**2), 3),
                "compression_ratio": ratio,
            }
else:  # pragma: no cover

    class _StandaloneTurboQuantLayer:
        def __init__(self, *, layer_idx: int, key_codec: TurboQuantCodec, val_codec: TurboQuantCodec) -> None:
            self.layer_idx = layer_idx
            self.key_codec = key_codec
            self.val_codec = val_codec
            self.k_block: TurboQuantBlock | None = None
            self.v_block: TurboQuantBlock | None = None

        def get_seq_length(self) -> int:
            return 0 if self.k_block is None else self.k_block.seq_len

        def update(
            self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any
        ) -> tuple[torch.Tensor, torch.Tensor]:
            k_new = self.key_codec.quantize(key_states, layer_idx=self.layer_idx)
            v_new = self.val_codec.quantize(value_states, layer_idx=self.layer_idx)
            self.k_block = k_new if self.k_block is None else self.k_block.concat(k_new)
            self.v_block = v_new if self.v_block is None else self.v_block.concat(v_new)
            return (
                self.key_codec.dequantize(self.k_block, layer_idx=self.layer_idx),
                self.val_codec.dequantize(self.v_block, layer_idx=self.layer_idx),
            )

    class TurboQuantDynamicCache:  # type: ignore[no-redef]
        """Standalone TurboQuant KV cache when transformers>=5.x DynamicLayer is unavailable."""

        def __init__(
            self,
            config: Any = None,
            *,
            key_bits: int = 3,
            value_bits: int = 3,
            seed: int = 2026,
            use_triton: bool = True,
        ) -> None:
            self.turboquant_key_bits = int(key_bits)
            self.turboquant_value_bits = int(value_bits)
            self.turboquant_seed = int(seed)
            self.turboquant_use_triton = bool(use_triton)
            self._key_codec = TurboQuantCodec(bits=key_bits, use_qjl=True, seed=seed, use_triton=use_triton)
            self._val_codec = TurboQuantCodec(bits=value_bits, use_qjl=False, seed=seed + 10007, use_triton=use_triton)
            self.layers: list[_StandaloneTurboQuantLayer] = []

        def _ensure_layer(self, layer_idx: int) -> _StandaloneTurboQuantLayer:
            while len(self.layers) <= layer_idx:
                idx = len(self.layers)
                self.layers.append(
                    _StandaloneTurboQuantLayer(
                        layer_idx=idx,
                        key_codec=self._key_codec,
                        val_codec=self._val_codec,
                    )
                )
            return self.layers[layer_idx]

        def update(
            self,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            layer_idx: int,
            cache_kwargs: dict[str, Any] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return self._ensure_layer(layer_idx).update(key_states, value_states)

        def get_seq_length(self, layer_idx: int = 0) -> int:
            if layer_idx >= len(self.layers):
                return 0
            return self.layers[layer_idx].get_seq_length()

        def memory_stats(self) -> dict[str, Any]:
            comp_bytes = 0
            bf16_bytes = 0
            active_layers = 0
            for layer in self.layers:
                if layer.k_block is not None and layer.v_block is not None:
                    active_layers += 1
                    comp_bytes += layer.k_block.nbytes() + layer.v_block.nbytes()
                    bf16_bytes += layer.k_block.bf16_equivalent_bytes() + layer.v_block.bf16_equivalent_bytes()
            p1_cache = getattr(self, "_vme_pass1_core_cache", None)
            if p1_cache is not None and hasattr(p1_cache, "memory_stats"):
                p1 = p1_cache.memory_stats()
                comp_bytes += int(p1["compressed_bytes"])
                bf16_bytes += int(p1["bf16_equivalent_bytes"])
            ratio = round(bf16_bytes / max(1, comp_bytes), 3) if comp_bytes > 0 else 0.0
            return {
                "active_layers": active_layers,
                "key_bits": self.turboquant_key_bits,
                "value_bits": self.turboquant_value_bits,
                "compressed_bytes": comp_bytes,
                "compressed_mb": round(comp_bytes / (1024**2), 3),
                "bf16_equivalent_bytes": bf16_bytes,
                "bf16_equivalent_mb": round(bf16_bytes / (1024**2), 3),
                "compression_ratio": ratio,
            }
