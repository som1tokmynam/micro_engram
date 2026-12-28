"""The checkpoint's two weight formats, and the frozen MXFP4 expert matmul.

Trunk  `fp8_e4m3` weights with one power-of-two scale per 1x32 block (`qscale_weight`, E8M0
       uint8 or fp32). That is MXFP8: upcasting to bf16 is exact (e4m3 has 3 mantissa bits,
       the scale only moves the exponent), so the trunk is loaded as plain bf16.
MXFP4  routed experts: `weight` uint8 [rows, cols/2] (element 2i in the low nibble, 2i+1 in the
       high one) and `weight_scale` uint8 [rows, cols/32] (E8M0 exponent per 32 elements).
       The model was trained with MXFP4 fake quantization, so these values ARE the weights.
       They stay packed in memory (~0.53 byte per weight) and are unpacked per use.
"""
import torch

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_TABLES: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _e2m1_table(device, dtype=torch.float32) -> torch.Tensor:
    key = (torch.device(device), dtype)
    if key not in _TABLES:
        _TABLES[key] = torch.tensor(E2M1, dtype=dtype, device=device)
    return _TABLES[key]


def e8m0_to_float(scale: torch.Tensor) -> torch.Tensor:
    """E8M0 biased exponents (uint8) -> fp32 powers of two (255 = NaN is not expected)."""
    return (scale.to(torch.int32) << 23).view(torch.float32)


def dequant_fp8_block(weight: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    """fp8 weight [out, in] and its block scale [out/bo, in/bi] (E8M0 uint8 or fp32) -> bf16."""
    s = e8m0_to_float(qscale) if qscale.dtype == torch.uint8 else qscale.float()
    if s.numel() == 1:
        return (weight.float() * s.reshape(())).to(torch.bfloat16)
    m, n = s.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    if (m * bm, n * bn) != tuple(weight.shape):
        raise ValueError(f"fp8 weight {tuple(weight.shape)} does not split into scale blocks {tuple(s.shape)}")
    w = weight.float().view(m, bm, n, bn) * s.view(m, 1, n, 1)
    return w.reshape(weight.shape).to(torch.bfloat16)


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """packed uint8 [..., rows, cols/2] + E8M0 scale uint8 [..., rows, cols/32] -> [..., rows, cols]."""
    *lead, rows, half = packed.shape
    cols = half * 2
    if tuple(scale.shape) != (*lead, rows, cols // 32):
        raise ValueError(f"MXFP4 scale {tuple(scale.shape)} does not match packed {tuple(packed.shape)}")
    table = _e2m1_table(packed.device)
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(*lead, rows, cols // 32, 32)
    vals = table[codes.long()] * e8m0_to_float(scale).unsqueeze(-1)
    return vals.reshape(*lead, rows, cols).to(dtype)


def quant_mxfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round a float matrix to MXFP4 (test fixtures only: the real experts are never requantized).

    OCP MX scale: 2^(floor(log2(amax)) - 2) so the block max lands in E2M1's top binade; values
    round to the nearest E2M1 code.
    """
    rows, cols = w.shape[-2:]
    blocks = w.float().reshape(*w.shape[:-1], cols // 32, 32)
    amax = blocks.abs().amax(-1).clamp_min(2.0 ** -126)
    exp = torch.floor(torch.log2(amax)) - 2
    e8m0 = (exp + 127).clamp(1, 254).to(torch.uint8)
    scaled = blocks / e8m0_to_float(e8m0).unsqueeze(-1)
    table = _e2m1_table(w.device)
    codes = (scaled.unsqueeze(-1) - table).abs().argmin(-1).to(torch.uint8)
    codes = codes.reshape(*w.shape[:-1], cols)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    return packed.contiguous(), e8m0.contiguous()


class FrozenMXFP4Linear(torch.autograd.Function):
    """y = x @ W.T for a frozen MXFP4 weight. W is unpacked in the forward and again in the
    backward (never saved), and only the input gets a gradient."""

    @staticmethod
    def forward(ctx, x, packed, scale):
        ctx.save_for_backward(packed, scale)
        w = dequant_mxfp4(packed, scale, x.dtype)
        return x @ w.t()

    @staticmethod
    def backward(ctx, grad):
        packed, scale = ctx.saved_tensors
        w = dequant_mxfp4(packed, scale, grad.dtype)
        return grad @ w, None, None


def mxfp4_linear(x, packed, scale):
    return FrozenMXFP4Linear.apply(x, packed, scale)


E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def requant_mxfp4(values: torch.Tensor, scale: torch.Tensor, rounding: str = "nearest", generator=None):
    """Float values [..., rows, cols] back to packed MXFP4 with the GIVEN E8M0 block scales [..., rows, cols/32]
    (the expert's original scales: a weight whose LoRA update is zero comes back as its original value).
    rounding: "nearest" (ties to the even code, as OCP MX) or "stochastic" (up with probability
    (|v| - lo) / (hi - lo): unbiased). Magnitudes beyond 6 x scale clamp to 6."""
    *lead, rows, cols = values.shape
    s = e8m0_to_float(scale).unsqueeze(-1)
    v = values.float().reshape(*lead, rows, cols // 32, 32) / s
    mag = torch.tensor(E2M1_MAG, dtype=torch.float32, device=v.device)
    a = v.abs().clamp(max=6.0)
    lo = (torch.searchsorted(mag, a.contiguous(), right=True) - 1).clamp(0, 7)
    hi = (lo + 1).clamp(max=7)
    m_lo, m_hi = mag[lo], mag[hi]
    if rounding == "nearest":
        d_lo, d_hi = a - m_lo, m_hi - a
        up = (d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0) & (hi != lo))
    elif rounding == "stochastic":
        span = (m_hi - m_lo).clamp_min(1e-30)
        p = torch.where(hi == lo, torch.zeros_like(a), (a - m_lo) / span)
        u = torch.rand(a.shape, generator=generator, device=a.device) if generator is not None else torch.rand_like(a)
        up = u < p
    else:
        raise ValueError(f"rounding must be nearest or stochastic, not {rounding!r}")
    code = torch.where(up, hi, lo)
    code = code | ((v < 0).to(code.dtype) << 3)
    code = code.reshape(*lead, rows, cols).to(torch.uint8)
    return (code[..., 0::2] | (code[..., 1::2] << 4)).contiguous()


def add_and_requant_mxfp4(packed, scale, delta):
    """MXFP4(W + delta) on W's own block scales, nearest, ties to the even code: the codes requant_mxfp4 (and
    merge_lora.py --expert-rounding nearest) gives, without its int64 searchsorted passes (it runs over every
    expert after every optimizer step). packed [..., rows, cols/2], delta fp32 [..., rows, cols].
    Returns (packed, number of values that differ from W)."""
    *lead, rows, half = packed.shape
    old = torch.stack((packed & 0x0F, packed >> 4), dim=-1)                       # [..., rows, half, 2]
    s = e8m0_to_float(scale).repeat_interleave(16, dim=-1).unsqueeze(-1)          # [..., rows, half, 1]
    v = _e2m1_table(packed.device)[old.int()].mul_(s).add_(delta.reshape(old.shape)).div_(s)
    neg = v < 0
    a = v.abs_().clamp_(max=6.0)
    # E2M1's steps are 0.5 / 1 / 2 below 2 / 4 / 6; torch.round is half-to-even, and even codes are even multiples
    code = torch.where(a < 2, torch.round(a * 2), torch.where(a < 4, torch.round(a) + 2, torch.round(a / 2) + 4))
    code = code.to(torch.uint8) | (neg.to(torch.uint8) << 3)
    changed = ((code != old) & (((code | old) & 7) != 0)).sum()                   # -0 and 0 are the same value
    return code[..., 0] | (code[..., 1] << 4), changed
