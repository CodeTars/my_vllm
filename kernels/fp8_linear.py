from __future__ import annotations

import torch
import triton
from triton import language as tl

def quantize_weight_fp8_per_channel(
    weight: torch.Tensor,             # (N, K) bf16/fp16
) -> tuple[torch.Tensor, torch.Tensor]:
    # 返回 (w_fp8_t: (K, N) 列主序 float8_e4m3fn, w_scale: (1, N) float32)
    N, K = weight.shape
    w_scale = (weight.float().abs().amax(dim = -1, keepdim = True) / 448).clamp(min = 1e-8) # (N, 1) float32
    w_fp8 = (weight.to(torch.float32) / w_scale).clamp(-448, 448).to(torch.float8_e4m3fn) # (N, K)

    return w_fp8.contiguous().t(), w_scale.contiguous().t()


@triton.jit
def dynamic_quant_fp8_per_token(
    x_ptr, q_ptr, scale_ptr,
    stride_xm, K,
    BLOCK_K: tl.constexpr
):
    pid_m = tl.program_id(0)

    row_max = 0.0
    for k_start in range(0, K, BLOCK_K):
        offs = k_start + tl.arange(0, BLOCK_K) # (BLOCK_K,)
        x = tl.load(x_ptr + stride_xm * pid_m + offs, mask=offs < K, other=0.0).to(tl.float32) # (BLOCK_K,)
        row_max = tl.maximum(row_max, tl.max(tl.abs(x), axis=0)) # (1,)
    scale = tl.maximum(row_max / 448.0, 1e-8) # (1,) float32
    tl.store(scale_ptr + pid_m, scale)

    for k_start in range(0, K, BLOCK_K):
        offs = k_start + tl.arange(0, BLOCK_K) # (BLOCK_K,)
        mask = offs < K
        x = tl.load(x_ptr + stride_xm * pid_m + offs, mask=mask, other=0.0).to(tl.float32) # (BLOCK_K,) bf16/fp16
        q = tl.clamp(x / scale, -448.0, 448.0).to(tl.float8e4nv) # (BLOCK_K,) fp8
        tl.store(q_ptr + K * pid_m + offs, q, mask=mask)


def triton_dynamic_quant_fp8_per_token(
    x: torch.Tensor,                  # (M, K) bf16/fp16
) -> tuple[torch.Tensor, torch.Tensor]:
    # 手写 Triton Fused Kernel！返回 (x_fp8: (M, K) float8_e4m3fn, x_scale: (M, 1) float32)
    M, K = x.shape
    BLOCK_K = 4096

    x_fp8 = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    x_scale = torch.empty((*x.shape[:-1], 1), dtype=torch.float32, device=x.device)

    dynamic_quant_fp8_per_token[(M,)](
        x, x_fp8, x_scale,
        x.stride(0), K,
        BLOCK_K=BLOCK_K,
        num_warps=8
    )

    return x_fp8, x_scale


def fp8_linear(
    x: torch.Tensor,                  # (..., K) bf16/fp16
    w_fp8_t: torch.Tensor,            # (K, N) 列主序 float8_e4m3fn
    w_scale: torch.Tensor,            # (1, N) float32
    bias: torch.Tensor | None = None, # (N,) 可选
) -> torch.Tensor:                    # (..., N) 与 x 同 dtype
    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    x_fp8, x_scale = triton_dynamic_quant_fp8_per_token(x_2d)
    y = torch._scaled_mm(
        x_fp8,
        w_fp8_t,
        scale_a=x_scale,
        scale_b=w_scale,
        bias=bias,
        out_dtype=x.dtype,
        use_fast_accum=True,
    )
    return y.reshape(*x.shape[:-1], w_fp8_t.shape[-1])


class FP8Linear:
    """生产级 Row-wise 动态 FP8 线性层（与 W4A16Linear 接口完全一致）。"""

    def __init__(
        self,
        w_fp8_t: torch.Tensor,
        w_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ):
        self.w_fp8_t = w_fp8_t
        self.w_scale = w_scale
        self.bias = bias

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> FP8Linear:
        w_fp8_t, w_scale = quantize_weight_fp8_per_channel(weight)
        return cls(w_fp8_t, w_scale, bias)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return fp8_linear(x, self.w_fp8_t, self.w_scale, self.bias)

    def to(self, device=None, dtype=None) -> FP8Linear:
        if device is not None:
            # 保持 (K, N) 列主序布局，避免 .to(device) 将其转为行主序
            self.w_fp8_t = self.w_fp8_t.t().contiguous().to(device=device).t()
            self.w_scale = self.w_scale.to(device=device)
        if self.bias is not None:
            kwargs = {}
            if device is not None:
                kwargs["device"] = device
            if dtype is not None:
                kwargs["dtype"] = dtype
            if kwargs:
                self.bias = self.bias.to(**kwargs)
        return self

