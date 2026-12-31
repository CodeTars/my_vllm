from __future__ import annotations

import torch
import triton
from triton import language as tl


def quantize_pack_w4a16(
    weight: torch.Tensor,   # (N, K)
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # 返回 (qweight: (N, K//8) int32, scales: (N, K//G) 同dtype, zeros: (N, K//G) 同dtype)
    N, K = weight.shape
    assert K % 8 == 0 and K % group_size == 0
    num_groups = K // group_size

    w_g = weight.reshape(N, num_groups, group_size).float() # (N, num_groups, group_size)
    w_max = w_g.amax(dim=-1, keepdim=True) # (N, num_groups, 1)
    w_min = w_g.amin(dim=-1, keepdim=True) # (N, num_groups, 1)

    scales = ((w_max - w_min) / 15.0).clamp(min=1e-8) # (N, num_groups, 1)
    zeros = torch.round(-w_min / scales).clamp(0, 15) # (N, num_groups, 1)

    scales_out = scales.squeeze(-1).to(weight.dtype).contiguous() # (N, num_groups)
    zeros_out = zeros.squeeze(-1).to(weight.dtype).contiguous() # (N, num_groups)

    q = torch.round(w_g / scales_out.unsqueeze(-1).float() + zeros_out.unsqueeze(-1).float())
    q = q.clamp(0, 15).to(torch.int32).reshape(N, K // 8, 8)

    shifts = torch.arange(0, 32, 4, device=weight.device, dtype=torch.int32)
    qweight = (q << shifts).sum(dim=-1, dtype=torch.int32).contiguous()

    return qweight, scales_out, zeros_out


@triton.jit
def w4a16_gemv_kernel(
    x_ptr,
    qw_ptr,
    scales_ptr,
    zeros_ptr,
    bias_ptr,
    out_ptr,
    stride_xm,
    stride_qwn,
    stride_s,
    stride_z,
    N,
    K_PACKED,
    HAS_BIAS: tl.constexpr,
    GROUP_SIZE_PACKED: tl.constexpr,  # group_size // 8 (e.g. 16)
    BLOCK_N: tl.constexpr,
    BLOCK_KP: tl.constexpr,           # 每步连续读取的 int32 数量 (e.g. 64 -> 512 权重)
):
    """
    小 Batch Decode 专用高速 W4A16 GEMV：
    - 100% 连续合并读取 int32（BLOCK_KP=64 -> 256B 对齐 Cache Line）
    - 零 3D 张量、零 tl.trans、循环内零跨线程 tl.sum 规约（仅循环外单次规约）
    - 利用 sum((q_i - z) * x_i) = sum(q_i * x_i) - z * sum(x_i) 减少 8 倍减法指令
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_p = tl.arange(0, BLOCK_KP)

    x_row = x_ptr + pid_m * stride_xm
    qw_base = qw_ptr + offs_n[:, None] * stride_qwn
    s_base = scales_ptr + offs_n[:, None] * stride_s
    z_base = zeros_ptr + offs_n[:, None] * stride_z

    acc = tl.zeros((BLOCK_N, BLOCK_KP), dtype=tl.float32)

    for kp_start in range(0, K_PACKED, BLOCK_KP):
        kp = kp_start + offs_p
        mask_kp = kp < K_PACKED
        mask_2d = mask_n[:, None] & mask_kp[None, :]

        qw = tl.load(qw_base + kp[None, :], mask=mask_2d, other=0)
        g = kp // GROUP_SIZE_PACKED
        s = tl.load(s_base + g[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        z = tl.load(z_base + g[None, :], mask=mask_2d, other=0.0).to(tl.float32)

        sub_acc = tl.zeros((BLOCK_N, BLOCK_KP), dtype=tl.float32)
        x_sum = tl.zeros((BLOCK_KP,), dtype=tl.float32)
        for i in tl.static_range(8):
            xi = tl.load(x_row + kp * 8 + i, mask=mask_kp, other=0.0).to(tl.float32)
            qi = ((qw >> (i * 4)) & 0xF).to(tl.float32)
            sub_acc += qi * xi[None, :]
            x_sum += xi

        acc += (sub_acc - z * x_sum[None, :]) * s

    out = tl.sum(acc, axis=1)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        out += bias

    tl.store(out_ptr + pid_m * N + offs_n, out.to(out_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def w4a16_linear_kernel(
    x_ptr,
    qw_ptr,
    scales_ptr,
    zeros_ptr,
    bias_ptr,
    out_ptr,
    stride_xm,
    stride_qwn,
    stride_s,
    stride_z,
    M,
    N,
    K,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """大 Batch / Prefill 专用 Tensor Core W4A16 GEMM。"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    offs_p = tl.arange(0, BLOCK_K // 8)
    shifts = tl.arange(0, 8) * 4

    mat = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        g = k_start // BLOCK_K
        scale = tl.load(scales_ptr + stride_s * offs_n + g, mask=mask_n, other=0.0).to(tl.float32)
        zero = tl.load(zeros_ptr + stride_z * offs_n + g, mask=mask_n, other=0.0).to(tl.float32)

        offs_k = k_start + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + stride_xm * offs_m[:, None] + offs_k[None, :],
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )

        offs_k_packed = (k_start // 8) + offs_p
        qw_packed = tl.load(
            qw_ptr + stride_qwn * offs_n[:, None] + offs_k_packed[None, :],
            mask=mask_n[:, None],
            other=0,
        )

        qw = (qw_packed[:, :, None] >> shifts[None, None, :]) & 0xF
        w = (scale[:, None, None] * (qw.to(tl.float32) - zero[:, None, None])).to(x.dtype)
        w = tl.reshape(w, (BLOCK_N, BLOCK_K))

        mat = tl.dot(x, tl.trans(w), acc=mat)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        mat = mat + bias[None, :]

    tl.store(
        out_ptr + N * offs_m[:, None] + offs_n[None, :],
        mat.to(out_ptr.dtype.element_ty),
        mask=(offs_m[:, None] < M) & mask_n[None, :],
    )


def triton_w4a16_linear(
    x: torch.Tensor,                  # (..., K) bf16/fp16
    qweight: torch.Tensor,            # (N, K // 8) int32
    scales: torch.Tensor,             # (N, K // group_size)
    zeros: torch.Tensor,              # (N, K // group_size)
    bias: torch.Tensor | None = None, # (N,) 可选
    group_size: int = 128,
) -> torch.Tensor:                    # (..., N)
    orig_shape = x.shape
    K = orig_shape[-1]
    x_2d = x.reshape(-1, K)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]
    N, K_PACKED = qweight.shape
    num_groups = scales.shape[-1]
    assert num_groups * group_size == K and K_PACKED * 8 == K
    assert group_size == triton.next_power_of_2(group_size)

    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    bias_arg = bias if bias is not None else out

    if M <= 4:
        BLOCK_N = 4
        BLOCK_KP = 64
        grid = (triton.cdiv(N, BLOCK_N), M)
        w4a16_gemv_kernel[grid](
            x_2d,
            qweight,
            scales,
            zeros,
            bias_arg,
            out,
            x_2d.stride(0),
            qweight.stride(0),
            scales.stride(0),
            zeros.stride(0),
            N,
            K_PACKED,
            HAS_BIAS=bias is not None,
            GROUP_SIZE_PACKED=group_size // 8,
            BLOCK_N=BLOCK_N,
            BLOCK_KP=BLOCK_KP,
            num_warps=4,
        )
    else:
        BLOCK_M, BLOCK_N = 16, 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        w4a16_linear_kernel[grid](
            x_2d,
            qweight,
            scales,
            zeros,
            bias_arg,
            out,
            x_2d.stride(0),
            qweight.stride(0),
            scales.stride(0),
            zeros.stride(0),
            M,
            N,
            K,
            HAS_BIAS=bias is not None,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=group_size,
            num_warps=4,
        )

    return out.reshape(*orig_shape[:-1], N)


class W4A16Linear:
    def __init__(self, qweight: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, bias: torch.Tensor | None, group_size: int = 128):
        self.qweight: torch.Tensor = qweight
        self.scales: torch.Tensor = scales
        self.zeros: torch.Tensor = zeros
        self.bias: torch.Tensor | None = bias
        self.group_size: int = group_size
    
    @classmethod
    def from_weight(cls, weight: torch.Tensor, bias: torch.Tensor | None = None, group_size: int = 128) -> W4A16Linear:
        qweight, scales, zeros = quantize_pack_w4a16(weight, group_size)
        return cls(qweight, scales, zeros, bias, group_size)
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return triton_w4a16_linear(x, self.qweight, self.scales, self.zeros, self.bias, self.group_size)
        
    def to(self, device=None, dtype=None):
        if device is not None:
            self.qweight = self.qweight.to(device=device)
            self.scales = self.scales.to(device=device)
            self.zeros = self.zeros.to(device=device)
            if self.bias is not None:
                self.bias = self.bias.to(device=device)
        
        if dtype is not None:
            self.scales = self.scales.to(dtype=dtype)
            self.zeros = self.zeros.to(dtype=dtype)
            if self.bias is not None:
                self.bias = self.bias.to(dtype=dtype)
        
        return self