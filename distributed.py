from __future__ import annotations

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


def init_distributed() -> tuple[int, int, int]:
    """初始化 NCCL 分布式环境（兼容单卡直接运行与 torchrun 多卡运行）。

    Returns:
        (rank, world_size, local_rank)
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1 and not dist.is_initialized():
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")

    return rank, world_size, local_rank

def destroy_distributed() -> None:
    """释放分布式通信组。"""
    if dist.is_initialized():
        dist.destroy_process_group()

def get_tp_rank() -> int:
    """获取当前进程的 TP rank（未初始化时返回 0）。"""
    if dist.is_initialized():
        return dist.get_rank()
    return 0

def get_tp_world_size() -> int:
    """获取 TP 总卡数（未初始化时返回 1）。"""
    if dist.is_initialized():
        return dist.get_world_size()
    return 1


def tensor_model_parallel_all_reduce(x: torch.Tensor) -> torch.Tensor:
    """对输入张量做原地 AllReduce(SUM) 并返回（单卡直接原样返回）。"""
    if not x.is_contiguous():
        x = x.contiguous()
    if get_tp_world_size() == 1:
        return x
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x


class ColumnParallelLinear(nn.Module):
    """Megatron-LM 列并行线性层：按输出维度（weight 的 dim=0）切分。"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        gather_output: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.gather_output = gather_output

        self.tp_size = get_tp_world_size()
        assert self.out_features % self.tp_size == 0
        self.out_features_per_partition = self.out_features // self.tp_size

        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(
            torch.empty(
                (self.out_features_per_partition, self.in_features),
                **factory_kwargs,
            )
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(self.out_features_per_partition, **factory_kwargs)
            )
        else:
            self.register_parameter("bias", None)


    @torch.no_grad()
    def load_full_weight(
        self,
        full_weight: torch.Tensor,
        full_bias: torch.Tensor | None = None,
    ) -> None:
        """从完整权重 (out_features, in_features) 中切出当前 rank 的分片并加载。"""
        self.rank = get_tp_rank()
        o_start = self.out_features_per_partition * self.rank
        o_end = o_start + self.out_features_per_partition
        self.weight.copy_(
            full_weight[o_start:o_end].to(device=self.weight.device, dtype=self.weight.dtype)
        )
        if full_bias is not None and self.bias is not None:
            self.bias.copy_(
                full_bias[o_start:o_end].to(device=self.bias.device, dtype=self.bias.dtype)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if self.gather_output and self.tp_size > 1:
            gathered = [torch.empty_like(out) for _ in range(self.tp_size)]
            dist.all_gather(gathered, out.contiguous())
            out = torch.cat(gathered, dim=-1)
        return out


class RowParallelLinear(nn.Module):
    """Megatron-LM 行并行线性层：按输入维度（weight 的 dim=1）切分，前向末尾 AllReduce(SUM)。"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        input_is_parallel: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.input_is_parallel = input_is_parallel
        self.tp_rank = get_tp_rank()

        self.tp_size = get_tp_world_size()
        assert in_features % self.tp_size == 0
        self.in_features_per_partition = in_features // self.tp_size

        self.weight = nn.Parameter(
            torch.empty((self.out_features, self.in_features_per_partition), device=device, dtype=dtype)
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(self.out_features, device=device, dtype=dtype)
            )
        else:
            self.register_parameter("bias", None)

    @torch.no_grad()
    def load_full_weight(
        self,
        full_weight: torch.Tensor,
        full_bias: torch.Tensor | None = None,
    ) -> None:
        """从完整权重 (out_features, in_features) 中切出当前 rank 的分片并加载。"""
        i_start = self.tp_rank * self.in_features_per_partition
        i_end = i_start + self.in_features_per_partition
        self.weight.copy_(full_weight[:, i_start:i_end].to(device=self.weight.device, dtype=self.weight.dtype))
        if self.bias is not None and full_bias is not None:
            self.bias.copy_(full_bias.to(device=self.bias.device, dtype=self.bias.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.input_is_parallel and self.tp_size > 1:
            i_start = self.tp_rank * self.in_features_per_partition
            i_end = i_start + self.in_features_per_partition
            x = x[..., i_start:i_end]

        out = F.linear(x, self.weight, bias=None)        
        out = tensor_model_parallel_all_reduce(out)
        if self.bias is not None:
            out = out + self.bias
        
        return out



