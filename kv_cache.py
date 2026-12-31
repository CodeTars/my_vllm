"""
V2：Paged KV Cache 骨架（空实现，自己填）。

物理布局（每层一份）:
  k_pool / v_pool: (num_blocks, block_size, n_head, d_k)

约定:
  - k_new / v_new: (Lq, n_head, d_k)
  - gather 得到的 K / V: (n_head, L, d_k)
  - 先 allocate/append，再 write_kv
  - gather 用 seq_len 反推逻辑长度（建议本类维护 seq_len）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch

from .block_manager import BlockManager
from .config import MiniVLLMConfig
from .prefix_cache import PrefixAwareBlockManager


@dataclass
class PagedAttnMetadata:
    slot_mapping: torch.Tensor                  # (T,)
    prefill_items: list[tuple[int, int, int]]   # 需走 Prefill 分支的 (seq_id, left, right)
    decode_slice: tuple[int, int] | None        # 末尾连续 lq == 1 在 [0, T) 中的切片 (d_start, d_end)
    block_tables: torch.Tensor | None           # (num_decode, max_n_blk) int32
    decode_seq_lens: torch.Tensor | None        # (num_decode,) int32，写入本步 token 后的总 KV 长度


class PagedKVCache:
    def __init__(self, cfg: MiniVLLMConfig, device: torch.device | None = None, dtype = torch.float32):
        self.cfg = cfg
        self.device = device or torch.device("cpu")
        self.dtype = dtype
        self.block_size = cfg.block_size
        self.n_layer = cfg.n_layer
        self.n_kv_head = cfg.n_kv_head
        self.d_k = cfg.d_k

        self.block_manager = PrefixAwareBlockManager(cfg) if cfg.enable_prefix_caching else BlockManager(cfg)

        # 每层一对 pool；(num_blocks, block_size, n_kv_head, d_k)
        pool_shape = (cfg.num_blocks, cfg.block_size, cfg.n_kv_head, cfg.d_k)
        self.k_pools: list[torch.Tensor] = [
            torch.empty(pool_shape, device=self.device, dtype=dtype) for _ in range(cfg.n_layer)
        ]
        self.v_pools: list[torch.Tensor] = [
            torch.empty(pool_shape, device=self.device, dtype=dtype) for _ in range(cfg.n_layer)
        ]

        # seq_id, layer -> 已写入的逻辑 token 数
        self.layer_seq_len: dict[tuple[int, int], int] = {}
        self.allocated_seq: set[int] = set()

    # ------------------------------------------------------------------
    # 页表：转调 BlockManager，并维护 seq_len
    # ------------------------------------------------------------------

    def allocate(self, seq_id: int, num_tokens: int) -> list[int]:
        """新序列：申请够放 num_tokens 的页；seq_len 先记 0，真正长度在 write 后增加。"""
        if not self.block_manager.can_allocate(num_tokens):
            raise ValueError("Not enough space to allocate")
        if seq_id in self.allocated_seq:
            raise ValueError(f"seq {seq_id} already allocated")
        table = self.block_manager.allocate(seq_id, num_tokens)
        for layer in range(self.n_layer):
            self.layer_seq_len[(seq_id, layer)] = 0
        self.allocated_seq.add(seq_id)
        return table

    # def append(self, seq_id: int, num_tokens: int = 1) -> None:
    #     """Decode / 续写：保证 table 能再放下 num_tokens（通常为 1）。"""
    #     if seq_id not in self.allocated_seq:
    #         raise KeyError(f"seq {seq_id} not allocated")
    #     self.block_manager.append(seq_id, num_tokens)

    def free(self, seq_id: int) -> None:
        """归还页；清 seq_len。"""
        self.block_manager.free(seq_id)
        for layer in range(self.n_layer):
            del self.layer_seq_len[(seq_id, layer)]
        self.allocated_seq.remove(seq_id)

    # def get_block_table(self, seq_id: int) -> list[int]:
    #     return self.block_manager.get_block_table(seq_id)


    # ------------------------------------------------------------------
    # 读写 KV
    # ------------------------------------------------------------------

    def write_kv(
        self,
        seq_id: int,
        layer: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> None:
        """
        把本步的 K/V 写入物理页。
        注意: 调用前必须已 allocate/append，使 table 覆盖 [pos0, pos0+Lq)。
        k_new: (1, h_kv, Lq, d_k)
        v_new: (1, h_kv, Lq, d_k)
        """
        Lq = k_new.shape[2]
        start = self.layer_seq_len[(seq_id, layer)]
        allocated_len = self.block_manager.seq_len(seq_id)
        if start + Lq > allocated_len:
            self.block_manager.append(seq_id, start + Lq - allocated_len)

        table = self.block_manager.get_block_table(seq_id)
        slots = [table[t // self.block_size] * self.block_size + (t % self.block_size) for t in range(start, start + Lq)]
        idx = torch.tensor(slots, device=self.device, dtype=torch.long)
        k_flat = self.k_pools[layer].view(-1, self.n_kv_head, self.d_k)
        v_flat = self.v_pools[layer].view(-1, self.n_kv_head, self.d_k)
        k_flat[idx] = k_new[0].transpose(0, 1)  # (Lq, h_kv, d_k)
        v_flat[idx] = v_new[0].transpose(0, 1)

        self.layer_seq_len[(seq_id, layer)] += Lq


    def prepare_slot_mapping(
        self,
        seq_lens: list[tuple[int, int]]
    ) -> torch.Tensor:

        slot_mapping = []
        for seq_id, lq in seq_lens:
            start = self.layer_seq_len[(seq_id, 0)]
            allocated_len = self.block_manager.seq_len(seq_id)
            if start + lq > allocated_len:
                self.block_manager.append(seq_id, start + lq - allocated_len)

            table = self.block_manager.get_block_table(seq_id)
            slot_mapping += [table[t // self.cfg.block_size] * self.cfg.block_size + (t % self.cfg.block_size) for t in range(start, start + lq)]
        
        return torch.tensor(slot_mapping, device=self.device, dtype=torch.int64)
    
    def prepare_attn_metadata(
        self,
        seq_lens: list[tuple[int, int]]
    ) -> PagedAttnMetadata:
        slot_mapping = self.prepare_slot_mapping(seq_lens)

        # 从后往前切出末尾连续的 lq == 1 序列作为 Decode，保证 slice 连续且不惧 Prefill 夹 1-token chunk
        split = len(seq_lens)
        while split > 0 and seq_lens[split - 1][1] == 1:
            split -= 1

        prefill_items: list[tuple[int, int, int]] = []
        left = 0
        for seq_id, lq in seq_lens[:split]:
            right = left + lq
            prefill_items.append((seq_id, left, right))
            left = right

        decode_part = seq_lens[split:]
        if not decode_part:
            return PagedAttnMetadata(
                slot_mapping=slot_mapping,
                prefill_items=prefill_items,
                decode_slice=None,
                block_tables=None,
                decode_seq_lens=None,
            )

        sl_list: list[int] = []
        tables: list[list[int]] = []
        max_n_blk = 0
        for seq_id, _ in decode_part:
            sl_list.append(self.layer_seq_len[(seq_id, 0)] + 1)
            table = self.block_manager.get_block_table(seq_id)
            tables.append(table)
            if len(table) > max_n_blk:
                max_n_blk = len(table)

        bt_rows = [t + [-1] * (max_n_blk - len(t)) for t in tables]
        block_tables = torch.tensor(bt_rows, device=self.device, dtype=torch.int32)
        decode_seq_lens = torch.tensor(sl_list, device=self.device, dtype=torch.int32)

        return PagedAttnMetadata(
            slot_mapping=slot_mapping,
            prefill_items=prefill_items,
            decode_slice=(left, left + len(decode_part)),
            block_tables=block_tables,
            decode_seq_lens=decode_seq_lens,
        )


    def advance_seq_len(
        self,
        layer: int,
        seq_lens: list[tuple[int, int]]
    ) -> None:
        for seq_id, lq in seq_lens:
            self.layer_seq_len[(seq_id, layer)] += lq

    def gather_kv(
        self,
        seq_id: int,
        layer: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        按 block_table 拼出逻辑上连续的 K/V。

        返回:
          K, V: (n_head, L, d_k)，L = seq_len[seq_id]
        """
        Lk = self.layer_seq_len[(seq_id, layer)]
        if Lk == 0:
            empty = torch.empty(1, self.n_kv_head, 0, self.d_k, device=self.device, dtype=self.dtype)
            return empty, empty.clone()
        table = self.block_manager.get_block_table(seq_id)
        n_used = (Lk + self.block_size - 1) // self.block_size
        idx = torch.tensor(table[:n_used], device=self.device, dtype=torch.long)
        # (n_used, block_size, n_kv_head, d_k) -> (n_used*block_size, n_kv_head, d_k) -> 截掉尾页空槽
        K = self.k_pools[layer][idx].reshape(-1, self.n_kv_head, self.d_k)[:Lk]
        V = self.v_pools[layer][idx].reshape(-1, self.n_kv_head, self.d_k)[:Lk]
        # (Lk, n_kv_head, d_k) -> (1, n_kv_head, Lk, d_k)
        return K.transpose(0, 1).unsqueeze(0), V.transpose(0, 1).unsqueeze(0)

    def allocate_with_prefix(
        self,
        seq_id: int,
        token_ids: list[int]
    ) -> int:
        """新序列：申请够放 num_tokens 的页；seq_len 先记 0，真正长度在 write 后增加。"""
        if not self.block_manager.can_allocate_with_prefix(token_ids):
            raise ValueError("Not enough space to allocate")
        if seq_id in self.allocated_seq:
            raise ValueError(f"seq {seq_id} already allocated")
            
        _, num_hit_blocks = self.block_manager.allocate_with_prefix(seq_id, token_ids)
        self.allocated_seq.add(seq_id)
        num_hit_tokens = self.block_size * num_hit_blocks
        for layer in range(self.n_layer):
            self.layer_seq_len[(seq_id, layer)] = num_hit_tokens
        return num_hit_tokens

    def can_allocate_prompt(self, token_ids: list[int]) -> bool:
        if self.cfg.enable_prefix_caching:
            return self.block_manager.can_allocate_with_prefix(token_ids)
        return self.block_manager.can_allocate(len(token_ids))

    def allocate_prompt(self, seq_id: int, token_ids: list[int]) -> int:
        if self.cfg.enable_prefix_caching:
            return self.allocate_with_prefix(seq_id, token_ids)
        self.allocate(seq_id, len(token_ids))
        return 0

    def commit_prefix_blocks(
        self,
        seq_id: int,
        token_ids: list[int],
        num_cached_tokens : int
    ) -> None:
        if not self.cfg.enable_prefix_caching:
            return
        self.block_manager.commit_prefix_blocks(seq_id, token_ids, num_cached_tokens)

