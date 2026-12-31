"""
V5：Prefix Cache 相关接口骨架（空实现，自己填）。

推荐路径（由易到难）：
  1) 先做 refcount + free + share_prefix（verify 里手动共享）
  2) 再做 allocate_with_prefix（按 token 块哈希命中）
  3) 若存在「未满共享页上继续 append」再补 fork_block / CoW

也可以把这些方法直接并进 BlockManager，本文件仅作接口说明。
"""

from __future__ import annotations

from .block_manager import BlockManager
from .config import MiniVLLMConfig
import math


class PrefixAwareBlockManager(BlockManager):
    """在 BlockManager 上增加引用计数与前缀共享。"""

    def __init__(self, cfg: MiniVLLMConfig):
        super().__init__(cfg)
        # 物理页 → 引用数；与 free_blocks 互斥：在池中则 refcount==0
        self.refcount: list[int] = [0] * cfg.num_blocks
        # (上一块物理页, 本块 token) → 本块物理页；第一块的上一页是 None
        self.prefix_map: dict[tuple[int | None, tuple[int, ...]], int] = {}

    def allocate(self, seq_id, num_tokens) -> list[int]:
        """
        分配新页时：弹出的物理页 refcount 置 1。
        （可先 super().allocate，再对 table 里每页 refcount=1）
        """
        table = super().allocate(seq_id, num_tokens)
        for physical in table:
            self.refcount[physical] = 1
        return table

    def free(self, seq_id) -> None:
        """
        对 table 中每个物理页 refcount -= 1；
        若变为 0：append 回 free_blocks，并从 prefix_map 删除该页（若有）。
        不要无条件把页丢回 free（那是 V1 行为）。
        """
        table = self.tables[seq_id]
        for physical in table:
            self.refcount[physical] -= 1
            if self.refcount[physical] == 0:
                self.free_blocks.append(physical)
                for key in [k for k, page in self.prefix_map.items() if page == physical]:
                    del self.prefix_map[key]

        del self.tables[seq_id]
        del self.num_tokens[seq_id]

    def share_prefix(
        self,
        seq_id: int,
        src_seq_id: int,
        num_shared_blocks: int,
    ) -> None:
        """
        教学用显式共享：把 src 的前 num_shared_blocks 个逻辑块
        复制到 seq_id 的 table 开头，并对这些物理页 refcount += 1。

        调用前：seq_id 可以是「空 table」或尚未 allocate；
        调用后：还需为「非共享后缀」allocate/append 剩余页。

        例：前缀 32 tok、block_size=16 → num_shared_blocks=2。
        """
        table = self.tables[src_seq_id][:num_shared_blocks]
        for physical in table:
            self.refcount[physical] += 1
        self.tables[seq_id] = table
        self.num_tokens[seq_id] = 0 if num_shared_blocks == 0 else self.block_size

    def allocate_with_prefix(
        self,
        seq_id: int,
        token_ids: list[int],
    ) -> tuple[list[int], int]:
        """
        按 block_size 切分 token_ids。键是 (prev_physical, tuple(block_tokens))：
        整块命中则复用并 refcount++，否则分配新页（refcount=1）。
        不足一块的尾巴只分配、不进 map。第一块的 prev_physical 是 None。

        返回 (block_table, num_hit_blocks)。

        注意：map 只记「页号」；KV 数值仍须 Engine write_kv 与首次写入一致
        （verify 里对共享前缀只写一遍，或写相同假值）。
        """
        tokens_len = len(token_ids)
        n = math.ceil(tokens_len / self.block_size)
        block_size = self.block_size

        def block_tokens(i: int) -> tuple[int, ...]:
            return tuple(token_ids[i * block_size : (i + 1) * block_size])

        prev: int | None = None
        num_hit_blocks = 0
        hit_blocks_limit = (len(token_ids) - 1) // block_size
        for i in range(hit_blocks_limit):
            block = block_tokens(i)
            if len(block) != block_size:
                break
            physical = self.prefix_map.get((prev, block))
            if physical is None:
                break
            prev = physical
            num_hit_blocks += 1

        need = n - num_hit_blocks
        if len(self.free_blocks) < need:
            raise ValueError(
                f"Not enough free blocks to allocate {tokens_len} tokens for sequence {seq_id}"
            )

        table: list[int] = []
        prev = None
        for i in range(num_hit_blocks):
            physical = self.prefix_map[(prev, block_tokens(i))]
            table.append(physical)
            self.refcount[physical] += 1
            prev = physical

        for i in range(num_hit_blocks, n):
            physical = self.free_blocks.pop()
            table.append(physical)
            self.refcount[physical] = 1
            prev = physical

        if tokens_len % self.block_size == 0:
            self.num_tokens[seq_id] = 0 if tokens_len == 0 else self.block_size
        else:
            self.num_tokens[seq_id] = tokens_len % self.block_size
        self.tables[seq_id] = table

        return table, num_hit_blocks

    def commit_prefix_blocks(
        self,
        seq_id: int, 
        token_ids: list[int], 
        num_cached_tokens : int
    ) -> None:
        block_size = self.block_size
        table = self.tables[seq_id]
        n = num_cached_tokens // block_size

        def block_tokens(i: int) -> tuple[int, ...]:
            return tuple(token_ids[i * block_size : (i + 1) * block_size])

        prev: int | None = None
        for i in range(n):
            block = block_tokens(i)
            if len(block) != block_size:
                break
            key = (prev, block)
            if key in self.prefix_map:
                physical = self.prefix_map[key]
                if physical == table[i]:
                    prev = table[i]
                    continue
                self.refcount[physical] += 1
                self.refcount[table[i]] -= 1
                if self.refcount[table[i]] == 0:
                    self.free_blocks.append(table[i])
                table[i] = physical
            else:
                self.prefix_map[key] = table[i]
            prev = table[i]
        
        return None


    def can_allocate_with_prefix(self, token_ids: list[int]) -> bool:
        tokens_len = len(token_ids)
        block_size = self.block_size
        n = (tokens_len + block_size - 1) // block_size

        def block_tokens(i: int) -> tuple[int, ...]:
            return tuple(token_ids[i * block_size : (i + 1) * block_size])

        prev: int | None = None
        num_hit_blocks = 0
        hit_blocks_limit = (tokens_len - 1) // block_size
        for i in range(hit_blocks_limit):
            block = block_tokens(i)
            if len(block) != block_size:
                break
            physical = self.prefix_map.get((prev, block))
            if physical is None:
                break
            prev = physical
            num_hit_blocks += 1

        need = n - num_hit_blocks

        return need <= len(self.free_blocks)

    
    def append(self, seq_id, num_tokens=1) -> None:
        if len(self.tables[seq_id]) == 0:
            self.allocate(seq_id, num_tokens)
            return

        if self.num_tokens[seq_id] + num_tokens <= self.block_size:
            self.num_tokens[seq_id] = self.num_tokens[seq_id] + num_tokens
        else:   # self.num_tokens[seq_id] + num_tokens > self.block_size
            num_tokens -= (self.block_size - self.num_tokens[seq_id])
            assert num_tokens > 0
            n = math.ceil(num_tokens / self.block_size)
            if (len(self.free_blocks) < n):
                raise ValueError(f"Not enough free blocks to allocate {num_tokens} tokens for sequence {seq_id}")
            for _ in range(n):
                physical_block_id = self.free_blocks.pop()
                self.tables[seq_id].append(physical_block_id)
                self.refcount[physical_block_id] = 1
            if num_tokens % self.block_size == 0:
                self.num_tokens[seq_id] = self.block_size
            else:
                self.num_tokens[seq_id] = num_tokens % self.block_size
