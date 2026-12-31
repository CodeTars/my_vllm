
from .config import MiniVLLMConfig
from math import ceil

class BlockManager:
    def __init__(self, cfg: MiniVLLMConfig):
        self.block_size = cfg.block_size
        self.num_blocks = cfg.num_blocks
        # 空闲物理页号，例如list当栈: [0, 1, 2, ..., num_blocks-1]
        self.free_blocks: list[int] = list(range(self.num_blocks))
        # seq_id -> 该序列的 block_table (逻辑序)
        self.tables: dict[int, list[int]] = {}
        self.num_tokens: dict[int, int] = {} # 只对每条序列最后一页计数
    
    def allocate(self, seq_id, num_tokens) -> list[int]:
        n = ceil(num_tokens / self.block_size)
        if n == 0:
            self.tables[seq_id] = []
            self.num_tokens[seq_id] = 0
            return []
        if (len(self.free_blocks) < n):
            raise ValueError(f"Not enough free blocks to allocate {num_tokens} tokens for sequence {seq_id}")
        self.tables[seq_id] = []
        for _ in range(n):
            physical_block_id = self.free_blocks.pop()
            self.tables[seq_id].append(physical_block_id)
        if num_tokens % self.block_size == 0:
            self.num_tokens[seq_id] = self.block_size
        else:
            self.num_tokens[seq_id] = num_tokens % self.block_size

        return self.tables[seq_id]
    
    def append(self, seq_id, num_tokens = 1) -> None:
        if len(self.tables[seq_id]) == 0:
            self.allocate(seq_id, num_tokens)
            return
        if self.num_tokens[seq_id] + num_tokens <= self.block_size:
            self.num_tokens[seq_id] = self.num_tokens[seq_id] + num_tokens
        else:   # self.num_tokens[seq_id] + num_tokens > self.block_size
            num_tokens -= (self.block_size - self.num_tokens[seq_id])
            n = ceil(num_tokens / self.block_size)
            if (len(self.free_blocks) < n):
                raise ValueError(f"Not enough free blocks to allocate {num_tokens} tokens for sequence {seq_id}")
            table = self.tables[seq_id]
            for _ in range(n):
                physical_block_id = self.free_blocks.pop()
                self.tables[seq_id].append(physical_block_id)
            if num_tokens % self.block_size == 0:
                self.num_tokens[seq_id] = self.block_size
            else:
                self.num_tokens[seq_id] = num_tokens % self.block_size

    def free(self, seq_id) -> None:
        for block_id in self.tables[seq_id]:
            self.free_blocks.append(block_id)
        # 清空该序列的 block_table
        del self.tables[seq_id]
        del self.num_tokens[seq_id]

    def get_block_table(self, seq_id) -> list[int]:
        return self.tables[seq_id]

    def get_free_blocks(self) -> list[int]:
        return self.free_blocks
    
    def can_allocate(self, num_tokens) -> bool:
        return len(self.free_blocks) >= ceil(num_tokens / self.block_size)
    
    def seq_len(self, seq_id) -> int:
        if len(self.tables[seq_id]) == 0:
            return 0
        return (len(self.tables[seq_id]) - 1) * self.block_size + self.num_tokens[seq_id]

    