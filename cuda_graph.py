from __future__ import annotations

import torch
from .kv_cache import PagedKVCache
from .qwen2 import Qwen2ForCausalLM

class DecodeCUDAGraphRunner:
    def __init__(
        self,
        model: Qwen2ForCausalLM,
        kv_cache: PagedKVCache,
        capture_sizes: list[int] | None = None, # 默认 [1, 2, 4, 8]
    ) -> None:
        self.model = model
        self.kv_cache = kv_cache
        self.capture_sizes = sorted(capture_sizes or [1, 2, 4, 8])
        self._entries: dict[int, dict] = {}
    
    def match_size(self, batch_size: int) -> int | None:
        """返回 >= batch_size 的最小捕获档位；超过最大档位返回 None。"""
        for bs in self.capture_sizes:
            if bs >= batch_size:
                return bs

    def capture(self) -> None:
        """为每个档位分配固定静态 Buffer、Warmup 并捕获 CUDA Graph（共享 graph_pool）。"""
        self._graph_pool = torch.cuda.graph_pool_handle()
        device = self.kv_cache.device

        for bs in sorted(self.capture_sizes, reverse=True):
            # 1. 分配该档位的固定输入 Buffer，并填入安全假数据
            input_ids = torch.randint(0, 1000, [bs], device=device, dtype=torch.int64)
            position_ids = torch.randint(0, 1000, [bs], device=device, dtype=torch.int64)
            slot_mapping = torch.full([bs], -1, device=device, dtype=torch.int64) 
            decode_seq_lens = torch.full([bs], 1, device=device, dtype=torch.int32) 
            block_tables = torch.zeros(bs, self.kv_cache.cfg.max_blocks_per_seq, device=device, dtype=torch.int32)

            # 2. 在私有 Stream 上 Warmup 2~3 次
            #  必须做！让 Triton JIT 编译、cuBLAS workspace 分配全在录图前完成
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device=device))
            with torch.cuda.stream(s):
                with torch.no_grad():
                    for _ in range(3):
                        __ = self.model.forward_decode_only(
                            input_ids,
                            position_ids,
                            self.kv_cache,
                            slot_mapping,
                            block_tables,
                            decode_seq_lens
                        ) # (bs, vocab)
            torch.cuda.current_stream(device=device).wait_stream(s)
            torch.cuda.synchronize(device=device)

            # 3. 正式录图（Capture）
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._graph_pool):
                with torch.no_grad():
                    logits = self.model.forward_decode_only(
                        input_ids,
                        position_ids,
                        self.kv_cache,
                        slot_mapping,
                        block_tables,
                        decode_seq_lens
                    ) # (bs, vocab)
            
            # 4. 存进 self._entries[bs]
            self._entries[bs] = {
                "graph": g,
                "input_ids": input_ids,
                "position_ids": position_ids,
                "slot_mapping": slot_mapping,
                "block_tables": block_tables,
                "decode_seq_lens": decode_seq_lens,
                "logits": logits,
            }

    def replay(
        self,
        input_ids: torch.Tensor,       # (B,) int64
        position_ids: torch.Tensor,    # (B,) int64
        slot_mapping: torch.Tensor,    # (B,) int64
        block_tables: torch.Tensor,    # (B, n_blk) int32 (n_blk <= max_blocks_per_seq)
        decode_seq_lens: torch.Tensor, # (B,) int32
    ) -> torch.Tensor:                 # (B, vocab)
        """原地拷贝到匹配档位的静态 Buffer，replay 后返回 [:B] 视图/拷贝。"""
        B = input_ids.shape[0]
        n_blk = block_tables.shape[1]
        bs_pad = self.match_size(B)
        assert bs_pad is not None

        entry = self._entries[bs_pad]
        entry["input_ids"][:B].copy_(input_ids)
        entry["position_ids"][:B].copy_(position_ids)
        entry["slot_mapping"][:B].copy_(slot_mapping)
        entry["slot_mapping"][B:].fill_(-1)
        entry["block_tables"][:B, :block_tables.shape[1]].copy_(block_tables)
        entry["block_tables"][B:].fill_(0)
        entry["decode_seq_lens"][:B].copy_(decode_seq_lens)
        entry["decode_seq_lens"][B:].fill_(1)
        entry["graph"].replay()

        return entry["logits"][:B]