"""
V4：连续批调度 + chunked prefill 预算。

每步 schedule()：
  1. 回收 FINISHED → cache.free
  2. 拉 waiting（allocate 仍按整段 prompt 长度）
  3. 预算先给 decode（各 1），剩余给 prefill 切块（教学：优先一条长提示）
"""

from __future__ import annotations

from dataclasses import dataclass

from triton.profiler import activate

from .config import MiniVLLMConfig
from .kv_cache import PagedKVCache
from .sequence import SeqStatus, Sequence


@dataclass
class ScheduleOutput:
    prefill_seqs: list[tuple[Sequence, int]]  # (seq, 本步 prefill 的 token 数)
    decode_seqs: list[Sequence]


class Scheduler:
    def __init__(self, cfg: MiniVLLMConfig, cache: PagedKVCache):
        self.cfg = cfg
        self.cache = cache
        self.waiting: list[Sequence] = []
        self.running: list[Sequence] = []

    def add_request(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def schedule(self, protected_seq_ids: set[int] | None = None) -> ScheduleOutput:
        budget = self.cfg.max_num_batched_tokens

        # 1) 回收 FINISHED
        still_running: list[Sequence] = []
        for seq in self.running:
            if (seq.status == SeqStatus.FINISHED or seq.is_finished) and (protected_seq_ids is None or seq.seq_id not in protected_seq_ids):
                self.cache.free(seq.seq_id)
            else:
                still_running.append(seq)
        self.running = still_running

        # 2) 从 waiting 拉人
        while self.waiting and len(self.running) < self.cfg.max_seqs:
            seq = self.waiting[0]
            if not self.cache.can_allocate_prompt(seq.prompt_token_ids):
                break
            self.waiting.pop(0)
            num_hit_tokens = self.cache.allocate_prompt(seq.seq_id, seq.prompt_token_ids)
            seq.status = SeqStatus.RUNNING
            seq.num_cached_tokens = num_hit_tokens
            seq.prefix_hit_tokens = num_hit_tokens
            self.running.append(seq)

        # 3) 先 decode 预算
        active = [s for s in self.running if s.status != SeqStatus.FINISHED and not s.is_finished]
        decode = [s for s in active if s.prefilling_done]
        decode = decode[:budget]
        budget -= len(decode)

        # 4) 剩余预算按 running 顺序切给未完成 prefill 的序列
        prefill: list[tuple[Sequence, int]] = []
        for s in active:
            if s.prefilling_done or budget <= 0:
                continue
            n = min(s.num_prefill_left, budget)
            if n > 0:
                prefill.append((s, n))
                budget -= n

        return ScheduleOutput(prefill_seqs=prefill, decode_seqs=decode)

    def has_unfinished(self) -> bool:
        """waiting 或 running 里还有未结束的。"""
        if self.waiting:
            return True
        return any(
            seq.status != SeqStatus.FINISHED and not seq.is_finished
            for seq in self.running
        )
