from __future__ import annotations

from dataclasses import dataclass, field

class SeqStatus:
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Sequence:
    seq_id: int
    prompt_token_ids: list[int]
    output_token_ids: list[int] = field(default_factory=list)
    status: str = SeqStatus.WAITING
    max_new_tokens: int = 16
    num_cached_tokens: int = 0
    eos_token_id: int | None = None
    prefix_hit_tokens: int = 0

    arrival_time: float | None = None
    first_token_time: float | None = None
    finish_time: float | None = None

    @property
    def num_tokens(self) -> int:
        """prompt + 已生成；给 allocate / 日志用。"""
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def is_finished(self) -> bool:
        return len(self.output_token_ids) >= self.max_new_tokens or (self.eos_token_id is not None and len(self.output_token_ids) > 0 and self.output_token_ids[-1] == self.eos_token_id)
    
    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)
    
    @property
    def num_prefill_left(self) -> int:
        return self.prompt_len - self.num_cached_tokens
    
    @property
    def prefilling_done(self) -> bool:
        return self.num_cached_tokens >= self.prompt_len

    @property
    def ttft(self) -> float | None:
        if self.first_token_time is not None:
            assert self.arrival_time is not None
            return self.first_token_time - self.arrival_time
    
    @property
    def tpot(self) -> float | None:
        if self.finish_time is not None:
            assert self.first_token_time is not None
            n = len(self.output_token_ids)
            if n >= 2:
                return (self.finish_time - self.first_token_time) / (n - 1)
    
    @property
    def e2e_latency(self) -> float | None:
        if self.finish_time is not None:
            assert self.arrival_time is not None
            return self.finish_time - self.arrival_time