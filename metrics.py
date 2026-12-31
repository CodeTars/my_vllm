from __future__ import annotations

from dataclasses import dataclass

from .sequence import Sequence


@dataclass
class StepMetrics:
    step_idx: int
    num_prefill_seqs: int
    num_prefill_tokens: int
    num_decode_seqs: int
    kv_blocks_used: int
    kv_blocks_total: int
    step_time_s: float

    @property
    def kv_block_util(self) -> float:
        if self.kv_blocks_total <= 0:
            return 0.0
        return self.kv_blocks_used / self.kv_blocks_total


@dataclass
class ServingSummary:
    num_requests: int
    total_steps: int
    total_time_s: float
    total_prompt_tokens: int
    total_output_tokens: int
    total_prefix_hit_tokens: int
    prefix_hit_rate: float
    output_throughput_tok_s: float
    total_throughput_tok_s: float
    mean_ttft_ms: float
    p99_ttft_ms: float
    mean_tpot_ms: float
    p99_tpot_ms: float
    mean_e2e_ms: float
    peak_kv_block_util: float
    mean_kv_block_util: float


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _p99(values: list[float]) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    rank = 0.99 * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def summarize_metrics(
    seqs: list[Sequence],
    step_metrics: list[StepMetrics],
    total_time_s: float,
) -> ServingSummary:
    """把请求时间戳和每步画像收成一张表。tpot 为 None 的请求不进 TPOT 均值和 P99。"""
    total_prompt_tokens = sum(seq.prompt_len for seq in seqs)
    total_output_tokens = sum(len(seq.output_token_ids) for seq in seqs)
    total_prefix_hit_tokens = sum(seq.prefix_hit_tokens for seq in seqs)

    ttfts = [seq.ttft for seq in seqs if seq.ttft is not None]
    tpots = [seq.tpot for seq in seqs if seq.tpot is not None]
    e2es = [seq.e2e_latency for seq in seqs if seq.e2e_latency is not None]
    utils = [m.kv_block_util for m in step_metrics]

    if total_time_s > 0.0:
        output_throughput = total_output_tokens / total_time_s
        total_throughput = (total_prompt_tokens + total_output_tokens) / total_time_s
    else:
        output_throughput = 0.0
        total_throughput = 0.0

    prefix_hit_rate = (
        total_prefix_hit_tokens / total_prompt_tokens if total_prompt_tokens > 0 else 0.0
    )

    return ServingSummary(
        num_requests=len(seqs),
        total_steps=len(step_metrics),
        total_time_s=total_time_s,
        total_prompt_tokens=total_prompt_tokens,
        total_output_tokens=total_output_tokens,
        total_prefix_hit_tokens=total_prefix_hit_tokens,
        prefix_hit_rate=prefix_hit_rate,
        output_throughput_tok_s=output_throughput,
        total_throughput_tok_s=total_throughput,
        mean_ttft_ms=_mean(ttfts) * 1000.0,
        p99_ttft_ms=_p99(ttfts) * 1000.0,
        mean_tpot_ms=_mean(tpots) * 1000.0,
        p99_tpot_ms=_p99(tpots) * 1000.0,
        mean_e2e_ms=_mean(e2es) * 1000.0,
        peak_kv_block_util=max(utils) if utils else 0.0,
        mean_kv_block_util=_mean(utils),
    )
