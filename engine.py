from __future__ import annotations

import time
from collections.abc import Callable

import torch
from dataclasses import dataclass

from .cuda_graph import DecodeCUDAGraphRunner
from .config import MiniVLLMConfig
from .kv_cache import PagedKVCache
from .metrics import ServingSummary, StepMetrics, summarize_metrics
from .scheduler import ScheduleOutput, Scheduler
from .sequence import SeqStatus, Sequence
from .qwen2 import Qwen2ForCausalLM


@dataclass
class _PendingStep:
    sched: ScheduleOutput
    output_seqs: list[tuple[Sequence, int, int, bool]] # seq, slot_idx, logit_idx, is_decode
    seq_to_gpu_idx: dict[int, int]

    next_tokens_cpu: torch.Tensor # (len(seq_lens),)
    next_tokens_gpu: torch.Tensor # (len(seq_lens),)
    event: torch.cuda.Event

    used_before_free: int
    launch_time: float

    pin_memory: bool = True


class Engine:
    def __init__(
        self,
        cfg: MiniVLLMConfig,
        model: Qwen2ForCausalLM,
        device,
        dtype,
        clock: Callable[[], float] | None = None,
        enable_cuda_graph: bool = False,
        cuda_graph_sizes: list[int] | None = None,
        enable_async_scheduling: bool = False
    ):
        self.cfg = cfg
        self.cache = PagedKVCache(cfg, device, dtype)
        self.scheduler = Scheduler(cfg, self.cache)
        self._next_seq_id = 0
        self._seqs: dict[int, Sequence] = {}
        self.total_steps = 0
        self.step_metrics: list[StepMetrics] = []
        self._clock = clock

        self.model = model
        self.device = device
        self.dtype = dtype

        self.graph_runner = None
        if enable_cuda_graph and torch.device(device).type == "cuda" and model.use_triton and model.cfg.sliding_window is None:
            self.graph_runner = DecodeCUDAGraphRunner(model, self.cache, capture_sizes=cuda_graph_sizes)
            self.graph_runner.capture()
        
        self.enable_async_scheduling = enable_async_scheduling

        if enable_async_scheduling and torch.device(device).type == "cuda":
            self._pinned_bufs = [
                torch.empty(self.cfg.max_seqs, dtype=torch.long, pin_memory=True),
                torch.empty(self.cfg.max_seqs, dtype=torch.long, pin_memory=True),
            ]
            self._events = [torch.cuda.Event(), torch.cuda.Event()]
            self._buf_idx = 0


    def _launch_step(self, prev: _PendingStep | None) -> _PendingStep | None:
        protected = None
        if prev is not None:
            protected = set(
                [seq.seq_id for seq, _ in prev.sched.prefill_seqs] + [seq.seq_id for seq in prev.sched.decode_seqs]
            )

        launch_time = time.perf_counter()
        used_before_free = self._kv_blocks_used()
        sched = self.scheduler.schedule(protected_seq_ids=protected)
        
        if not sched.prefill_seqs and not sched.decode_seqs:
            return None

        input_ids, position_ids, seq_lens = [], [], []

        for seq, n in sched.prefill_seqs:
            assert n > 0
            assert n <= seq.num_prefill_left
            l = seq.num_cached_tokens
            r = l + n
            position_ids += range(l, r)
            input_ids += seq.prompt_token_ids[l: r]
            seq_lens.append((seq.seq_id, n))

        gpu_dst_pos, gpu_src_idx = [], []
        for seq in sched.decode_seqs:
            position_ids.append(seq.num_tokens - 1)
            if prev is not None and seq.seq_id in prev.seq_to_gpu_idx:
                input_ids.append(0)
                gpu_dst_pos.append(len(input_ids) - 1) # slot_idx
                gpu_src_idx.append(prev.seq_to_gpu_idx[seq.seq_id]) # logit_idx
            else:
                input_ids.append(seq.output_token_ids[-1])
            seq_lens.append((seq.seq_id, 1))
        
        input_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        position_ids = torch.tensor([position_ids], dtype=torch.long, device=self.device)

        if gpu_dst_pos:
            dst = torch.tensor(gpu_dst_pos, dtype=torch.long, device=self.device)
            src = torch.tensor(gpu_src_idx, dtype=torch.long, device=self.device)
            input_ids[0, dst] = prev.next_tokens_gpu[src]
        
        if self.graph_runner is not None and self.model.use_triton and len(sched.prefill_seqs) == 0 and len(sched.decode_seqs) > 0 and self.graph_runner.match_size(len(sched.decode_seqs)) is not None:
            meta = self.cache.prepare_attn_metadata(seq_lens)
            logits = self.graph_runner.replay(input_ids.squeeze(0), position_ids.squeeze(0), meta.slot_mapping, meta.block_tables, meta.decode_seq_lens)
            for layer_idx in range(self.cfg.n_layer):
                self.cache.advance_seq_len(layer_idx, seq_lens)
        else:
            logits = self.model.forward_paged(input_ids, position_ids, self.cache, seq_lens) # (len(seq_lens), vocab)
        
        assert next_tokens_gpu.numel() <= self.cfg.max_seqs
        next_tokens_gpu = logits.argmax(dim=-1) # (len(seq_lens),)
        next_token_cpu = self._pinned_bufs[self._buf_idx][: next_tokens_gpu.numel()] # (len(seq_lens),)
        next_token_cpu.copy_(next_tokens_gpu, non_blocking=True)
        ev = self._events[self._buf_idx]
        self._buf_idx ^= 1
        ev.record()

        output_seqs = []
        seq_to_gpu_idx = {}
        logit_idx = 0

        for seq, n in sched.prefill_seqs:
            seq.num_cached_tokens += n
            self.cache.commit_prefix_blocks(
                seq.seq_id,
                seq.prompt_token_ids,
                seq.num_cached_tokens                    
            )
            if seq.prefilling_done:
                slot_idx = len(seq.output_token_ids)
                seq.output_token_ids.append(-1)
                output_seqs.append((seq, slot_idx, logit_idx, False))
                seq_to_gpu_idx[seq.seq_id] = logit_idx
            logit_idx += 1

        for seq in sched.decode_seqs:
            seq.num_cached_tokens += 1
            slot_idx = len(seq.output_token_ids)
            seq.output_token_ids.append(-1)
            output_seqs.append((seq, slot_idx, logit_idx, True))
            seq_to_gpu_idx[seq.seq_id] = logit_idx
            logit_idx += 1
        
        return _PendingStep(
            sched=sched,
            output_seqs=output_seqs,
            event=ev,
            seq_to_gpu_idx=seq_to_gpu_idx,
            next_tokens_cpu=next_token_cpu,
            next_tokens_gpu=next_tokens_gpu,
            used_before_free=used_before_free,
            launch_time=launch_time,
            pin_memory=True
        )
    

    def _finish_step(self, pending: _PendingStep) -> None:
        pending.event.synchronize()
        next_ids = pending.next_tokens_cpu.tolist()
        t1 = time.perf_counter()

        for seq, slot_idx, logit_idx, is_decode in pending.output_seqs:
            if seq.status == SeqStatus.FINISHED:
                del seq.output_token_ids[slot_idx:]
            else:
                seq.output_token_ids[slot_idx] = next_ids[logit_idx]
                if (slot_idx + 1 >= seq.max_new_tokens) or (seq.eos_token_id is not None and next_ids[logit_idx] == seq.eos_token_id): 
                    seq.status = SeqStatus.FINISHED
                if is_decode:
                    self.cache.commit_prefix_blocks(
                        seq.seq_id,
                        seq.prompt_token_ids + seq.output_token_ids[:slot_idx],
                        seq.prompt_len + slot_idx
                    )
                self._stamp_token_times(seq, t1, emitted=True)

        used_after_write = self._kv_blocks_used()
        self.step_metrics.append(
            StepMetrics(
                step_idx=self.total_steps,
                num_prefill_seqs=len(pending.sched.prefill_seqs),
                num_prefill_tokens=sum(n for _, n in pending.sched.prefill_seqs),
                num_decode_seqs=len(pending.sched.decode_seqs),
                kv_blocks_used=max(pending.used_before_free, used_after_write),
                kv_blocks_total=self.cfg.num_blocks,
                step_time_s=t1 - pending.launch_time,
            )
        )
        self.total_steps += 1


    def _now(self) -> float:
        """CUDA 上先同步再读时钟，否则量到的是 CPU 发射时间。"""
        if self._clock is not None:
            return self._clock()
        device = self.device if isinstance(self.device, torch.device) else torch.device(self.device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def _kv_blocks_used(self) -> int:
        return self.cfg.num_blocks - len(self.cache.block_manager.get_free_blocks())

    def add_request(
        self,
        prompt_token_ids: list[int],
        max_new_tokens: int = 8,
    ) -> int:
        sid = self._next_seq_id
        self._next_seq_id += 1
        seq = Sequence(
            seq_id=sid,
            prompt_token_ids=list(prompt_token_ids),
            max_new_tokens=max_new_tokens,
            eos_token_id=self.cfg.eos_token_id
        )
        seq.arrival_time = self._now()
        self._seqs[sid] = seq
        self.scheduler.add_request(seq)
        return sid

    def step(self) -> dict[int, int]:
        t0 = self._now()
        # schedule() 会先回收上一批已结束的序列。释放前先记占用，避免峰值被 free 抹掉。
        used_before_free = self._kv_blocks_used()
        sched: ScheduleOutput = self.scheduler.schedule()
        outputs: dict[int, int] = {}

        input_ids, position_ids, seq_lens = [], [], []

        for seq, n in sched.prefill_seqs:
            assert n > 0
            assert n <= seq.num_prefill_left
            l = seq.num_cached_tokens
            r = l + n
            position_ids += range(l, r)
            input_ids += seq.prompt_token_ids[l: r]
            seq_lens.append((seq.seq_id, n))

        for seq in sched.decode_seqs:
            position_ids.append(seq.num_tokens - 1)
            input_ids.append(seq.output_token_ids[-1])
            seq_lens.append((seq.seq_id, 1))
        
        if not seq_lens:
            return outputs
            
        input_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        position_ids = torch.tensor([position_ids], dtype=torch.long, device=self.device)
        
        if self.graph_runner is not None and self.model.use_triton and len(sched.prefill_seqs) == 0 and len(sched.decode_seqs) > 0 and self.graph_runner.match_size(len(sched.decode_seqs)) is not None:
            meta = self.cache.prepare_attn_metadata(seq_lens)
            logits = self.graph_runner.replay(input_ids.squeeze(0), position_ids.squeeze(0), meta.slot_mapping, meta.block_tables, meta.decode_seq_lens)
            for layer_idx in range(self.cfg.n_layer):
                self.cache.advance_seq_len(layer_idx, seq_lens)
        else:
            logits = self.model.forward_paged(input_ids, position_ids, self.cache, seq_lens) # (len(seq_lens), vocab)

        i = 0
        next_ids = logits.argmax(dim=-1).tolist()
        for seq, n in sched.prefill_seqs:
            seq.num_cached_tokens += n
            self.cache.commit_prefix_blocks(
                seq.seq_id,
                seq.prompt_token_ids,
                seq.num_cached_tokens                    
            )

            if seq.prefilling_done:
                output_id = next_ids[i]
                seq.output_token_ids.append(output_id)
                if seq.is_finished:
                    seq.status = SeqStatus.FINISHED
                outputs[seq.seq_id] = output_id
            i += 1
        
        for seq in sched.decode_seqs:
            seq.num_cached_tokens += 1
            assert seq.num_cached_tokens == seq.num_tokens
            self.cache.commit_prefix_blocks(
                seq.seq_id,
                seq.prompt_token_ids + seq.output_token_ids,
                seq.num_cached_tokens                    
            )

            output_id = next_ids[i]
            seq.output_token_ids.append(output_id)
            if seq.is_finished:
                seq.status = SeqStatus.FINISHED
            outputs[seq.seq_id] = output_id
            i += 1

        t1 = self._now()
        for seq, _n in sched.prefill_seqs:
            self._stamp_token_times(seq, t1, emitted=seq.seq_id in outputs)
        for seq in sched.decode_seqs:
            self._stamp_token_times(seq, t1, emitted=seq.seq_id in outputs)

        used_after_write = self._kv_blocks_used()
        self.step_metrics.append(
            StepMetrics(
                step_idx=self.total_steps,
                num_prefill_seqs=len(sched.prefill_seqs),
                num_prefill_tokens=sum(n for _, n in sched.prefill_seqs),
                num_decode_seqs=len(sched.decode_seqs),
                kv_blocks_used=max(used_before_free, used_after_write),
                kv_blocks_total=self.cfg.num_blocks,
                step_time_s=t1 - t0,
            )
        )
        self.total_steps += 1
        return outputs

    def _stamp_token_times(self, seq: Sequence, t1: float, emitted: bool) -> None:
        if emitted and seq.first_token_time is None:
            seq.first_token_time = t1
        if emitted and seq.status == SeqStatus.FINISHED and seq.finish_time is None:
            seq.finish_time = t1
    
    def get_sequence(self, sid: int) -> Sequence | None:
        if sid in self._seqs:
            return self._seqs[sid]

    def get_summary(self, total_time_s: float | None = None) -> ServingSummary:
        if total_time_s is None:
            total_time_s = sum(m.step_time_s for m in self.step_metrics)
        return summarize_metrics(list(self._seqs.values()), self.step_metrics, total_time_s)

    def generate_all(self, max_steps: int = 10_000) -> dict[int, list[int]]:
        steps = 0

        if not self.enable_async_scheduling:
            while self.scheduler.has_unfinished() and steps < max_steps:
                self.step()
                steps += 1
        else:
            pending: _PendingStep | None = None
            while (self.scheduler.has_unfinished() or pending is not None) and steps < max_steps:
                next_pending = self._launch_step(pending)
                if pending is not None:
                    self._finish_step(pending)
                pending = next_pending
                steps += 1

        self.scheduler.schedule()

        return {
            sid: list(seq.output_token_ids) for sid, seq in self._seqs.items()
        }
