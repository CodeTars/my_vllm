"""迷你 vLLM 的全局配置（V0）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .distributed import get_tp_world_size

if TYPE_CHECKING:
    from .qwen2 import Qwen2Config

@dataclass
class MiniVLLMConfig:
    # ---- KV 页池 / 调度（Serving）----
    block_size: int | None = None
    num_blocks: int | None = None
    max_seqs: int | None = None
    max_seq_len: int | None = None
    max_num_batched_tokens: int | None = None
    enable_prefix_caching: bool = True

    vocab_size: int | None = None
    hidden_size: int | None = None
    n_layer: int | None = None
    n_head: int | None = None
    n_kv_head: int | None = None # GQA
    head_dim: int | None = None
    eos_token_id: int | None = None
    rms_norm_epsilon: float | None = None

    tp_size: int | None = None

    @property
    def d_k(self) -> int:
        if self.head_dim is None:
            assert self.hidden_size % self.n_head == 0
            return self.hidden_size // self.n_head
        return self.head_dim

    @property
    def max_blocks_per_seq(self) -> int:
        """一条序列按 max_seq_len 最多占几页。"""
        return (self.max_seq_len + self.block_size - 1) // self.block_size
    
    @classmethod
    def from_qwen2(cls, qwen_cfg: Qwen2Config, block_size=16, num_blocks=256, max_seqs=8, max_seq_len=2048, max_num_batched_tokens=64, enable_prefix_cache=True, tp_size: int | None = None):
        cfg = cls()
        cfg.block_size = block_size
        cfg.num_blocks = num_blocks
        cfg.max_seqs = max_seqs
        cfg.max_seq_len = max_seq_len
        cfg.max_num_batched_tokens = max_num_batched_tokens
        cfg.enable_prefix_caching = enable_prefix_cache

        cfg.vocab_size = qwen_cfg.vocab_size
        cfg.hidden_size = qwen_cfg.hidden_size
        cfg.n_layer = qwen_cfg.num_hidden_layers
        cfg.head_dim = qwen_cfg.head_dim
        cfg.eos_token_id = qwen_cfg.eos_token_id
        cfg.rms_norm_epsilon = qwen_cfg.rms_norm_eps

        cfg.tp_size = tp_size if tp_size is not None else get_tp_world_size()
        assert qwen_cfg.num_attention_heads % cfg.tp_size == 0 
        assert qwen_cfg.num_key_value_heads % cfg.tp_size == 0
        cfg.n_head = qwen_cfg.num_attention_heads // cfg.tp_size
        cfg.n_kv_head = qwen_cfg.num_key_value_heads // cfg.tp_size

        return cfg
