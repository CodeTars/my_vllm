"""
从零推理骨架 + 加载 Qwen2 真实权重。

相对前面 GPT-2 骨架的主要变化：
1. 超参对齐 Qwen2（默认 Qwen2-0.5B；Qwen2.5-0.5B/1.5B/7B 同结构）
2. 没有 wpe。位置靠 RoPE，加在 Q/K 上，写入 KV cache 之前就转好
3. LayerNorm 改为 RMSNorm（无 beta，方差在 fp32 里算）
4. GQA：Q 头可以多于 K/V。q/k/v 带 bias，o_proj 无 bias
5. FFN 改为 SwiGLU：silu(gate(x)) * up(x) 再 down，三层都无 bias
6. lm_head 是否和 token embedding 共享，看 tie_word_embeddings
7. KV cache 无状态：调用方传入并拿回，模型本身不保存历史
8. 直接读 config.json + safetensors，不把 HuggingFace 模型再加载一遍
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from my_vllm.distributed import ColumnParallelLinear, RowParallelLinear, get_tp_world_size
from my_vllm.kernels.paged_attention import triton_paged_attention_decode
from my_vllm.kernels.rope_kv import triton_fused_rope_kv_write
from my_vllm.kv_cache import PagedAttnMetadata

from .kernels.fp8_linear import FP8Linear
from .kernels.rmsnorm import triton_fused_add_rmsnorm, triton_rmsnorm
from .kernels.w4a16_linear import W4A16Linear
if TYPE_CHECKING:
    from .kv_cache import PagedKVCache

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Qwen2Config:
    # 默认值是 Qwen2-0.5B。from_pretrained 会用 checkpoint 里的 config 覆盖。
    vocab_size: int = 151936
    hidden_size: int = 896
    intermediate_size: int = 4864
    num_hidden_layers: int = 24
    num_attention_heads: int = 14
    num_key_value_heads: int = 2
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    head_dim: int = 64
    tie_word_embeddings: bool = True
    eos_token_id: int = 151643
    # None 表示这一层不用滑窗，只做普通因果 mask
    sliding_window: int | None = None
    layer_types: list[str] = field(default_factory=list)

    def __post_init__(self):
        assert self.num_attention_heads % self.num_key_value_heads == 0
        assert self.hidden_size == self.num_attention_heads * self.head_dim
        if not self.layer_types:
            self.layer_types = ["full_attention"] * self.num_hidden_layers
        assert len(self.layer_types) == self.num_hidden_layers

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_pretrained(cls, model_dir: str) -> Qwen2Config:
        import json
        from pathlib import Path

        with open(Path(model_dir) / "config.json", encoding="utf-8") as f:
            raw = json.load(f)

        # use_sliding_window 为 false 时，HF 会把 sliding_window 置空，层类型全是 full_attention。
        use_sliding = bool(raw.get("use_sliding_window", False))
        sliding_window = raw.get("sliding_window") if use_sliding else None
        layer_types = list(raw.get("layer_types") or [])
        if not layer_types and sliding_window is not None:
            max_window_layers = int(raw.get("max_window_layers", raw["num_hidden_layers"]))
            layer_types = [
                "sliding_attention" if i >= max_window_layers else "full_attention"
                for i in range(int(raw["num_hidden_layers"]))
            ]

        eos = raw.get("eos_token_id", 151643)
        if isinstance(eos, list):
            eos = eos[0]
        head_dim = raw.get("head_dim") or raw["hidden_size"] // raw["num_attention_heads"]
        return cls(
            vocab_size=int(raw["vocab_size"]),
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            max_position_embeddings=int(raw["max_position_embeddings"]),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=_rope_theta(raw),
            head_dim=int(head_dim),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
            eos_token_id=int(eos),
            sliding_window=None if sliding_window is None else int(sliding_window),
            layer_types=layer_types,
        )


def _rope_theta(raw: dict) -> float:
    # 新版 config 把 theta 放进 rope_parameters，旧版是顶层 rope_theta。
    params = raw.get("rope_parameters") or {}
    if isinstance(params, dict) and "rope_theta" in params:
        return float(params["rope_theta"])
    if isinstance(params, dict):
        for value in params.values():
            if isinstance(value, dict) and "rope_theta" in value:
                return float(value["rope_theta"])
    theta = raw.get("rope_theta")
    return float(theta) if theta is not None else 1_000_000.0


def _cast(t: torch.Tensor, device, dtype) -> torch.Tensor:
    kwargs = {}
    if device is not None:
        kwargs["device"] = device
    if dtype is not None:
        kwargs["dtype"] = dtype
    return t.to(**kwargs) if kwargs else t


def _w(weight: torch.Tensor) -> torch.Tensor:
    # HF nn.Linear.weight 是 (out, in)。骨架里 forward 写成 x @ W，所以转成 (in, out)。
    return weight.detach().transpose(0, 1).contiguous().clone()


def _b(bias: torch.Tensor) -> torch.Tensor:
    return bias.detach().clone()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    # Llama / Qwen2 的 RoPE：前后对半，不是相邻两维互换
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q: (B, h, L, d)，k: (B, h_kv, L, d)，cos/sin: (B, L, d)
    cos = cos[:, None, :, :]
    sin = sin[:, None, :, :]
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    return q, k


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    # (B, h_kv, L, d) -> (B, h_kv * n_rep, L, d)。每个 KV 头复制给一组 Q 头。
    if n_rep == 1:
        return x
    b, h_kv, length, d = x.shape
    x = x[:, :, None, :, :].expand(b, h_kv, n_rep, length, d)
    return x.reshape(b, h_kv * n_rep, length, d)


class RMSNorm:
    def __init__(self, dim: int, eps: float = 1e-6):
        self.eps = eps
        self.weight = torch.ones(dim) # (hidden,)

    def forward(self, X: torch.Tensor, use_triton = False) -> torch.Tensor:
        if use_triton and X.is_cuda:
            return triton_rmsnorm(X, self.weight, self.eps)
        x = X.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return self.weight * x.to(dtype=X.dtype)

    def load(self, weight: torch.Tensor):
        self.weight = weight.detach().clone()

    def to(self, device=None, dtype=None):
        self.weight = _cast(self.weight, device, dtype)
        return self


class RotaryEmbedding:
    def __init__(self, head_dim: int, rope_theta: float):
        idx = torch.arange(0, head_dim, 2, dtype=torch.float32) # (head_dim / 2)
        self.inv_freq = 1.0 / (rope_theta ** (idx / head_dim)) # (head_dim / 2)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (B, L)。同一 batch 里每条请求的绝对位置可以不同。
        freqs = position_ids[..., None].float() * self.inv_freq # (B, L, head_dim / 2)
        emb = torch.cat((freqs, freqs), dim=-1) # (B, L, head_dim)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype) # (B, L, head_dim)

    def to(self, device=None, dtype=None):
        # 频率表必须留在 float32，只搬设备。bfloat16 会把长序列的高位角丢掉。
        if device is not None:
            self.inv_freq = self.inv_freq.to(device=device)
        self.inv_freq = self.inv_freq.float()
        return self


class MLP:
    def __init__(self, cfg: Qwen2Config):
        d = cfg.hidden_size
        d_up = cfg.intermediate_size
        # 保持 HF 的 (out, in) 连续布局。转置后用 x @ W，cuBLAS 的归约顺序不同，
        # float32 对拍会漂过 1e-4。
        self.W_gate = torch.empty(d_up, d)
        self.W_up = torch.empty(d_up, d)
        self.W_down = torch.empty(d, d_up)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if self.W_gate is None:
            return self.down_proj(F.silu(self.gate_proj(X)) * self.up_proj(X)) # (1, T, hidden)
        return F.linear(F.silu(F.linear(X, self.W_gate)) * F.linear(X, self.W_up), self.W_down) # (1, T, hidden)

    def load(self, gate_w, up_w, down_w):
        self.W_gate = gate_w.detach().contiguous().clone()
        self.W_up = up_w.detach().contiguous().clone()
        self.W_down = down_w.detach().contiguous().clone()
    
    def quantize_w4a16(self, group_size: int = 128):
        assert self.W_gate.shape[-1] % group_size == 0
        assert self.W_down.shape[-1] % group_size == 0
        self.gate_proj = W4A16Linear.from_weight(self.W_gate, None, group_size)
        self.up_proj = W4A16Linear.from_weight(self.W_up, None, group_size)
        self.down_proj = W4A16Linear.from_weight(self.W_down, None, group_size)
        self.W_gate, self.W_up, self.W_down = None, None, None

    def quantize_fp8(self):
        self.gate_proj = FP8Linear.from_weight(self.W_gate, None)
        self.up_proj = FP8Linear.from_weight(self.W_up, None)
        self.down_proj = FP8Linear.from_weight(self.W_down, None)
        self.W_gate, self.W_up, self.W_down = None, None, None
    
    def shard_tp(self):
        d_up, d = self.W_gate.shape
        self.gate_proj = ColumnParallelLinear(d, d_up, bias=False, gather_output=False, device=self.W_gate.device, dtype=self.W_gate.dtype)
        self.up_proj = ColumnParallelLinear(d, d_up, bias=False, gather_output=False, device=self.W_up.device, dtype=self.W_up.dtype)
        self.down_proj = RowParallelLinear(d_up, d, bias=False, input_is_parallel=True, device=self.W_down.device, dtype=self.W_down.dtype)
        self.gate_proj.load_full_weight(self.W_gate.contiguous())
        self.up_proj.load_full_weight(self.W_up.contiguous())
        self.down_proj.load_full_weight(self.W_down.contiguous())
        self.W_gate, self.W_up, self.W_down = None, None, None

    def to(self, device=None, dtype=None):
        if self.W_gate is None:
            self.gate_proj = self.gate_proj.to(device=device, dtype=dtype)
            self.up_proj = self.up_proj.to(device=device, dtype=dtype)
            self.down_proj = self.down_proj.to(device=device, dtype=dtype)
        else:
            self.W_gate = _cast(self.W_gate, device, dtype)
            self.W_up = _cast(self.W_up, device, dtype)
            self.W_down = _cast(self.W_down, device, dtype)
        return self


class TransformerBlock:
    def __init__(self, cfg: Qwen2Config, layer_idx: int):
        self.cfg = cfg
        d = cfg.hidden_size
        self.h = cfg.num_attention_heads
        self.h_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.num_key_value_groups
        self.scale = self.head_dim ** -0.5
        self.sliding_window = cfg.sliding_window if cfg.layer_types[layer_idx] == "sliding_attention" else None
        self.layer_idx = layer_idx

        self.W_Q = torch.empty(d, self.h * self.head_dim)
        self.b_Q = torch.empty(self.h * self.head_dim)
        self.W_K = torch.empty(d, self.h_kv * self.head_dim)
        self.b_K = torch.empty(self.h_kv * self.head_dim)
        self.W_V = torch.empty(d, self.h_kv * self.head_dim)
        self.b_V = torch.empty(self.h_kv * self.head_dim)
        self.W_O = torch.empty(self.h * self.head_dim, d)

        self.input_layernorm = RMSNorm(d, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(d, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def _causal_mask(self, q_len: int, k_len: int, device: torch.device) -> torch.Tensor:
        # 第 i 个 query 的绝对位置是 offset + i，只能看见 <= 自己的 key
        offset = k_len - q_len
        mask = torch.triu(
            torch.full((q_len, k_len), float("-inf"), device=device),
            diagonal=offset + 1,
        )
        if self.sliding_window is not None:
            # kv_idx <= q_idx - sliding_window 的 key 也挡住
            mask = mask + torch.tril(
                torch.full((q_len, k_len), float("-inf"), device=device),
                diagonal=offset - self.sliding_window,
            )
        return mask
    
    def quantize_w4a16(self, group_size: int = 128):
        assert self.W_Q.shape[-2] % group_size == 0
        assert self.W_O.shape[-2] % group_size == 0
        self.q_proj = W4A16Linear.from_weight(self.W_Q.T.contiguous(), self.b_Q, group_size)
        self.k_proj = W4A16Linear.from_weight(self.W_K.T.contiguous(), self.b_K, group_size)
        self.v_proj = W4A16Linear.from_weight(self.W_V.T.contiguous(), self.b_V, group_size)
        self.o_proj = W4A16Linear.from_weight(self.W_O.T.contiguous(), None, group_size)
        self.b_Q, self.b_K, self.b_V = None, None, None
        self.W_Q, self.W_K, self.W_V, self.W_O = None, None, None, None

        self.mlp.quantize_w4a16(group_size)

    def quantize_fp8(self):
        self.q_proj = FP8Linear.from_weight(self.W_Q.T.contiguous(), self.b_Q)
        self.k_proj = FP8Linear.from_weight(self.W_K.T.contiguous(), self.b_K)
        self.v_proj = FP8Linear.from_weight(self.W_V.T.contiguous(), self.b_V)
        self.o_proj = FP8Linear.from_weight(self.W_O.T.contiguous(), None)
        self.b_Q, self.b_K, self.b_V = None, None, None
        self.W_Q, self.W_K, self.W_V, self.W_O = None, None, None, None
        self.mlp.quantize_fp8()
    
    def shard_tp(self):
        tp_size = get_tp_world_size()
        assert self.h % tp_size == 0
        assert self.h_kv % tp_size == 0
        q_out = self.h * self.head_dim
        kv_out = self.h_kv * self.head_dim
        d = self.cfg.hidden_size
        self.h //= tp_size
        self.h_kv //= tp_size

        self.q_proj = ColumnParallelLinear(d, q_out, bias=True, gather_output=False, device=self.W_Q.device, dtype=self.W_Q.dtype)
        self.k_proj = ColumnParallelLinear(d, kv_out, bias=True, gather_output=False, device=self.W_K.device, dtype=self.W_K.dtype)
        self.v_proj = ColumnParallelLinear(d, kv_out, bias=True, gather_output=False, device=self.W_V.device, dtype=self.W_V.dtype)
        self.o_proj = RowParallelLinear(q_out, d, bias=False, input_is_parallel=True, device=self.W_O.device, dtype=self.W_O.dtype)

        self.q_proj.load_full_weight(self.W_Q.T.contiguous(), self.b_Q)
        self.k_proj.load_full_weight(self.W_K.T.contiguous(), self.b_K)
        self.v_proj.load_full_weight(self.W_V.T.contiguous(), self.b_V)
        self.o_proj.load_full_weight(self.W_O.T.contiguous())

        self.b_Q, self.b_K, self.b_V = None, None, None
        self.W_Q, self.W_K, self.W_V, self.W_O = None, None, None, None

        self.mlp.shard_tp()

    def _proj_qkv(self, Xn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Xn: (..., hidden)
        W_Q, W_K, W_V: (out, hidden)
        """
        if self.W_Q is not None:
            Q = (Xn @ self.W_Q + self.b_Q)
            K = (Xn @ self.W_K + self.b_K)
            V = (Xn @ self.W_V + self.b_V)
            return Q, K, V
        
        return self.q_proj(Xn), self.k_proj(Xn), self.v_proj(Xn)
    
    def _proj_o(self, context: torch.Tensor) -> torch.Tensor:
        if self.W_O is not None:
            return context @ self.W_O
        
        return self.o_proj(context)

    def attention(self, X: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kv_past=None):
        b, lq, _ = X.shape
        h, h_kv, d = self.h, self.h_kv, self.head_dim

        Q, K, V = self._proj_qkv(X)
        Q = Q.view(b, lq, h, d).transpose(1, 2)
        K = K.view(b, lq, h_kv, d).transpose(1, 2)
        V = V.view(b, lq, h_kv, d).transpose(1, 2)

        Q, K = apply_rope(Q, K, cos, sin)

        if kv_past is None:
            K_cat, V_cat = K, V
        else:
            k_past, v_past = kv_past # (n_kv_head, Lk, d_k)
            K_cat = torch.cat([k_past, K], dim=-2)
            V_cat = torch.cat([v_past, V], dim=-2)

        K_full = repeat_kv(K_cat, self.n_rep) # (h_q, Lk, d_k)
        V_full = repeat_kv(V_cat, self.n_rep) # (h_q, Lk, d_k)
        lk = K_full.shape[-2]
        scores = (Q @ K_full.transpose(-2, -1)) * self.scale
        scores = scores + self._causal_mask(lq, lk, X.device)
        A = torch.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=Q.dtype)

        O = (A @ V_full).transpose(1, 2).contiguous().view(b, lq, h * d)
        return self._proj_o(O), (K_cat, V_cat)

    def forward(self, X: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kv_past=None):
        attn, present = self.attention(self.input_layernorm.forward(X), cos, sin, kv_past)
        H = X + attn
        Y = H + self.mlp.forward(self.post_attention_layernorm.forward(H))
        return Y, present
    
    def forward_paged(self, X: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kv_cache: PagedKVCache, seq_lens: list[tuple[int, int]], use_triton: bool = False, attn_metadata: PagedAttnMetadata | None = None) -> torch.Tensor:
        """
        X: (1, T, hidden)
        cos: (1, T, head_dim)
        sin: (1, T, head_dim)
        return: (1, T, hidden)

        input_layernorm、Q/K/V、RoPE、W_O、MLP 都在整段 packed batch 上各算一次。
        循环里只切出本序列的 q/k/v：write_kv → gather_kv → causal attention。
        """
        with torch.cuda.nvtx.range("qkv_rope"):
            b, T, _ = X.shape
            h, h_kv, d = self.h, self.h_kv, self.head_dim

            Xn = self.input_layernorm.forward(X, use_triton)
            Q, K, V = self._proj_qkv(Xn)
            Q = Q.view(b, T, h, d) # (1, T, h_q, head_dim)
            K = K.view(b, T, h_kv, d) # (1, T, h_kv, head_dim)
            V = V.view(b, T, h_kv, d) # (1, T, h_kv, head_dim)
            if use_triton and X.is_cuda:
                Q_rot = triton_fused_rope_kv_write(
                    Q.squeeze(0),
                    K.squeeze(0),
                    V.squeeze(0),
                    cos.squeeze(0),
                    sin.squeeze(0),
                    kv_cache.k_pools[self.layer_idx],
                    kv_cache.v_pools[self.layer_idx],
                    slot_mapping=attn_metadata.slot_mapping
                ) # (T, h_q, head_dim)
                kv_cache.advance_seq_len(self.layer_idx, seq_lens)
            else:
                Q = Q.transpose(1, 2) # (1, h_q, T, head_dim)
                K = K.transpose(1, 2) # (1, h_kv, T, head_dim)
                V = V.transpose(1, 2) # (1, h_kv, T, head_dim)
                Q, K = apply_rope(Q, K, cos, sin) # (1, h, T, head_dim), (1, h_kv, T, head_dim)

        # W_O 之前的 attention 上下文，按 token 拼回 (1, T, h * d)
        with torch.cuda.nvtx.range("paged_attn_loop"):
            if use_triton and X.is_cuda and self.sliding_window is None:
                if not attn_metadata.prefill_items and attn_metadata.decode_slice is not None:
                    # 纯 Decode 快速通道：零拷贝直通 W_O
                    context = triton_paged_attention_decode(
                        Q_rot,
                        kv_cache.k_pools[self.layer_idx],
                        kv_cache.v_pools[self.layer_idx],
                        attn_metadata.block_tables,
                        attn_metadata.decode_seq_lens,
                        self.scale,
                    ).view(b, T, h * d)
                else:
                    context = torch.empty(b, T, h * d, device=X.device, dtype=X.dtype)  # (1, T, hidden)
                    for seq_id, left, right in attn_metadata.prefill_items:
                        lq = right - left
                        q_i = Q_rot[left:right].transpose(0, 1).unsqueeze(0)  # (1, h_q, lq, head_dim)
                        k_full, v_full = kv_cache.gather_kv(seq_id, self.layer_idx)  # (1, h_kv, lk, head_dim)
                        k_full = repeat_kv(k_full, self.n_rep)
                        v_full = repeat_kv(v_full, self.n_rep)
                        lk = k_full.shape[-2]
                        scores = (q_i @ k_full.transpose(-2, -1)) * self.scale
                        scores = scores + self._causal_mask(lq, lk, X.device)
                        A = torch.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=q_i.dtype)
                        context[:, left:right, :] = (A @ v_full).transpose(1, 2).contiguous().view(b, lq, h * d)

                    if attn_metadata.decode_slice is not None:
                        d_start, d_end = attn_metadata.decode_slice
                        context[:, d_start:d_end, :] = triton_paged_attention_decode(
                            Q_rot[d_start:d_end],
                            kv_cache.k_pools[self.layer_idx],
                            kv_cache.v_pools[self.layer_idx],
                            attn_metadata.block_tables,
                            attn_metadata.decode_seq_lens,
                            self.scale,
                        ).view(1, d_end - d_start, h * d)
            else:
                context = torch.empty(b, T, h * d, device=X.device, dtype=X.dtype)  # (1, T, hidden)
                left = 0
                for seq_id, lq in seq_lens:
                    right = left + lq
                    if use_triton and X.is_cuda:
                        q_i = Q_rot[left:right].transpose(0, 1).unsqueeze(0)
                    else:
                        q_i = Q[:, :, left:right, :]  # (1, h_q, lq, head_dim)
                        k_i = K[:, :, left:right, :]  # (1, h_kv, lq, head_dim)
                        v_i = V[:, :, left:right, :]  # (1, h_kv, lq, head_dim)
                        # 先写入本步新增的 K/V，gather 出来的就是 past + 本步
                        kv_cache.write_kv(seq_id, self.layer_idx, k_i, v_i)
                    k_full, v_full = kv_cache.gather_kv(seq_id, self.layer_idx)  # (1, h_kv, lk, head_dim)
                    k_full = repeat_kv(k_full, self.n_rep)  # (1, h_kv * n_rep, lk, head_dim)
                    v_full = repeat_kv(v_full, self.n_rep)  # (1, h_kv * n_rep, lk, head_dim)
                    lk = k_full.shape[-2]
                    with torch.cuda.nvtx.range("attn_math"):
                        scores = (q_i @ k_full.transpose(-2, -1)) * self.scale  # (1, h, lq, lk)
                        scores = scores + self._causal_mask(lq, lk, X.device)  # (1, h, lq, lk)
                        A = torch.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=q_i.dtype)  # (1, h, lq, lk)
                        context[:, left:right, :] = (A @ v_full).transpose(1, 2).contiguous().view(b, lq, h * d)  # (1, lq, hidden)
                    left = right

        with torch.cuda.nvtx.range("o_proj_mlp"):
            attn = self._proj_o(context)
            if use_triton and X.is_cuda:
                Hn, H = triton_fused_add_rmsnorm(
                    attn,
                    X,
                    self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.eps
                )
                Y = H + self.mlp.forward(Hn)
            else:
                H = X + attn # (1, T, hidden)
                Y = H + self.mlp.forward(self.post_attention_layernorm.forward(H)) # (1, T, hidden)

        return Y

    def forward_decode_only(self, X: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kv_cache: PagedKVCache, slot_mapping: torch.Tensor, block_tables: torch.Tensor, decode_seq_lens: torch.Tensor) -> torch.Tensor:
        """
        X: (B, hidden)
        cos, sin: (B, head_dim)
        slot_mapping: (B,)
        block_tables: (B, max_blocks)
        decode_seq_lens: (B,)
        """
        B, _ = X.shape

        Xn = self.input_layernorm.forward(X, True) # (B, hidden)
        Q, K, V = self._proj_qkv(Xn)
        Q = Q.view(B, self.h, self.head_dim) # (B, h_q, head_dim)
        K = K.view(B, self.h_kv, self.head_dim) # (B, h_kv, head_dim)
        V = V.view(B, self.h_kv, self.head_dim) # (B, h_kv, head_dim)

        Q_rot = triton_fused_rope_kv_write(
            Q,
            K,
            V,
            cos,
            sin,
            kv_cache.k_pools[self.layer_idx],
            kv_cache.v_pools[self.layer_idx],
            slot_mapping
        ) # (B, h_q, head_dim)

        context = triton_paged_attention_decode(
            Q_rot,
            kv_cache.k_pools[self.layer_idx],
            kv_cache.v_pools[self.layer_idx],
            block_tables,
            decode_seq_lens,
            self.scale,
        ).view(B, self.h * self.head_dim)

        attn = self._proj_o(context)
        Hn, H = triton_fused_add_rmsnorm(
            attn,
            X,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps
        ) # 均 (B, hidden)
        Y = H + self.mlp.forward(Hn) # (B, hidden)

        return Y


    def load(self, block_sd: dict):
        self.W_Q = _w(block_sd["self_attn.q_proj.weight"])
        self.b_Q = _b(block_sd["self_attn.q_proj.bias"])
        self.W_K = _w(block_sd["self_attn.k_proj.weight"])
        self.b_K = _b(block_sd["self_attn.k_proj.bias"])
        self.W_V = _w(block_sd["self_attn.v_proj.weight"])
        self.b_V = _b(block_sd["self_attn.v_proj.bias"])
        self.W_O = _w(block_sd["self_attn.o_proj.weight"])
        self.input_layernorm.load(block_sd["input_layernorm.weight"])
        self.post_attention_layernorm.load(block_sd["post_attention_layernorm.weight"])
        self.mlp.load(
            block_sd["mlp.gate_proj.weight"],
            block_sd["mlp.up_proj.weight"],
            block_sd["mlp.down_proj.weight"],
        )

    def to(self, device=None, dtype=None):
        if self.W_Q is None:
            self.q_proj = self.q_proj.to(device=device, dtype=dtype)
            self.k_proj = self.k_proj.to(device=device, dtype=dtype)
            self.v_proj = self.v_proj.to(device=device, dtype=dtype)
            self.o_proj = self.o_proj.to(device=device, dtype=dtype)
        else:
            for name in ("W_Q", "b_Q", "W_K", "b_K", "W_V", "b_V", "W_O"):
                setattr(self, name, _cast(getattr(self, name), device, dtype))

        self.input_layernorm.to(device, dtype)
        self.post_attention_layernorm.to(device, dtype)
        self.mlp.to(device, dtype)
        return self


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = torch.empty(cfg.vocab_size, cfg.hidden_size)
        self.lm_head = self.embed_tokens
        self.blocks = [TransformerBlock(cfg, i) for i in range(cfg.num_hidden_layers)]
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
        self.use_triton: bool = True

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor, kv_cache=None):
        """
        input_ids: (B, L)，position_ids: (B, L)
        kv_cache: None，或每层一个 (k_past, v_past)，形状 (B, h_kv, past_len, head_dim)
        返回 (logits, new_kv_cache)。logits: (B, L, vocab)
        """
        X = self.embed_tokens[input_ids] # (B, L, hidden)
        cos, sin = self.rope.forward(position_ids, X.dtype) # (B, L, hidden)
        new_kv_cache = []
        for i, block in enumerate(self.blocks):
            past = None if kv_cache is None else kv_cache[i]
            X, present = block.forward(X, cos, sin, past)
            new_kv_cache.append(present)
        return self.logits(self.norm.forward(X)), new_kv_cache
    
    def forward_paged(self, input_ids: torch.Tensor, position_ids: torch.Tensor, kv_cache: PagedKVCache, seq_lens: list[tuple[int, int]], use_triton: bool | None = None) -> torch.Tensor:
        """
        input_ids: (1, T), position_ids: (1, T)
        kv_cache: 全局唯一的PagedKVCache对象
        返回 logits：(len(seq_lens), vocab)
        """
        use_triton = self.use_triton if use_triton is None else use_triton
        X = self.embed_tokens[input_ids] # (1, T, hidden)
        cos, sin = self.rope.forward(position_ids, X.dtype) # (1, T, head_dim)
        attn_metadata = None
        if use_triton and X.is_cuda:
            attn_metadata = kv_cache.prepare_attn_metadata(seq_lens)
            
        for block in self.blocks:
            X = block.forward_paged(X, cos, sin, kv_cache, seq_lens, use_triton, attn_metadata) # (1, T, hidden)

        idx = []
        last_token = 0
        for _, lq in seq_lens:
            last_token += lq
            idx.append(last_token - 1)
        return self.logits(self.norm.forward(X[0, idx, :], use_triton=use_triton))

    def forward_decode_only(
        self,
        input_ids: torch.Tensor,       # (B,) int64
        position_ids: torch.Tensor,    # (B,) int64
        kv_cache: PagedKVCache,
        slot_mapping: torch.Tensor,    # (B,) int64
        block_tables: torch.Tensor,    # (B, max_blocks) int32
        decode_seq_lens: torch.Tensor, # (B,) int32
    ) -> torch.Tensor:                 # logits: (B, vocab)
        """
        input_ids: (B,), position_ids: (B,)
        kv_cache: 全局唯一PagedKVCache对象
        返回 logits: (B, vocab)
        """
        X = self.embed_tokens[input_ids] # (B, hidden)
        cos, sin = self.rope.forward(position_ids, X.dtype) # (B, head_dim)
        
        for block in self.blocks:
            X = block.forward_decode_only(X, cos, sin, kv_cache, slot_mapping, block_tables, decode_seq_lens) # (B, hidden)

        logits = self.logits(self.norm.forward(X, use_triton=True)) # (B, vocab)
        return logits

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        # lm_head: (vocab, hidden)，和 embed 同一布局
        return hidden @ self.lm_head.T

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 40) -> torch.Tensor:
        """
        input_ids: (B, L)
        返回完整序列 (B, L + max_new_tokens)
        """
        b, length = input_ids.shape
        position_ids = torch.arange(length, device=input_ids.device).expand(b, length)
        logits, kv_cache = self.forward(input_ids, position_ids)
        next_id = torch.argmax(logits[:, -1:, :], dim=-1)
        out = torch.cat([input_ids, next_id], dim=1)

        for i in range(max_new_tokens - 1):
            pos = length + i
            position_ids = torch.full((b, 1), pos, device=input_ids.device, dtype=torch.long)
            logits, kv_cache = self.forward(next_id, position_ids, kv_cache)
            next_id = torch.argmax(logits[:, -1:, :], dim=-1)
            if bool((next_id == self.cfg.eos_token_id).all()):
                break
            out = torch.cat([out, next_id], dim=1)
        return out

    def load_hf_state_dict(self, sd: dict):
        self.embed_tokens = sd["model.embed_tokens.weight"].detach().clone()
        if "lm_head.weight" in sd:
            self.lm_head = sd["lm_head.weight"].detach().clone()
        else:
            self.lm_head = self.embed_tokens
        for i, block in enumerate(self.blocks):
            prefix = f"model.layers.{i}."
            block_sd = {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
            block.load(block_sd)
        self.norm.load(sd["model.norm.weight"])

    def load_weights(self, model_dir: str):
        from pathlib import Path

        from safetensors.torch import load_file

        files = sorted(Path(model_dir).glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no safetensors in {model_dir}")
        sd = {}
        for path in files:
            sd.update(load_file(str(path)))
        self.load_hf_state_dict(sd)
        return self

    def to(self, device=None, dtype=None):
        if isinstance(device, torch.dtype):
            dtype = device
            device = None
        tied = self.lm_head is self.embed_tokens
        self.embed_tokens = _cast(self.embed_tokens, device, dtype)
        self.lm_head = self.embed_tokens if tied else _cast(self.lm_head, device, dtype)
        for block in self.blocks:
            block.to(device, dtype)
        self.norm.to(device, dtype)
        self.rope.to(device=device)
        return self
    
    def quantize_w4a16(self, group_size: int = 128) -> Qwen2ForCausalLM:
        for block in self.blocks:
            block.quantize_w4a16(group_size)
        return self

    def quantize_fp8(self) -> Qwen2ForCausalLM:
        for block in self.blocks:
            block.quantize_fp8()
        return self
    
    def shard_tp(self) -> Qwen2ForCausalLM:
        for block in self.blocks:
            block.shard_tp()
        return self


def resolve_model_dir(model_name: str) -> str:
    import os
    from pathlib import Path

    if Path(model_name).is_dir():
        return str(Path(model_name))

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(model_name, local_files_only=True)
    except Exception:
        print(f"local cache miss, downloading via {os.environ['HF_ENDPOINT']} ...")
        return snapshot_download(model_name)


def main():
    import sys

    from transformers import AutoTokenizer

    prompt = " ".join(sys.argv[1:]).strip()
    if not prompt:
        prompt = input("prompt: ").strip()
    if not prompt:
        raise SystemExit("prompt 为空")

    model_name = "Qwen/Qwen2-0.5B"  # 同结构还可试 Qwen/Qwen2.5-0.5B、Qwen/Qwen2-7B
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {model_name} on {device} ...")
    model_dir = resolve_model_dir(model_name)
    model = Qwen2ForCausalLM(Qwen2Config.from_pretrained(model_dir))
    model.load_weights(model_dir)
    model.to(device=device).eval()
    tok = AutoTokenizer.from_pretrained(model_dir)
    cfg = model.cfg
    print(
        f"layers={cfg.num_hidden_layers} hidden={cfg.hidden_size} "
        f"heads={cfg.num_attention_heads} kv_heads={cfg.num_key_value_heads} "
        f"head_dim={cfg.head_dim} rope_theta={cfg.rope_theta:g}"
    )

    input_ids = tok.encode(prompt, return_tensors="pt").to(device)
    print(f"prompt: {prompt!r}")
    print(f"input_ids shape: {tuple(input_ids.shape)}")

    output_ids = model.generate(input_ids, max_new_tokens=1000)
    text = tok.decode(output_ids[0], skip_special_tokens=True)
    print("--- generated ---")
    print(text)


if __name__ == "__main__":
    main()
