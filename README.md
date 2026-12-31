# my_vllm

> **从零手写的高性能大模型推理引擎（From-Scratch LLM Inference Engine）**  
> 不依赖 vLLM / TensorRT-LLM 等推理框架封装，直读 HuggingFace `safetensors` 权重并逐 token 数值对拍；以 **Roofline 模型 + Nsight (`nsys` / `ncu`) 剖析**驱动全栈优化，涵盖 **PagedAttention、Prefix Cache、Triton 融合算子与 Attention 全家桶、CUDA Graph、W4A16 / 动态 FP8 量化、Megatron-LM 双卡 TP 与 CPU/GPU 异步重叠调度**。

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)
![Triton](https://img.shields.io/badge/OpenAI_Triton-Custom_Kernels-1B365D)
![CUDA](https://img.shields.io/badge/CUDA-Graph_%26_NCCL-76B900?logo=nvidia)
![Models](https://img.shields.io/badge/Models-Qwen2--0.5B_%7C_Qwen2.5--7B-2B5B84)

---

## 核心特性（Core Features）

### 1. 显存管理与调度系统（Serving Engine）
- **PagedKVCache**：Block-level 分页 KV 显存池与 `block_table` 页表映射，彻底消除连续显存碎片。
- **Continuous Batching & Chunked Prefill**：按 token 预算动态混排 Prefill 与 Decode 请求，平滑长 Prompt 引起的尾部延迟。
- **Prefix Cache**：基于物理页引用计数（`refcount`）与块级前缀哈希复用，支持按需 Copy-on-Write 与安全回收（全链路零块泄漏验证）。
- **Overlap Scheduling（CPU/GPU 异步重叠调度）**：采用静态双缓冲 `pin_memory` + `torch.cuda.Event` + GPU-to-GPU 零同步传 `next_tokens` 与延迟释放保护（`protected_seq_ids`），与同步路径保持 **100% Exact Match**。
- **指标与压测体系**：内置 TTFT、TPOT、吞吐量与每步 KV 块利用率统计（[metrics.py](./metrics.py)）。

### 2. 手写 Triton 高性能算子（Custom Kernels）
- **Fused `RMSNorm` / `Add + RMSNorm`**（[rmsnorm.py](./kernels/rmsnorm.py)）：单 Kernel 完成残差相加与 fp32 方差归一化，实测 **`917.7 GB/s`（`5.05x`）**。
- **Fused `RoPE + Paged KV Write`**（[rope_kv.py](./kernels/rope_kv.py)）：基于 `slot_mapping` 物理一维槽位原地旋转并直写分页 KV 池（**`9.3x`** vs 向量化 PyTorch）。
- **PagedAttention Decode**（[paged_attention.py](./kernels/paged_attention.py)）：Block-wise Online Softmax，零物化直接按 `block_tables` 寻址，支持 GQA，7B 规格达 **`897.7 GB/s`（`16.69x`）**。
- **FlashAttention-2 Prefill**（[flash_attention.py](./kernels/flash_attention.py)）：2D Tiling + Tensor Core `tl.dot` + 通用 Causal 偏移（兼容 Chunked Prefill / Prefix Cache）与 Early Exit，7B `L=4096` 实测 **`106.6 TFLOPS`（`16.55x`）**，额外显存从 **`10.1 GB` 降至 `64 MB`**。
- **FlashDecoding (Split-K)**（[flash_decoding.py](./kernels/flash_decoding.py)）：沿 KV 序列按页块切分 3D Grid 并行扫描 + 无损 Stage 2 Reduce，解决长上下文小 Batch SM 饥饿，`B=1, L=16384` 再提速 **`5.93x`（7B）/ `16.74x`（0.5B）**。

### 3. 低开销执行、量化与多卡分布式
- **Bucket CUDA Graph**（[cuda_graph.py](./cuda_graph.py)）：从大到小捕获分档、共享 `graph_pool_handle` 省显存、`slot_mapping=-1` 安全占位，自动路由 Graph / Eager，端到端 `bf16` 比特级一致（`max_diff = 0.0`）。
- **W4A16 分组量化**（[w4a16_linear.py](./kernels/w4a16_linear.py)）：非对称 `uint4` + `group_size=128` + INT4 Bit-packing，双路径分发（`M <= 4` 256B 合并访存纯寄存器 GEMV + 代数化简，`M > 4` Tensor Core GEMM），兼容 CUDA Graph。
- **Row-wise 动态 FP8**（[fp8_linear.py](./kernels/fp8_linear.py)）：离线 Per-Channel 列主序权重 + 手写 Triton Fused Per-Token 激活量化（**`2003.7 GB/s`**）+ `torch._scaled_mm(use_fast_accum=True)`，单层 Prefill 达 **`252.3 TFLOPS`**。
- **Megatron-LM Tensor Parallelism**（[distributed.py](./distributed.py)）：手写 `ColumnParallelLinear` / `RowParallelLinear` 与 NCCL 通信封装，零侵入 `shard_tp()` 切分 Qwen2 与 `PagedKVCache`。

---

## 系统架构（Architecture）

```mermaid
flowchart TB
    subgraph Serving["Serving & Scheduling Layer"]
        REQ["Incoming Requests"] --> ENG["Engine (Sync / Overlap Async Double-Buffer)"]
        ENG --> SCH["Scheduler (Continuous Batching & Chunked Prefill)"]
        SCH --> PM["PrefixAwareBlockManager (refcount / prefix hash / CoW)"]
    end

    subgraph Runtime["Execution & Memory Layer"]
        PM --> KV["PagedKVCache (K/V Physical Pools & PagedAttnMetadata)"]
        ENG -->|"Pure Decode (Bucket Hit)"| CG["DecodeCUDAGraphRunner (Shared Pool & Padding)"]
        ENG -->|"Prefill / Mixed Batch"| MODEL["Qwen2ForCausalLM (bf16 / W4A16 / FP8 / TP)"]
        CG --> MODEL
    end

    subgraph Compute["Custom Triton Kernels & Distributed Layer"]
        MODEL --> K1["Fused RMSNorm & Add+RMSNorm"]
        MODEL --> K2["Fused RoPE + Paged KV Write"]
        MODEL --> K3["Attention Kernels (PagedAttn / FA2 / FlashDecoding)"]
        MODEL --> K4["Quantized Linear (W4A16 GEMV/GEMM & Dynamic FP8)"]
        MODEL --> TP["Megatron-LM TP (Column/RowParallel + NCCL AllReduce)"]
    end
```

---

## 真机性能实测（Benchmarks on NVIDIA RTX 4090 D）

> 所有整网数据均基于真实权重（`Qwen/Qwen2-0.5B`、`Qwen/Qwen2.5-7B-Instruct`）在 **NVIDIA RTX 4090 D（24 GB）** 上实测，所有优化均通过与 HuggingFace / 参考实现的数值对拍与零 KV 块泄漏校验。

### 1. 端到端全栈加速演进（`Qwen2-0.5B`, `bfloat16`）

| 阶段 | 核心优化 | `B=1` TPOT | `B=8 Prefix=ON` TPOT | `B=8` 输出吞吐 | 相对基线加速 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline** | PyTorch PagedAttention + Prefix Cache + Chunked Prefill | `8.17 ms` | `28.71 ms` | `240.7 tok/s` | `1.00x` |
| **+ Triton Fusion** | Fused `RMSNorm (+ Residual)` + Fused `RoPE + Paged KV Write` | `7.27 ms` | `23.5 ms` | `285.6 tok/s` | `1.19x` |
| **+ PagedAttn Kernel** | 手写 Triton PagedAttention Decode（零拷贝直通 `W_O`） | `3.67 ms` | `4.44 ms` | `1468.3 tok/s` | `6.10x` |
| **+ CUDA Graph** | Bucket Capture + 共享内存池 + 批量 `argmax` 合并同步 | **`1.85 ms`** (`517.5 tok/s`) | **`3.05 ms`** | **`2031.0 tok/s`** | **`8.44x`** |
| **+ Overlap Async** | 静态双缓冲 `pin_memory` + `cuda.Event` + GPU-to-GPU 传 token | `1.85 ms` | `2.98 ms` | **`2073.3 tok/s`** | **`8.61x`** |

### 2. 手写 Triton 算子微基准（`bfloat16`）

| 算子 | 典型测试规格（7B / 8B 尺寸） | 实测指标 | 加速比（vs PyTorch / 基线） |
| :--- | :--- | :---: | :---: |
| **Fused RMSNorm** | `M=4096, D=4096` | **`917.7 GB/s`** | **`5.05x`** |
| **Fused RoPE + KV Write** | `T=64`, Paged KV Pool | — | **`51.2x`** (vs Loop) / **`9.3x`** (vs Vec) |
| **PagedAttention Decode** | `7B/8B` 规格，在线 Softmax | **`897.7 GB/s`** | **`16.69x`** |
| **FlashAttention-2 Prefill** | `7B`, `L=4096`, Causal | **`106.6 TFLOPS`**（额外显存 `10.1 GB -> 64 MB`） | **`16.55x`** |
| **FlashDecoding (Split-K)** | `B=1, L=16384` | `0.705 -> 0.119 ms` (7B) / `0.591 -> 0.035 ms` (0.5B) | **`5.93x`** (7B) / **`16.74x`** (0.5B) |
| **W4A16 Linear (GEMV)** | `7B` `M=1` (`gate/up/down/o_proj`) | `down_proj 0.147 -> 0.068 ms`（权重 4x 压缩） | **`2.06x – 2.19x`** |
| **FP8 Dynamic Quant + GEMM** | `7B` Prefill (`_scaled_mm`) | 量化 **`2003.7 GB/s`** / 端到端 **`252.3 TFLOPS`** | **`9.66x`** (量化) / **`1.77x`** (GEMM) |

### 3. `Qwen2.5-7B-Instruct` 量化与双卡 TP 整网实测（叠加 CUDA Graph / Triton）

| 推理方案 | 单卡权重显存 | `B=1` TPOT | 输出吞吐 / 长 Prefill | 精度验证 |
| :--- | :---: | :---: | :---: | :--- |
| **`bf16` 单卡基线** | `14.23 GB` | `15.78 ms` | `62.6 tok/s` / `L=1024: 136.09 ms` | Exact Match |
| **W4A16 (`group_size=128`)** | **`5.32 GB` (-62.6%)** | **`7.80 ms` (`2.02x`)** | **`122.4 tok/s`** | `cos_sim = 0.9905`（0.5B） |
| **Row-wise 动态 FP8** | **`8.14 GB` (-42.8%)** | **`10.73 ms` (`1.47x`)** | `92.3 tok/s` / **`L=1024: 94.66 ms` (`1.44x`)** | **`cos_sim = 0.9988`**（0.5B） |
| **双卡 Megatron-LM TP=2** | **`8.11 GB` (-43.0%)** | **`11.38 ms` (`1.42x`)** | 双卡无 P2P（PHB），56 次 AllReduce 占 `1.88 ms` | **`cos_sim = 0.9999`** & 100% Exact Match |

---

## 关键 Profiling 剖析与工程实战实录

1. **`nsys` 抓出 CPU Launch 墙**：基线 `B=8` 时 GPU 忙碌率仅 **`24.9%`**，单步发射 **`3,314` 个 Kernel**（`paged_attn_loop` 占 `80.1%`），精准指导了算子融合 → PagedAttention Kernel → CUDA Graph 三级优化，最终把 `B=8` 吞吐拉升 **`8.4x`**。
2. **`ncu` 微架构定位 FlashDecoding 瓶颈**：对 `B=1, L=16384, splits=8` 做硬件计数器采样，定位 `DRAM Throughput 43.4%` 的根因是 `Achieved Occupancy 18.75%`（仅 `0.2 full waves`，受限于每 SM 9 Block 寄存器上限）导致 **`37.6%` 周期停顿在 `L1TEX` 访存依赖**，同时实测 `stage2` 归约仅 `2.37 us`（占比 `1.5%`）。
3. **W4A16 与 FP8 踩坑提速**：
   - W4A16 初期对 `M=1` 套用 `BLOCK_M=16` `tl.dot` 仅跑出 `153 GB/s`；改写为 `M<=4` 专用 256B Coalesced 纯寄存器 GEMV + `tl.static_range(8)` + 代数化简 $\sum(q_i - z)x_i = \sum q_i x_i - z \sum x_i$ 后，7B 单算子实现 **`2.19x`** 加速。
   - Ada 架构下 `torch._scaled_mm` Row-wise 模式默认 `use_fast_accum=False` 会令 Tensor Core 算力骤降 3 倍（`86 TFLOPS`）；显式开启 `use_fast_accum=True` 并维持列主序 `(K, N)` 后跃升至 **`252.3 TFLOPS`**。
4. **双卡消费级拓扑通信账精确闭环**：在无 NVLink / 无 P2P 的双卡 4090 D（`PHB`）上实测 `B=1` Decode（`7 KB`）单次 NCCL AllReduce 耗时 `33.40 us`（28 层 × 2 次 = `1.88 ms`），结合未切分的 `embed_tokens + lm_head`（`~2.18 GB`），严丝合缝解释了 7B 双卡 TP 加速比停在 `1.42x` 的物理上限。

---

## 目录结构（Project Layout）

```text
my_vllm/
├── config.py                  # MiniVLLMConfig 全局配置（支持按 tp_size 自动切分 KV 头数）
├── sequence.py                # Sequence 状态机（WAITING / RUNNING / FINISHED 与时间戳）
├── block_manager.py           # 基础物理页块分配器（free_blocks / tables）
├── prefix_cache.py            # PrefixAwareBlockManager（refcount / 前缀块哈希复用 / CoW）
├── kv_cache.py                # PagedKVCache 物理页池与每步 PagedAttnMetadata 组装
├── scheduler.py               # Continuous Batching + Chunked Prefill + 异步延迟释放保护
├── cuda_graph.py              # DecodeCUDAGraphRunner（共享 graph_pool + Bucket Padding）
├── distributed.py             # NCCL 封装 + Megatron-LM ColumnParallelLinear / RowParallelLinear
├── qwen2.py                   # 纯手写 Qwen2ForCausalLM（直读 safetensors、量化与 TP 接入）
├── engine.py                  # 推理引擎主控（同步 step + Overlap Scheduling 双缓冲异步闭环）
├── metrics.py                 # TTFT / TPOT / 吞吐量 / KV 利用率指标汇总
└── kernels/
    ├── rmsnorm.py             # Triton Fused RMSNorm & Add + RMSNorm
    ├── rope_kv.py             # Triton Fused RoPE + Paged KV Write（slot_mapping）
    ├── paged_attention.py     # Triton PagedAttention Decode（Online Softmax + GQA）
    ├── flash_attention.py     # Triton FlashAttention-2 Prefill（2D Tiling + Tensor Core）
    ├── flash_decoding.py      # Triton FlashDecoding Split-K（Stage 1/2 + 启发式分片）
    ├── w4a16_linear.py        # INT4 打包 + 双路径 Triton W4A16 GEMV/GEMM 与 W4A16Linear
    └── fp8_linear.py          # Per-Channel 权重 + Triton Per-Token 动态激活 FP8Linear
```

---

## 快速开始（Quick Start）

### 1. 环境依赖
- Python 3.11+、PyTorch 2.4+（CUDA 12.x）、Triton 3.x、`safetensors`、`transformers`（仅用于 Tokenizer 与数值对拍）
- FP8 推理需要 Ada Lovelace（RTX 4090 / 4090 D）或 Hopper 及以上架构 GPU。

### 2. 单卡全栈推理（Triton + Prefix Cache + CUDA Graph + 异步调度 + 量化）

```python
import torch
from transformers import AutoTokenizer
from my_vllm.config import MiniVLLMConfig
from my_vllm.engine import Engine
from my_vllm.qwen2 import Qwen2Config, Qwen2ForCausalLM, resolve_model_dir

device = torch.device("cuda")
dtype = torch.bfloat16

model_dir = resolve_model_dir("Qwen/Qwen2.5-7B-Instruct")  # 或 "Qwen/Qwen2-0.5B"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
qwen_cfg = Qwen2Config.from_pretrained(model_dir)

# 1. 直读 safetensors 权重并加载模型
model = Qwen2ForCausalLM(qwen_cfg).load_weights(model_dir).to(device=device, dtype=dtype)
model.use_triton = True

# 可选：开启 W4A16 或 Row-wise 动态 FP8 量化（二选一，均原生兼容 CUDA Graph）
# model.quantize_w4a16(group_size=128)
# model.quantize_fp8()

# 2. 初始化分页显存与引擎（开启 CUDA Graph 与 CPU/GPU 异步重叠调度）
vcfg = MiniVLLMConfig.from_qwen2(
    qwen_cfg,
    block_size=16,
    num_blocks=256,
    max_seqs=16,
    max_seq_len=2048,
    max_num_batched_tokens=64,
    enable_prefix_cache=True,
)
engine = Engine(
    vcfg,
    model=model,
    device=device,
    dtype=dtype,
    enable_cuda_graph=True,
    cuda_graph_sizes=[1, 2, 4, 8],
    enable_async_scheduling=True,
)

# 3. 提交多条并发请求并生成
prompts = [
    "Explain PagedAttention in one paragraph.",
    "Why is LLM decoding memory-bound?",
]
sids = [engine.add_request(tokenizer.encode(p), max_new_tokens=64) for p in prompts]
outputs = engine.generate_all()

for sid in sids:
    print(f"[Seq {sid}]", tokenizer.decode(outputs[sid], skip_special_tokens=True))
print(engine.get_summary())
```

### 3. 双卡 Tensor Parallelism（Megatron-LM TP=2）

```python
# 保存为 run_tp.py，通过 torchrun --nproc_per_node=2 run_tp.py 启动
import torch
from transformers import AutoTokenizer
from my_vllm.config import MiniVLLMConfig
from my_vllm.distributed import init_distributed, destroy_distributed, get_tp_rank
from my_vllm.engine import Engine
from my_vllm.qwen2 import Qwen2Config, Qwen2ForCausalLM, resolve_model_dir

rank, world_size, local_rank = init_distributed()
device = torch.device(f"cuda:{local_rank}")

model_dir = resolve_model_dir("Qwen/Qwen2.5-7B-Instruct")
qwen_cfg = Qwen2Config.from_pretrained(model_dir)
tokenizer = AutoTokenizer.from_pretrained(model_dir)

model = Qwen2ForCausalLM(qwen_cfg).load_weights(model_dir).to(device=device, dtype=torch.bfloat16)
model.shard_tp()  # 零侵入切分 Attention & MLP 并挂载 NCCL AllReduce

vcfg = MiniVLLMConfig.from_qwen2(qwen_cfg, block_size=16, num_blocks=256, max_seqs=8)
engine = Engine(vcfg, model=model, device=device, dtype=torch.bfloat16)

sid = engine.add_request(tokenizer.encode("The capital of France is"), max_new_tokens=32)
outputs = engine.generate_all()
if get_tp_rank() == 0:
    print(tokenizer.decode(outputs[sid], skip_special_tokens=True))

destroy_distributed()
```

---

## 演进路线（Roadmap）

- [x] **Paged KV Cache / Continuous Batching / Chunked Prefill / Prefix Cache**
- [x] **直读 `safetensors` 加载 Qwen2-0.5B & Qwen2.5-7B-Instruct 逐 token 对拍**
- [x] **Roofline & `nsys` / `ncu` 性能剖析闭环**
- [x] **Triton 融合算子（RMSNorm / Add+RMSNorm / RoPE+PagedKV）与 Attention 全家桶（PagedAttn / FA2 / FlashDecoding）**
- [x] **Bucket CUDA Graph + 共享内存池加速 Decode**
- [x] **7B W4A16 分组量化与 Row-wise 动态 FP8 量化落地**
- [x] **双卡 Megatron-LM Tensor Parallelism 与 Overlap Scheduling 异步调度**
- [ ] 将 `FlashAttention-2` Prefill 与 `FlashDecoding` Split-K 接入 `Qwen2ForCausalLM` 主干路径，支持 `TP + Quantization` 正交组合
- [ ] Prefix Cache 引入 LRU 淘汰队列与高负载 KV 抢占（Preemption）
- [ ] DeepSeek MLA（矩阵吸收 Absorb）与 MoE Grouped GEMM 推理支持
- [ ] Draft-Target 投机解码（Speculative Decoding）与原生 CUDA C++ Extension 算子
