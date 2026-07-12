# nanochat 仓库分析与 CPU 复现实验报告

> 日期：2026-07-12
> 环境：无 GPU 的 4 核 CPU 云容器（15GB 内存），Linux，Python 3.11，PyTorch 2.9.1+cpu
> 说明：本报告由端到端实际运行本仓库脚本产生，所有结果均为真实运行输出。

## 1. 仓库分析

nanochat 是一个**极简、全栈的 LLM 训练框架**（作者 Andrej Karpathy），在单个 GPU 节点上覆盖
LLM 的全部主要阶段：分词器训练 → 预训练 → 中期评估（CORE）→ SFT 微调 → 评估 → 推理对话。
整个代码库刻意保持最小化、可读、可魔改，只有一个复杂度旋钮 `--depth`（Transformer 层数），
其余超参（宽度、头数、学习率、训练时长、权重衰减等）全部按 muP/缩放定律自动推导。

### 1.1 目录结构与职责

| 目录/文件 | 职责 |
|---|---|
| `nanochat/gpt.py` | GPT Transformer 模型定义（rotary、QK norm、ReLU² MLP、滑动窗口注意力、逐层 resid/x0 lambda） |
| `nanochat/optim.py` | MuonAdamW 组合优化器（矩阵参数用 Muon，embedding/unembedding/标量用 AdamW），单卡与分布式统一实现 |
| `nanochat/dataloader.py` | 边训练边分词的分布式数据加载器（BOS 对齐 + best-fit 打包） |
| `nanochat/dataset.py` | 预训练数据（karpathy/climbmix-400b-shuffle，parquet 分片）按需下载与迭代 |
| `nanochat/tokenizer.py` | GPT-4 风格 BPE 分词器封装（rustbpe 训练 + tiktoken 推理） |
| `nanochat/engine.py` | 带 KV Cache 的推理引擎（prefill/decode、批量采样、工具调用状态机） |
| `nanochat/core_eval.py` | DCLM CORE 基础模型评测（22 个任务的 centered accuracy） |
| `nanochat/loss_eval.py` | bits-per-byte 评测（对词表大小不变的损失度量） |
| `nanochat/execution.py` | LLM Python 代码解释器工具的沙箱执行 |
| `nanochat/fp8.py` / `flash_attention.py` | H100 FP8 训练与 FA3 支持（CPU 上自动回退 SDPA） |
| `scripts/tok_train.py` / `tok_eval.py` | 训练/评测 BPE 分词器 |
| `scripts/base_train.py` / `base_eval.py` | 预训练与基础模型评测（CORE、bpb、采样） |
| `scripts/chat_sft.py` / `chat_eval.py` | SFT 微调（SmolTalk+MMLU+GSM8K 混合）与 ChatCORE 评测 |
| `scripts/chat_rl.py` | GSM8K 上的强化学习（可选阶段） |
| `scripts/chat_cli.py` | 命令行对话界面 |
| `scripts/infer_bench.py` | 推理延迟/吞吐/显存基准 |
| `tasks/` | 任务数据集抽象（SmolTalk、MMLU、GSM8K、ARC、HumanEval，支持切片/混合） |
| `runs/speedrun.sh` | **主脚本**：8×H100 上 ~1.5-3 小时训练出超过 GPT-2 CORE 分数的模型（~$50） |
| `runs/runcpu.sh` | CPU/MPS 演示脚本（缩小模型） |
| `runs/miniseries.sh` / `scaling_laws.sh` | 缩放定律微系列实验 |
| `tests/` | pytest 测试套件 |

### 1.2 训练流水线（speedrun.sh 的六个阶段）

1. **数据下载** `python -m nanochat.dataset -n 8`（前 8 个分片训练分词器）+ 后台继续下载 ~170 分片
2. **分词器** `scripts.tok_train`：rustbpe 在 2B 字符上训练 vocab=32768 的 BPE；`tok_eval` 报告压缩率
3. **预训练** `scripts.base_train --depth=24`：muP 自动推导所有超参，MuonAdamW，bf16（H100 上可选 FP8）
4. **基础评测** `scripts.base_eval`：DCLM CORE 分数（GPT-2 参考线 0.2565）、train/val bpb、采样
5. **SFT** `scripts.chat_sft`：SmolTalk(460K) + MMLU aux(100K×3) + GSM8K(8K×4) 混合，教会对话特殊 token、多选题、工具调用
6. **对话** `scripts.chat_cli` / `chat_eval`：CLI 交互或 ChatCORE 评测（ARC/MMLU/GSM8K/HumanEval）

### 1.3 本次运行环境的约束

本容器**没有 GPU**（4 核 CPU、15GB 内存），因此：

- `speedrun.sh`（需 8×H100，d24 模型）不可行；
- 参照 `runs/runcpu.sh`（官方 CPU 演示脚本）运行同一条流水线，模型缩小为 **d6**（6 层，dim=384，
  73.5M 参数），序列长 512；
- 按实测每步耗时把迭代数从脚本默认值缩减，使总时长可控（详见下文各阶段实际命令）；
- 预训练数据只下载 2 个训练分片 + 1 个验证分片（~300MB），分词器训练字符数降到 2.5 亿。

## 2. 复现步骤与实际结果

### 2.0 环境安装

```bash
cd nanochat
uv sync --extra cpu --group dev   # CPU 版 torch 2.9.1 + pytest 等
source .venv/bin/activate
```

### 2.1 测试套件

```bash
OMP_NUM_THREADS=1 python -m pytest tests/ -x -q -m "not slow"
```

**结果：`44 passed, 14 skipped in 8.98s`**（跳过的为 GPU/慢速用例，如 FA3、Muon GPU 测试）。

### 2.2 数据下载 + 分词器训练/评测

```bash
python -m nanochat.dataset -n 2          # 2 个训练分片 + 1 个验证分片（各 ~100MB）
python -m scripts.tok_train --max-chars=250000000   # vocab 32768
python -m scripts.tok_eval
```

**结果**：

- rustbpe 完成 32503 次 merge，**训练用时 11.59s**；
- 压缩率对比 GPT-2：在 climbmix 训练/验证集上分别 **+1.4% / +1.2%**（更优），代码文本 +30.9%，
  新闻类 -0.2%（略差）；对比 GPT-4（词表大 3 倍）总体差 ~2%，属预期。

### 2.3 预训练（d6 基础模型）

配置沿用 `runs/runcpu.sh` 的 d6 架构，仅把迭代数从 5000 降为 400（实测本机每步 ~7.2s，
5000 步需 ~11 小时；400 步约 48 分钟）：

```bash
python -m scripts.base_train \
    --depth=6 --head-dim=64 --window-pattern=L --max-seq-len=512 \
    --device-batch-size=32 --total-batch-size=16384 \
    --eval-every=100 --eval-tokens=262144 \
    --core-metric-every=-1 --sample-every=200 \
    --num-iterations=400 --run=dummy
```

模型：6 层 / dim 384 / 6 头 / vocab 32768，**总参数 73,531,646**（其中 transformer 矩阵 10.6M、
embedding+lm_head 25.2M），每 token 约 1.53e8 FLOPs。训练 400 步 × 16384 token = **655 万 token**。

**结果**（总训练时长 **47.64 分钟**，吞吐 ~2,270 token/s）：

| step | 验证 bpb |
|---|---|
| 0（随机初始化） | 3.2025 |
| 100 | 1.9482 |
| 200 | 1.7744 |
| 300 | 1.6725 |
| 400（最终） | **1.6289** |

训练结束时的贪心采样（温度 0）已能生成通顺英文，但内容语无伦次（训练量仅 6.5M token，符合预期）：

> `The capital of France is a popular choice for the world's most important aspects of the world...`
> `If yesterday was Friday, then tomorrow will be able to be able to be able to...`

作为参照：`speedrun.sh` 的 d24 模型在 8×H100 上训练 ~100 亿 token 后 val bpb ≈ 0.75。

### 2.4 基础模型评测

```bash
python -m scripts.base_eval --device-batch-size=1 --split-tokens=16384 --max-per-task=16
```

（与 `runcpu.sh` 相同；CORE 评测集 `eval_bundle.zip` 首次运行时自动从 S3 下载）

**结果**：

- **train bpb: 1.6649，val bpb: 1.5538**
- **CORE metric: -0.0019**（≈0 即随机水平；GPT-2 参考线为 0.2565）。每任务仅取 16 题，
  噪声很大，个别任务如 copa/winograd 达到 0.625 accuracy，arc_easy 0.375；
  对 6.5M token 训练量而言 CORE≈0 完全符合预期
- 无条件采样与训练时观察一致：语法通顺、语义混乱

### 2.5 SFT 微调

#### 2.5.1 发现的问题：seq_len=512 时 SFT 必然 NaN（影响 runcpu.sh）

首次按 `runcpu.sh` 方式直接运行 SFT（继承预训练的 `max_seq_len=512`）：

```bash
python -m scripts.chat_sft --num-iterations=200 --eval-every=100 \
    --eval-tokens=131072 --chatcore-every=-1 --run=dummy
```

**训练在第 4 步即出现 `loss: nan`**（step1 3.02 → step2 4.44 → step3 5.11 → step4 nan），
第 100 步验证 bpb 恶化到 3.51（初始 1.89）。

根因分析（已用 `dev/check_sft_packing.py` 验证）：`chat_sft.py` 的 best-fit 打包数据加载器把对话装进
`row_capacity = max_seq_len + 1 = 513` 的行里，**装不下的对话会永远留在 100 条的缓冲区中**。
实测 SFT 混合数据（SmolTalk+MMLU×3+GSM8K×4）用本词表渲染后 **43% 的对话超过 513 token**
（均值 617，p90 1256，最大 2048）。模拟显示：到第 4 步缓冲区 100 条全部是放不下的长对话，
此后每一行都是纯 BOS padding、target 全为 -1（ignore_index）→ 交叉熵在 0 个有效 token 上取均值
→ **loss = NaN**，与实际日志完全吻合。

- `speedrun.sh`（d24，seq_len=2048）不受影响：row_capacity=2049 ≥ 数据最长对话 2048；
- **`runs/runcpu.sh` 在当前 master 上会踩中此问题**（其 SFT 阶段同样继承 seq_len=512）。

#### 2.5.2 修复后的 SFT 运行

绕开方式：SFT 时把序列长度提到 2048（对话全部放得下），同时把 device-batch-size 从 32 降到 8
以维持每步 16384 token 不变。模型的 rotary 缓存按 `sequence_len×10=5120` 预计算、
注意力窗口仍按预训练的 512 生效，因此 2048 长度在数学上与预训练行为一致：

```bash
python -m scripts.chat_sft \
    --max-seq-len=2048 --device-batch-size=8 \
    --num-iterations=160 --eval-every=80 --eval-tokens=131072 \
    --chatcore-every=-1 --run=dummy
```

**结果**（总训练时长 **22.68 分钟**，160 步 × 16384 token ≈ 262 万 token，约 9.1s/步）：

| step | 验证 bpb（对话数据） |
|---|---|
| 0（SFT 前） | 1.6258 |
| 80 | 1.3859 |
| 160（最终） | **1.1910** |

损失全程平稳无 NaN，检查点保存至 `~/.cache/nanochat/chatsft_checkpoints/d6`。

### 2.6 与模型对话 + ChatCORE 抽样评测

```bash
python -m scripts.chat_cli -p "What is the capital of France?"
python -m scripts.chat_eval -i sft -a ARC-Easy -x 32 -b 8
```

**对话实录**（温度 0.6）：

> **User:** Hi
> **Assistant:** Hello, I'm happy to help me understand your thoughts and advice.

> **User:** What is the capital of France?
> **Assistant:** The capital of France, the city is the capital of France, the capital of France, the Paris, and the Paris. ...（后续大量复读 "Paris"）

模型已学会对话格式（正确使用 `<|assistant_start|>`/`<|assistant_end|>` 特殊 token、能得体回应问候），
对"法国首都"能强关联到 Paris，但在这个训练量下无法组织连贯长句（复读、跑题），
与 `runcpu.sh` 注释中"教育演示、不要期望效果好"的定位一致。

**ARC-Easy（32 题抽样）准确率：43.75%**（随机基线 25%）——SFT 后的多选题能力显著高于随机。

## 3. 结论

1. **全流程打通**：在无 GPU 的 4 核 CPU 容器上，nanochat 的完整流水线
   （测试 → 数据 → 分词器 → 预训练 → 评测 → SFT → 对话 → ChatCORE）全部真实运行成功，
   总计约 1.5 小时计算时间。代码的 CPU/SDPA 回退路径可用。
2. **各阶段核心指标**：分词器压缩率优于 GPT-2（+1.4%）；d6/73.5M 参数模型预训练 655 万 token 后
   val bpb 1.629；SFT 后对话数据 bpb 1.191、ARC-Easy 43.75%（随机 25%）、CORE ≈ 0
   （训练量仅为 speedrun 的 1/1500，符合缩放定律预期）。
3. **发现一个真实缺陷**：`chat_sft.py` 的 best-fit 打包在 `max_seq_len=512` 时因长对话
   （43% 超长）堵塞缓冲区而必然产生全掩码批次 → 第 4 步 loss=NaN。这会影响当前 master 上的
   `runs/runcpu.sh`；`--max-seq-len=2048` 可绕开（根因分析见 §2.5.1，复现脚本为 `dev/check_sft_packing.py`）。
4. **性能参考**（4 核 CPU，fp32+SDPA）：预训练 ~2,270 tok/s，SFT（seq 2048）~1,800 tok/s，
   d6 每步（16384 token）约 7.2-9.1 秒。同样配置在 8×H100 上快约三个数量级。
