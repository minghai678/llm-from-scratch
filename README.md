# 作业三：从零构建大模型

搭建一个小参数量的 GPT 类大语言模型，完成 **模型架构 → 预训练 → 微调 → 推理** 全流程。

参考资源：<https://github.com/rasbt/LLMs-from-scratch>

远程仓库：<https://github.com/minghai678/llm-from-scratch>（私有）

> 仓库只保留训练源码与环境配置；模型权重、训练数据、输出产物与报告均不入库（报告仅保留在本地）。

## 环境

| 项目 | 值 |
| --- | --- |
| Conda 环境 | `llm-scratch`（Python 3.12） |
| PyTorch | 2.14.1+cu130 |
| GPU | NVIDIA RTX 4060 Laptop 8GB（驱动 596.36，支持 CUDA 13.x） |

### 首次安装

```bash
# 1. 创建并激活 conda 环境
conda env create -f environment.yml
conda activate llm-scratch

# 2. 安装 PyTorch CUDA 版 + 其他依赖
pip install -r requirements.txt

# 3. 验证 GPU
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 镜像（可选，国内加速）

```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

> PyTorch 的 CUDA 轮子仍走 `download.pytorch.org`，不受上面的 PyPI 镜像影响。

## 模型规模切换

`src/configs.py` 里有两个预设，训练脚本改一个名字即可切换，其余代码不变：

| 预设 | 结构 | 参数量(总/不含embedding) | 实测显存 |
| --- | --- | --- | --- |
| `30m` | 6L / 6H / 384D | 30.3M / 10.6M | bs8×512 ≈ 3.0 GB |
| `124m` | 12L / 12H / 768D | 124.4M / 85.1M | bs4×1024 ≈ 5.2 GB |

两者 `head_dim` 都是 64、词表与上下文长度一致，所以数据管线、分词器、评测代码可复用；
验证方式是 `python scripts/smoke_test.py`（前向 + 反向 + 生成各跑一遍）。

## 架构变体与消融

配置里留了 4 个开关，默认全是 GPT-2 原味；改一个参数就能训练 LLaMA 式组件：

| 开关 | 取值 | 默认 | 说明 |
| --- | --- | --- | --- |
| `pos_emb` | `learned` / `rope` | `learned` | RoPE 用旋转矩阵编码相对位置，替代可学习位置表（少 0.4M 参数，长度外推更好） |
| `norm` | `layernorm` / `rmsnorm` | `layernorm` | RMSNorm 去掉均值中心化和 bias，少一次减均值 |
| `mlp` | `gelu` / `swiglu` | `gelu` | SwiGLU 门控前馈，隐层 8/3 倍，三矩阵参数量与 GELU 版持平 |
| `tie_embeddings` | `True` / `False` | `True` | 输出头与输入词嵌入共享权重 |

```bash
# 只换位置编码
python scripts/train.py --model 30m --pos-emb rope --run-name 30m-rope

# 三个组件全换（LLaMA 式）
python scripts/train.py --model 124m --pos-emb rope --norm rmsnorm --mlp swiglu

# 一次性跑 5 个 30M 变体（每个 5000 步 ≈ 20.5M tokens，约 9 分钟）
python scripts/ablate.py
```

默认开关组合与历史 checkpoint 完全兼容（state_dict key 不变），旧权重可直接加载。

## 目录结构

```
.
├── data/          # 原始语料与处理后数据（不入库）
├── models/        # 模型权重 / checkpoint（不入库）
├── outputs/       # 训练日志、生成样例、图表（不入库）
├── docs/          # 报告与资料（仅本地保留，不入库）
├── ppt/           # 课程课件原始 PDF（不入库，见 docs/课程资料整理.md）
├── src/           # 源码（configs.py 规模预设、model.py GPT、data.py 数据加载）
├── scripts/       # 语料下载 / 预处理（预训练 + SFT）/ 训练 / 生成 / 绘图 / 冒烟测试
├── bench_train.py # 训练吞吐基准（估算可训规模）
├── check_env.py   # 环境自检
├── environment.yml
└── requirements.txt
```

## 数据准备（TinyStories）

语料：[roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)（CDLA-Sharing-1.0），
英文童话，语法简单，适合小模型从零训练。

```bash
# 1. 下载（多线程 Range 分段，单连接被限速时能到 ~5 MB/s）
python scripts/download_hf.py roneneldan/TinyStories TinyStories-train.txt --threads 24
python scripts/download_hf.py roneneldan/TinyStories TinyStories-valid.txt --threads 8

# 2. 分词 + 打包成 uint16（GPT-2 BPE，每 token 2 字节）
python scripts/prepare_data.py --input data/raw/TinyStories-train.txt --split train
python scripts/prepare_data.py --input data/raw/TinyStories-valid.txt --split val
```

| 产物 | 大小 | 内容 |
| --- | --- | --- |
| `data/raw/TinyStories-train.txt` | 1.79 GiB | 原始文本，故事间以 `<|endoftext|>` 分隔 |
| `data/processed/train.bin` | 885 MiB | **463.8M tokens**，2,119,494 篇文档，4.15 字符/token |
| `data/processed/val.bin` | 9 MiB | 4.7M tokens，21,993 篇文档 |

下载实测 6.6 分钟（平均 4.83 MB/s，24 线程）；分词打包 50 秒（8 进程）。
训练时用 `np.memmap(..., dtype=np.uint16)` 随机取窗口，无需载入内存。

### SFT 数据（指令微调）

预训练只学「续写」，要做「按指令写故事」还得在
[roneneldan/TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct) 上再训一轮。
每个样本是 `Features / Words / Summary` 组成的指令 + `Story:` 后面的正文：

```bash
# 1. 下载（2.48 GB，16 线程约 6 分钟）
python scripts/download_hf.py roneneldan/TinyStoriesInstruct TinyStories-Instruct-train.txt \
    --threads 16 --endpoint https://hf-mirror.com

# 2. 打包成 token + 掩码（只对 Story: 之后的正文算 loss）
python scripts/prepare_sft.py --input data/raw/TinyStories-Instruct-train.txt
```

| 产物 | 大小 | 内容 |
| --- | --- | --- |
| `data/processed/sft_train.bin` | 1.17 GiB | **626.1M tokens**，2,426,863 篇，平均 258 token/篇 |
| `data/processed/sft_train.mask` | 583 MiB | 每 token 一字节，1 = 故事正文（算 loss），0 = 指令（忽略） |
| `data/processed/sft_val.bin` | 24 MiB | 12.8M tokens，49,529 篇 |

指令部分平均 43 token、正文 220 token，**只有 84.5% 的 token 参与 loss**。
`Story:` 有两种排版（同行接正文 / 空一行），脚本已统一处理。

## 训练

```bash
# 冒烟：30M 跑 300 步，约 25 秒，确认 loss 从 10.8 往下降
python scripts/train.py --model 30m --max-iters 300 --batch-size 8 --seq-len 512 --eval-interval 150

# 30M 验证管线：1 万步（41M tokens），约 17 分钟
python scripts/train.py --model 30m --max-iters 10000 --batch-size 8 --seq-len 512

# 124M 正式训练：1 epoch = 113,232 步（463.8M tokens），约 8.3 小时
python scripts/train.py --model 124m --max-iters 113232 --batch-size 4 --grad-accum 8

# 断点续训
python scripts/train.py --model 124m --max-iters 113232 --batch-size 4 --grad-accum 8 \
    --resume models/124m-bs4x8-seq1024/ckpt.pt

# SFT：从预训练权重出发，只对故事正文算 loss（约 1.2 小时，64M tokens）
python scripts/train.py --sft --init models/124m-main/best.pt --model 124m \
    --max-iters 2000 --batch-size 4 --grad-accum 8 --eval-interval 200 --run-name sft-124m

# SFT 到 modern 架构：开关必须与 checkpoint 一致（train.py 会校验并给出提示）
python scripts/train.py --sft --init models/124m-modern/best.pt --model 124m \
    --pos-emb rope --norm rmsnorm --mlp swiglu \
    --max-iters 2000 --batch-size 3 --grad-accum 11 --eval-interval 200 --run-name sft-124m-modern
```

参数说明：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--model` | `30m` | 规模预设，`30m` / `124m` |
| `--batch-size` / `--grad-accum` | 8 / 1 | 单步 micro-batch 与梯度累积，乘积是等效 batch |
| `--seq-len` | 0 | 0 表示用预设的 `block_size` |
| `--max-iters` | 2000 | 总步数；**余弦调度的终点，续训时不要改** |
| `--warmup` | 0 | 0 表示 `max_iters` 的 2% |
| `--lr` | 0 | 0 表示按规模自动选（30m→1e-3，124m→6e-4） |
| `--eval-interval` | 250 | 每 N 步评估一次验证集 + 存盘 + 生成样例 |
| `--resume` | 空 | checkpoint 路径（含优化器，可续训） |
| `--init` | 空 | 只加载权重：SFT 从预训练模型出发时用 |
| `--sft` | 关 | 读 `sft_*.bin/.mask`，只在故事正文上算 loss |

产物（均不入库）：

```
models/<run>/ckpt.pt        # 模型 + 优化器 + 步数 + 配置，可续训
models/<run>/best.pt        # 验证集最优权重
models/<run>/summary.json   # 步数、token 数、参数量、最佳 val_loss、耗时
outputs/logs/<run>/train.jsonl   # 每步 loss / lr / tok/s，评估时追加 val_loss
outputs/samples/<run>/samples.txt # 每次评估生成的一段文本
```

**冒烟实测**（30M，300 步，1.23M tokens，25 秒）：

| 步数 | val_loss | PPL |
| --- | --- | --- |
| 150 | 4.194 | 66.3 |
| 300 | 3.868 | 47.8 |

初始 loss 约 10.8（≈ ln 50257），300 步后已能写出语序基本正确的童话开头，
说明架构、数据管线、学习率调度三者的衔接是通的。

**30M 跑 2000 步**（8.19M tokens，2.9 分钟，48K tok/s）：

| 步数 | 500 | 1000 | 1500 | 2000 |
| --- | --- | --- | --- | --- |
| val_loss | 3.506 | 2.975 | 2.691 | **2.566** |
| PPL | 33.3 | 19.6 | 14.7 | **13.0** |

2000 步时的生成样例已经能保持人物一致、有简单因果（"Lily was sad because she didn't know..."），
验证曲线稳定下降，可以放心放大到 124M。

## 推理与生成

`generate.py` 加载 checkpoint 流式续写；`model.py` 的注意力支持 **KV cache**：
每步只把新 token 送进网络，历史 K/V 缓存复用，数学结果与全量重算一致。

```bash
# 单次生成（temperature=0 时退化为贪心）
python scripts/generate.py --ckpt models/124m-main/ckpt.pt --prompt "Once upon a time" --n 200

# 交互式续写，逐行输入开头
python scripts/generate.py --ckpt models/124m-main/ckpt.pt --interactive

# 对比 KV cache 与全量重算的加速比（同一 seed，输出应完全一致）
python scripts/generate.py --ckpt models/30m-2k/ckpt.pt --n 200 --bench

# 训练进行中想跑推理：加 --device cpu，别和训练抢那 8GB 显存
python scripts/generate.py --ckpt models/30m-2k/ckpt.pt --device cpu
```

**加速实测**（30M，CPU，`--bench`）：

| 生成长度 | 无缓存 | KV cache | 加速比 | 输出一致 |
| --- | --- | --- | --- | --- |
| 32 tokens | 57.1 tok/s | 66.7 tok/s | 1.17× | 是 |
| 200 tokens | 41.5 tok/s | 58.9 tok/s | 1.42× | 是 |

序列越长收益越大（无缓存每次都要重算全部历史）；GPU 上单步开销更小，长文本生成的差距会更明显。

采样支持 `temperature`、`top_k`、`top_p`（nucleus），`--no-cache` 可回退到朴素实现做对照。

## 本地网页 Demo

零第三方依赖（Python 标准库 `http.server`），加载 SFT 后的模型，浏览器里填
`Summary / Words / Features` 就能生成故事：

```bash
python scripts/webapp.py                      # 默认 http://127.0.0.1:7860
```

- 模型只加载一次，KV cache 推理，单条 140 token 约 1 秒（**100–150 tok/s**）；
- 界面带 temperature（0.1–1.4）与长度滑杆，对应报告 §6.3 的三档温度实验；
- 无头截图：`/?auto=1&temp=0.7&n=140` 会先生成再返回完整页面，可直接用
  `msedge --headless=new --screenshot=...` 截（`outputs/figures/demo_t*.png` 即由此生成）。

## 训练曲线

```bash
python scripts/plot_metrics.py                    # 画 outputs/logs 下所有 run
python scripts/plot_metrics.py --runs 124m-main --smooth 50
```

输出 `outputs/figures/loss_curves.png`：左图训练 loss（细线原始值 + 粗线滑动平均），
右图验证 loss。纯 CPU + matplotlib，训练进行中随时可跑；自动找 Windows 中文字体，找不到退回英文标签。

## 常用命令

```bash
conda activate llm-scratch      # 激活环境
conda deactivate                # 退出环境
conda env list                  # 查看所有环境
git status                      # 查看改动
python check_env.py             # 环境自检（GPU/算力）
python scripts/eval_adherence.py --ckpts models/sft-124m/best.pt models/sft-124m-modern/best.pt \n    --labels "基线+SFT" "modern+SFT"   # 指令遵循度（关键词召回/格式/长度）
```

## 环境验证结果（2026-11-03）

```
Python      : 3.12.16  (D:\miniconda\envs\llm-scratch\python.exe)
PyTorch     : 2.14.1+cu130  (编译时 CUDA 13.0)
CUDA 可用   : True
GPU         : NVIDIA GeForce RTX 4060 Laptop GPU  (8.0 GB, 算力 8.9)
4096x4096 矩阵乘: 22.3 ms/次  ≈ 6.2 TFLOPS (FP32)
```

## 训练规模评估（2026-11-04 实测）

用 `bench_train.py` 在 bf16 + AdamW 下实测（seq=1024，除非注明）：

| 模型 | 层/头/维 | batch×seq | 吞吐 | 峰值显存 | 1e8 tokens | 5e8 tokens |
| --- | --- | --- | --- | --- | --- | --- |
| 30M | 6/6/384 | 8×512 | 40.6k tok/s | 3.0 GB | 41 min | 3.4 h |
| **124M（GPT-2 small）** | 12/12/768 | 4×1024 | **15.6k tok/s** | 5.2 GB | **1.8 h** | **8.9 h** |
| 124M | 12/12/768 | 8×512 | 16.0k tok/s | 5.2 GB | 1.7 h | 8.7 h |
| 254M | 16/16/1024 | 2×1024 | 6.8k tok/s | 5.6 GB | 4.1 h | 20.6 h |
| 355M | 24/16/1024 | 2×1024 | 35 tok/s（显存换页） | 7.5 GB+ | — | — |

结论：**8 GB 显存下 0.1B（124M）是甜点**——单步 4×1024 只占 5.2 GB，剩余空间留给梯度累积；
0.35B 起会溢出到共享内存，速度掉两个数量级。

- 有效批量靠梯度累积获得：micro-batch 4 × 累积 8 = 有效 batch 32（≈32k tokens/step）。
- 训练前关掉吃显存的桌面程序（浏览器、游戏启动器），可多出 0.5–1 GB。

## 分析脚本与可复现实验（2026-11 新增）

报告里的每个数字都能用下面的脚本重算；`scripts/run_*.sh` 是串行编排，GPU 忙时可直接改参数单独跑。

```bash
# 配对评估：同一组验证 batch 上逐 batch 配对 t 检验（不是比两个 best_val）
python scripts/eval_paired.py --ckpts models/124m-main/best.pt models/124m-modern/best.pt \
    --labels 基线 modern --out outputs/paired_124m.json
python scripts/eval_paired.py --ckpts models/ablate-baseline/best.pt models/ablate-rope/best.pt \
    models/ablate-rmsnorm/best.pt models/ablate-swiglu/best.pt models/ablate-modern/best.pt \
    --labels baseline RoPE RMSNorm SwiGLU modern --out outputs/paired_ablation.json
python scripts/eval_paired.py --sft --ckpts models/sft-124m/best.pt models/sft-124m-modern/best.pt \
    --labels 基线+SFT modern+SFT --out outputs/paired_sft.json

# 等墙钟：从 train.jsonl 的 tok/s 积分重建墙钟，导出 outputs/isotime.json
python scripts/analyze_isotime.py

# 训练口径吞吐/显存基准（bs × grad_accum，20 次真实更新）
python scripts/bench_train_step.py --configs baseline modern --batch-size 2 --grad-accum 16

# 依从性：逐条 JSON + McNemar 精确检验（8 prompt × 10 seed）
python scripts/eval_adherence.py --ckpts models/sft-124m/best.pt models/sft-124m-modern/best.pt \
    --labels "基线+SFT" "modern+SFT" --seeds 1 2 3 4 5 6 7 8 9 10 --out outputs/adherence.json
python scripts/analyze_adherence.py

# 2×2 因子实验：30M 跑 27k 步（3.7 token/参数）与 124M 跑 2.6k 步（0.68）
bash scripts/run_factorial.sh
python scripts/analyze_factorial.py   # 2x2 表与交互项
python scripts/plot_factorial.py      # -> fig8_factorial.png
# 30M 消融补 seed 1/2，给误差棒
bash scripts/run_seeds.sh && python scripts/aggregate_seeds.py

# 控制格：124M 跑 2,048 万 token、seq 512，与 30M@0.68 同 token 同步数、只变规模
bash scripts/run_control.sh

# 解码参数扫描：温度 0.3/0.7/0.8/1.0 与 top-p 0.9（8 prompt × 10 seed）
python scripts/eval_decoding.py        # -> outputs/decoding.json
python scripts/analyze_decoding.py     # 逐设置配对：关键词 McNemar、d2 配对差

# 逐位置验证损失：收益集中在长距离位置还是均匀分布
python scripts/analyze_position.py     # -> outputs/position_loss.json

# 汇总 models/*/summary.json，生成附录 F 的运行清单
python scripts/make_run_table.py       # -> outputs/run_table.md

# 打包提交用源码（不含数据、权重与训练日志）
python scripts/make_source_zip.py      # -> outputs/作业三_源代码.zip

# 出图与 PDF（Markdown → HTML → Edge headless 打印，MathJax 走 CDN）
python scripts/plot_report_figures.py
python scripts/build_report_pdf.py      # -> outputs/报告正文.pdf
```

依赖：配对评估与统计只用 numpy/scipy；PDF 需要 markdown（`pip install markdown`）与 Edge。

## 参考资料

课程课件的逐章索引、页码定位和"与作业三的对应关系"见 [docs/课程资料整理.md](docs/课程资料整理.md)（`ppt/` 下 5 章 11 个文件，657 页）。

其中与本题最相关的是 `ppt/5、多模态大模型技术/5.1 - Transformer与大语言模型技术.pdf`（Transformer 结构 p2–34、大语言模型训练 p36–70、LoRA p71）。

训练背后的完整数学推导（目标函数、注意力、反向传播、初始化、AdamW、混合精度、采样）
见 [docs/训练数学原理.md](docs/训练数学原理.md)，每一节都标注了对应的代码行号。

## 编辑器 / IDE

PyCharm、VS Code 中把手动指定解释器为：

```
D:\miniconda\envs\llm-scratch\python.exe
```

**git-bash 用户**：若 `conda activate` 报 `UnicodeDecodeError`，先执行 `chcp.com 65001` 再激活（PowerShell / CMD 无此问题）。