# 作业三：从零构建大模型

搭建一个小参数量的 GPT 类大语言模型，完成 **模型架构 → 预训练 → 微调 → 推理** 全流程。

参考资源：<https://github.com/rasbt/LLMs-from-scratch>

远程仓库：<https://github.com/minghai678/llm-from-scratch>（私有）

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

## 目录结构

```
.
├── data/          # 原始语料与处理后数据（不入库）
├── models/        # 模型权重 / checkpoint（不入库）
├── outputs/       # 训练日志、生成样例、图表（不入库）
├── docs/          # 文档（课程资料索引、报告草稿）
├── ppt/           # 课程课件原始 PDF（不入库，见 docs/课程资料整理.md）
├── src/           # 源码（configs.py 模型规模预设、model.py GPT 实现）
├── scripts/       # 语料下载 / 预处理 / 冒烟测试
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

## 常用命令

```bash
conda activate llm-scratch      # 激活环境
conda deactivate                # 退出环境
conda env list                  # 查看所有环境
git status                      # 查看改动
python check_env.py             # 环境自检（GPU/算力）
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
