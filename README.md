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

## 目录结构

```
.
├── data/          # 原始语料与处理后数据（不入库）
├── models/        # 模型权重 / checkpoint（不入库）
├── outputs/       # 训练日志、生成样例、图表（不入库）
├── src/           # 源码
├── environment.yml
└── requirements.txt
```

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

## 编辑器 / IDE

PyCharm、VS Code 中把手动指定解释器为：

```
D:\miniconda\envs\llm-scratch\python.exe
```

**git-bash 用户**：若 `conda activate` 报 `UnicodeDecodeError`，先执行 `chcp.com 65001` 再激活（PowerShell / CMD 无此问题）。
