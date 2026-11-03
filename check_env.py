"""环境自检：确认 conda 环境、PyTorch CUDA 版本与 GPU 是否可用。

用法： python check_env.py
"""

import platform
import sys
import time

import torch


def main() -> int:
    print(f"Python      : {sys.version.split()[0]}  ({sys.executable})")
    print(f"操作系统    : {platform.platform()}")
    print(f"PyTorch     : {torch.__version__}  (编译时 CUDA {torch.version.cuda})")
    print(f"CUDA 可用   : {torch.cuda.is_available()}")
    print(f"设备数量    : {torch.cuda.device_count()}")

    if not torch.cuda.is_available():
        print("\n[!] CUDA 不可用：确认安装的是 cuXXX 版本的 torch。")
        return 1

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU         : {props.name}")
    print(f"显存        : {props.total_memory / 1024**3:.1f} GB")
    print(f"算力 (cap)  : {props.major}.{props.minor}")

    # 简单矩阵乘法基准
    n = 4096
    a = torch.randn(n, n, device=dev)
    b = torch.randn(n, n, device=dev)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        c = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / 10

    tflops = 2 * n**3 / dt / 1e12
    print(f"\n{n}x{n} 矩阵乘: {dt * 1e3:.2f} ms/次  ≈ {tflops:.1f} TFLOPS (FP32)")
    print(f"结果校验    : {torch.isfinite(c).all().item()}")
    print("\n[OK] GPU 环境就绪")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
