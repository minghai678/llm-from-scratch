"""冒烟测试：确认 30M / 124M 两套配置都能前向、反向、生成。

用法（在项目根目录）：
    D:\\miniconda\\envs\\llm-scratch\\python.exe scripts\\smoke_test.py
"""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.configs import describe, get_config        # noqa: E402
from src.model import build_model                   # noqa: E402


def smoke(name: str, bs: int = 2, seq: int = 256) -> None:
    cfg = get_config(name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg).to(device)
    total, non_emb = model.num_params(), model.num_params(non_embedding=True)
    print(f"[{name:>4}] {describe(cfg)}")
    print(f"       参数 {total/1e6:.1f}M（含 embedding）/ {non_emb/1e6:.1f}M（不含）")

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    x = torch.randint(0, cfg.vocab_size, (bs, seq), device=device)
    y = torch.randint(0, cfg.vocab_size, (bs, seq), device=device)
    opt = model.configure_optimizers(weight_decay=0.1, lr=6e-4)

    for step in range(3):
        t0 = time.time()
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        dt = time.time() - t0
        print(f"       step {step}: loss {loss.item():.4f}  {dt*1000:.0f} ms/step")

    out = model.generate(x[:1, :16], max_new_tokens=8, temperature=0.8, top_k=50)
    print(f"       生成形状 {tuple(out.shape)}  最终 loss {loss.item():.4f}")
    if device == "cuda":
        print(f"       峰值显存 {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
    print()


if __name__ == "__main__":
    torch.manual_seed(0)
    for name in ("30m", "124m"):
        smoke(name)
    print("两套配置均可用：切换只需改 get_config(\"30m\") -> get_config(\"124m\")")
