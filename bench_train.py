"""训练吞吐基准：估算本机可训模型规模与耗时。

用法: python bench_train.py [--n-layer 12] [--n-head 12] [--n-embd 768] [--bs 4] [--seq 1024]

原理：训练每 token 约需 6N FLOPs（N 为参数量），据此把吞吐换算成 TFLOPS 与预估训练时长。
"""

import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.c_attn(x).split(c, dim=2)
        q = q.view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        k = k.view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        v = v.view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(b, t, c))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd)
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab: int, seq: int, n_layer: int, n_head: int, n_embd: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, n_embd)
        self.pos_emb = nn.Embedding(seq, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

    def forward(self, idx):
        b, t = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(t, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-layer", type=int, default=12)
    ap.add_argument("--n-head", type=int, default=12)
    ap.add_argument("--n-embd", type=int, default=768)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--vocab", type=int, default=50257)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "off"])
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(0)
    model = GPT(args.vocab, args.seq, args.n_layer, args.n_head, args.n_embd).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "off": None}[args.amp]
    scaler = torch.amp.GradScaler("cuda") if args.amp == "fp16" else None

    x = torch.randint(0, args.vocab, (args.bs, args.seq), device=dev)
    y = torch.randint(0, args.vocab, (args.bs, args.seq), device=dev)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(args.warmup + args.steps):
        if step == args.warmup:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, args.vocab), y.view(-1))
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / args.steps

    peak = torch.cuda.max_memory_allocated() / 1024**3
    tokens_per_step = args.bs * args.seq
    tok_s = tokens_per_step / dt
    flops = 6 * n_params * tok_s

    print(
        f"{n_params/1e6:6.1f}M params | {args.n_layer}L {args.n_head}H {args.n_embd}D | "
        f"bs={args.bs} seq={args.seq} {args.amp}"
    )
    print(
        f"  step {dt*1000:7.1f} ms | {tok_s:7.0f} tok/s | "
        f"{flops/1e12:5.1f} TFLOPS | peak VRAM {peak:.2f} GB"
    )
    for tokens in (1e8, 5e8, 2e9):
        hours = tokens / tok_s / 3600
        print(f"    {tokens/1e9:.2f}B tokens -> {hours:6.1f} h ({hours*60:6.0f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
