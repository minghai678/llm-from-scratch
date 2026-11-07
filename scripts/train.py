"""训练主脚本：在 TinyStories 上预训练 GPT。

    # 冒烟（约 1 分钟）
    python scripts/train.py --model 30m --max-iters 300 --eval-interval 150

    # 30M 验证管线（约 20 分钟）
    python scripts/train.py --model 30m --max-iters 10000

    # 124M 正式训练（1 epoch ≈ 8.3 小时）
    python scripts/train.py --model 124m --max-iters 113232 --batch-size 4 --grad-accum 8

    # 断点续训
    python scripts/train.py --model 124m --resume models/<run>/ckpt.pt

设计要点：
- 学习率：线性 warmup + 余弦退火到 base_lr 的 10%
- 梯度累积：loss 除以累积步数，与真实大 batch 的梯度等价
- 混合精度：bf16 autocast（无需 GradScaler，指数范围同 fp32）
- 评估：固定起点（均匀铺满整个验证集），保证每次评估可比
- checkpoint：保存模型 + 优化器 + 步数 + 配置，支持中断续训
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.configs import describe, get_config        # noqa: E402
from src.data import SFTDataset, TokenDataset      # noqa: E402
from src.model import build_model                   # noqa: E402

PROMPT = "Once upon a time, there was a little girl named"


# ---------------------------------------------------------------- 学习率
def lr_at(step: int, warmup: int, max_iters: int, base_lr: float, min_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    if step >= max_iters:
        return min_lr
    ratio = (step - warmup) / max(max_iters - warmup, 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * ratio))


# ---------------------------------------------------------------- 评估
@torch.no_grad()
def evaluate(model, val: TokenDataset, args, device: str, amp: bool, offsets) -> float:
    model.eval()
    losses = []
    for i in range(args.eval_batches):
        sel = offsets[i * args.batch_size:(i + 1) * args.batch_size]
        if len(sel) == 0:
            break
        x, y = val.get_batch_at(sel)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def write_sample(model, device: str, amp: bool, path: Path, step: int,
                 n_tokens: int = 80, temperature: float = 0.8, top_k: int = 50) -> str:
    enc = tiktoken.get_encoding("gpt2")
    ids = torch.tensor([enc.encode_ordinary(PROMPT)], dtype=torch.long, device=device)
    model.eval()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
        out = model.generate(ids, max_new_tokens=n_tokens, temperature=temperature, top_k=top_k)
    model.train()
    text = enc.decode(out[0].tolist())
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"\n===== step {step} =====\n{text}\n")
    return text


# ---------------------------------------------------------------- checkpoint
def save_ckpt(path: Path, model, opt, step: int, cfg, args, best_val: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "step": step,
        "cfg": cfg.to_dict(),
        "args": vars(args),
        "best_val": best_val,
    }, tmp)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="TinyStories 预训练")
    ap.add_argument("--model", default="30m", choices=["30m", "124m"], help="规模预设")
    ap.add_argument("--batch-size", type=int, default=8, help="单步 micro-batch")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=0, help="0 表示用预设的 block_size")
    ap.add_argument("--max-iters", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=0, help="0 表示 max_iters 的 2%")
    ap.add_argument("--lr", type=float, default=0.0, help="0 表示按规模自动选")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="models")
    ap.add_argument("--run-name", default="")
    ap.add_argument("--resume", default="", help="checkpoint 路径（含优化器，可续训）")
    ap.add_argument("--init", default="", help="只加载权重（如从预训练模型开始 SFT）")
    ap.add_argument("--sft", action="store_true",
                    help="用 sft_train.bin/.mask（只对故事正文算 loss）")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    # —— 结构消融开关（默认 GPT-2 原味）——
    ap.add_argument("--pos-emb", default="learned", choices=["learned", "rope"])
    ap.add_argument("--norm", default="layernorm", choices=["layernorm", "rmsnorm"])
    ap.add_argument("--mlp", default="gelu", choices=["gelu", "swiglu"])
    ap.add_argument("--no-tie", action="store_true", help="输出头与词嵌入不共享")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device = args.device
    amp = device == "cuda"

    cfg = get_config(args.model, dropout=args.dropout, pos_emb=args.pos_emb,
                     norm=args.norm, mlp=args.mlp, tie_embeddings=not args.no_tie)
    if args.seq_len:
        cfg.block_size = args.seq_len
    if args.warmup == 0:
        args.warmup = max(100, int(args.max_iters * 0.02))
    if args.lr == 0.0:
        if args.sft:
            args.lr = 1e-4
        else:
            args.lr = 1e-3 if args.model == "30m" else 6e-4
    min_lr = args.lr * args.min_lr_ratio

    base_run = f"{args.model}-bs{args.batch_size}x{args.grad_accum}-seq{cfg.block_size}"
    tag = cfg.variant()
    run = args.run_name or (f"{base_run}-{tag}" if tag else base_run)
    out_dir = Path(args.out_dir) / run
    log_dir = Path("outputs/logs") / run
    sample_dir = Path("outputs/samples") / run
    for d in (out_dir, log_dir, sample_dir):
        d.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "train.jsonl"
    samples_path = sample_dir / "samples.txt"

    if args.sft:
        train_data = SFTDataset(f"{args.data_dir}/sft_train.bin",
                                f"{args.data_dir}/sft_train.mask", cfg.block_size, device)
        val_data = SFTDataset(f"{args.data_dir}/sft_val.bin",
                              f"{args.data_dir}/sft_val.mask", cfg.block_size, device)
    else:
        train_data = TokenDataset(f"{args.data_dir}/train.bin", cfg.block_size, device)
        val_data = TokenDataset(f"{args.data_dir}/val.bin", cfg.block_size, device)
    val_offsets = val_data.eval_offsets(args.eval_batches * args.batch_size)

    model = build_model(cfg).to(device)
    opt = model.configure_optimizers(
        weight_decay=args.weight_decay, lr=args.lr, betas=(args.beta1, args.beta2))

    start_step, best_val = 0, float("inf")
    if args.init:
        # 只取权重：整个 ckpt 里的优化器状态有 1.5GB，map_location=cuda 会直接占满显存
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        was = ck.get("cfg", {})
        diff = [k for k in ("pos_emb", "norm", "mlp", "tie_embeddings")
                if k in was and getattr(cfg, k) != was[k]]
        if diff:
            raise SystemExit(
                "checkpoint 架构与当前配置不一致：" +
                ", ".join(f"{k}={getattr(cfg, k)!r}（应为 {was[k]!r}）" for k in diff) +
                "\n请补上对应开关，例如 --pos-emb rope --norm rmsnorm --mlp swiglu")
        model.load_state_dict(ck["model"])
        print(f"从 {args.init} 初始化权重（该 checkpoint 训到 step {ck.get('step', 0)}）")
        del ck
        if device == "cuda":
            torch.cuda.empty_cache()
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start_step, best_val = ckpt["step"], ckpt.get("best_val", float("inf"))
        saved_iters = ckpt.get("args", {}).get("max_iters")
        if saved_iters != args.max_iters:
            print(f"[警告] checkpoint 的 max_iters={saved_iters}，当前 {args.max_iters}；"
                  f"余弦调度会以当前值为准，必要时请保持一致")
        print(f"从 {args.resume} 恢复：step {start_step}，best_val {best_val:.4f}")
        del ckpt

    tokens_per_step = args.batch_size * cfg.block_size * args.grad_accum
    total_tokens = tokens_per_step * args.max_iters
    print(f"模型 {describe(cfg)}  {model.num_params()/1e6:.1f}M 参数")
    print(f"设备 {device}  bf16={'on' if amp else 'off'}  "
          f"每步 {tokens_per_step/1024:.0f}K tokens（等效 batch），"
          f"共 {total_tokens/1e6:.0f}M tokens")
    print(f"lr {args.lr:g} -> {min_lr:g}，warmup {args.warmup} 步，日志 {log_path}\n")

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    t_start, t_last = time.time(), time.time()
    tokens_since = 0
    model.train()

    step = start_step
    try:
        for step in range(start_step, args.max_iters):
            lr = lr_at(step, args.warmup, args.max_iters, args.lr, min_lr)
            for g in opt.param_groups:
                g["lr"] = lr

            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for _ in range(args.grad_accum):
                x, y = train_data.get_batch(args.batch_size, gen)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                    _, loss = model(x, y)
                (loss / args.grad_accum).backward()
                loss_sum += loss.item() / args.grad_accum
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            tokens_since += tokens_per_step
            if step % args.log_interval == 0 or step == args.max_iters - 1:
                now = time.time()
                tok_s = tokens_since / max(now - t_last, 1e-9)
                tokens_since = 0
                t_last = now
                mem = torch.cuda.max_memory_allocated() / 2**30 if amp else 0.0
                print(f"step {step:6d}/{args.max_iters}  loss {loss_sum:.4f}  "
                      f"lr {lr:.2e}  {tok_s/1000:5.1f}K tok/s  "
                      f"{now - t_start:7.1f}s  vram {mem:.1f}G")
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "loss": round(loss_sum, 5),
                                        "lr": lr, "tok_s": round(tok_s)}) + "\n")

            if (step + 1) % args.eval_interval == 0 or step == args.max_iters - 1:
                val_loss = evaluate(model, val_data, args, device, amp, val_offsets)
                ppl = math.exp(min(val_loss, 20))
                print(f"  [eval] step {step+1}  val_loss {val_loss:.4f}  ppl {ppl:.1f}")
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step + 1, "val_loss": round(val_loss, 5),
                                        "ppl": round(ppl, 2)}) + "\n")
                if val_loss < best_val:
                    best_val = val_loss
                    save_ckpt(out_dir / "best.pt", model, opt, step + 1, cfg, args, best_val)
                save_ckpt(out_dir / "ckpt.pt", model, opt, step + 1, cfg, args, best_val)
                text = write_sample(model, device, amp, samples_path, step + 1)
                print(f"  [sample] {text[:150]}...\n")
    except KeyboardInterrupt:
        print("\n收到中断，保存 checkpoint …")
        save_ckpt(out_dir / "ckpt.pt", model, opt, step, cfg, args, best_val)

    save_ckpt(out_dir / "ckpt.pt", model, opt, min(step + 1, args.max_iters), cfg, args, best_val)
    meta = {
        "model": args.model, "config": cfg.to_dict(), "params": model.num_params(),
        "params_non_embedding": model.num_params(non_embedding=True),
        "steps": args.max_iters, "tokens_per_step": tokens_per_step,
        "total_tokens": total_tokens, "best_val_loss": round(best_val, 5),
        "best_ppl": round(math.exp(min(best_val, 20)), 2),
        "minutes": round((time.time() - t_start) / 60, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(f"\n训练结束：best val_loss {best_val:.4f}  "
          f"用时 {(time.time()-t_start)/60:.1f} 分钟\n权重 {out_dir/'ckpt.pt'}")


if __name__ == "__main__":
    main()
