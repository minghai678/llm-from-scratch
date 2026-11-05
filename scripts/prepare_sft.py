"""把 TinyStories-Instruct 转成 SFT 用的 token 流 + 损失掩码。

原始文件每个样本长这样（字段多少不一，但都以 "Story:" 行分界）：

    Features: Dialogue
    Words: quit, oak, gloomy
    Summary: Sara 和 Ben 在公园玩……
    Story:

    Sara and Ben were playing in the park. ...

SFT 只对 "Story:" 之后的故事正文（加一个结束符）计算 loss，
前面的指令部分 mask 掉（mask=0），这样模型学到的是
「按给定约束写故事」，而不是把约束原样复述一遍。

产出（uint16 token + uint8 mask，训练时随机窗口取用）：

    data/processed/sft_train.bin / .mask / .meta.json
    data/processed/sft_val.bin   / .mask / .meta.json

用法：
    python scripts/prepare_sft.py --input data/raw/TinyStories-Instruct-train.txt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import tiktoken

EOT = 50256
FLUSH_TOKENS = 32 << 20          # 每 32M token 落一次盘，控制内存
STORY_RE = re.compile(r"(?m)^Story:")


def iter_examples(path: Path):
    """按 <|endoftext|> 切样本；逐行读，2.6 GB 文件也不会吃满内存。"""
    buf: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "<|endoftext|>" in line:
                buf.append(line.split("<|endoftext|>")[0])
                text = "".join(buf)
                if text.strip():
                    yield text
                buf = []
            else:
                buf.append(line)
        if buf:
            text = "".join(buf)
            if text.strip():
                yield text


def split_prompt(text: str) -> tuple[str, str]:
    """在「Story:」处切分：冒号前（含冒号）是指令，冒号后是故事正文。

    注意两种排版都有：多数样本 "Story:" 后面直接跟正文（同一行），
    也有 "Story:" 单独一行、空一行再写正文；用 lstrip 统一处理。
    """
    m = STORY_RE.search(text)
    if not m:
        return "", text.strip()
    return text[:m.end()], text[m.end():].lstrip()


class ChunkWriter:
    def __init__(self, tok_path: Path, mask_path: Path):
        self.f_tok = open(tok_path, "wb")
        self.f_mask = open(mask_path, "wb")
        self.tok_buf: list[np.ndarray] = []
        self.mask_buf: list[np.ndarray] = []
        self.pending = 0
        self.tokens = 0
        self.loss_tokens = 0
        self.docs = 0

    def add(self, ids: list[int], mask: np.ndarray) -> None:
        self.tok_buf.append(np.asarray(ids, dtype=np.uint16))
        self.mask_buf.append(mask.astype(np.uint8))
        self.pending += len(ids)
        self.tokens += len(ids)
        self.loss_tokens += int(mask.sum())
        self.docs += 1
        if self.pending >= FLUSH_TOKENS:
            self.flush()

    def flush(self) -> None:
        if not self.tok_buf:
            return
        np.concatenate(self.tok_buf).tofile(self.f_tok)
        np.concatenate(self.mask_buf).tofile(self.f_mask)
        self.tok_buf, self.mask_buf, self.pending = [], [], 0

    def close(self) -> None:
        self.flush()
        self.f_tok.close()
        self.f_mask.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw/TinyStories-Instruct-train.txt")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--val-every", type=int, default=50,
                    help="每 N 个样本留 1 个做验证集")
    ap.add_argument("--max-tokens", type=int, default=0, help="0 表示不截断")
    args = ap.parse_args()

    src = Path(args.input)
    if not src.exists():
        raise SystemExit(f"找不到 {src}，先跑 scripts/download_hf.py")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    enc = tiktoken.get_encoding("gpt2")
    writers = {
        "train": ChunkWriter(out / "sft_train.bin", out / "sft_train.mask"),
        "val": ChunkWriter(out / "sft_val.bin", out / "sft_val.mask"),
    }
    stats = {k: {"tokens": 0, "loss_tokens": 0, "docs": 0} for k in writers}

    t0 = time.time()
    total = 0
    for i, text in enumerate(iter_examples(src)):
        prompt, story = split_prompt(text)
        if len(story) < 20:
            continue
        pids = enc.encode_ordinary(prompt)
        sids = enc.encode_ordinary(story)
        ids = pids + sids + [EOT]
        mask = np.zeros(len(ids), dtype=np.uint8)
        mask[len(pids):] = 1
        split = "val" if i % args.val_every == 0 else "train"
        writers[split].add(ids, mask)
        total += len(ids)
        if total % (50 << 20) < len(ids):
            print(f"  {total/1e6:6.1f}M tokens  {time.time()-t0:5.1f}s", flush=True)
        if args.max_tokens and total >= args.max_tokens:
            break

    for k, w in writers.items():
        w.close()
        stats[k] = {"tokens": w.tokens, "loss_tokens": w.loss_tokens, "docs": w.docs}
        meta = {
            "split": k, "source": src.name, "tokenizer": "gpt2",
            "dtype": "uint16", "tokens": w.tokens, "loss_tokens": w.loss_tokens,
            "docs": w.docs,
            "avg_tokens_per_doc": round(w.tokens / max(w.docs, 1), 1),
            "loss_ratio": round(w.loss_tokens / max(w.tokens, 1), 4),
        }
        (out / f"sft_{k}.meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    dt = time.time() - t0
    print(f"\n完成：{dt/60:.1f} 分钟")
    for k, s in stats.items():
        print(f"  {k:5s}: {s['tokens']/1e6:7.2f}M tokens, {s['docs']:7d} 篇, "
              f"loss 占比 {s['loss_tokens']/max(s['tokens'],1):.1%}")
    print(f"  编码速度：{total/1e6/dt:.2f}M tokens/s")


if __name__ == "__main__":
    main()
