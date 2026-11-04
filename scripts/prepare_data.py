"""把纯文本语料切成 token 序列，打包成 uint16 二进制文件。

产物：
    data/processed/<split>.bin   每个 token 占 2 字节（GPT-2 词表 50257 < 65536）
    data/processed/<split>.meta.json  记录 token 数、文档数、词表等

训练时用 np.memmap 随机取窗口，不需要把整个文件读进内存。

用法（在项目根目录）：
    python scripts/prepare_data.py --input data/raw/TinyStories-train.txt --split train
    python scripts/prepare_data.py --input data/raw/TinyStories-valid.txt --split val
    # 只取前 5000 万 token 做快速实验：
    python scripts/prepare_data.py --input ... --split train --max-tokens 50000000
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import tiktoken

EOT = "<|endoftext|>"


def encode_segment(args: tuple[str, int, int, str, int]) -> tuple[int, int, int]:
    """把 [start, end) 字节区间编码成 uint16 写入 tmp 文件。

    返回 (tmp 路径序号, token 数, 文档数)——顺序由主进程拼接时保证。
    """
    path, start, end, tmp_path, eot_id = args
    enc = tiktoken.get_encoding("gpt2")
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8", errors="ignore")

    ids: list[int] = []
    docs = 0
    for doc in text.split(EOT):
        doc = doc.strip()
        if not doc:
            continue
        ids.extend(enc.encode_ordinary(doc))
        ids.append(eot_id)
        docs += 1

    arr = np.asarray(ids, dtype=np.uint16)
    arr.tofile(tmp_path)
    return 0, int(arr.size), docs


def split_points(path: Path, parts: int) -> list[int]:
    """按行边界把文件切成 parts 段，返回每段起始字节偏移（首尾必含 0 与文件末尾）。"""
    size = path.stat().st_size
    bounds = [0]
    with open(path, "rb") as f:
        for i in range(1, parts):
            f.seek(size * i // parts)
            f.readline()                 # 丢弃半行，保证从完整行开始
            pos = f.tell()
            if pos > bounds[-1]:
                bounds.append(pos)
    bounds.append(size)
    return bounds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="原始 txt 路径")
    ap.add_argument("--split", default="train", help="输出文件名（train/val/...）")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--max-tokens", type=int, default=0, help="截断到前 N 个 token（0=不截断）")
    args = ap.parse_args()

    src = Path(args.input)
    if not src.exists():
        sys.exit(f"找不到输入文件：{src}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_bin = out_dir / f"{args.split}.bin"

    enc = tiktoken.get_encoding("gpt2")
    eot_id = enc.eot_token
    assert enc.n_vocab <= 65536, "词表超过 uint16 范围"

    t0 = time.time()
    bounds = split_points(src, args.workers)
    tmp_files = [out_dir / f".{args.split}.part{i}.tmp" for i in range(len(bounds) - 1)]

    jobs = [(str(src), bounds[i], bounds[i + 1], str(tmp_files[i]), eot_id)
            for i in range(len(bounds) - 1)]
    print(f"编码 {src.name}（{src.stat().st_size/2**20:.0f} MiB）→ {len(jobs)} 段，{args.workers} 进程")

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        results = pool.map(encode_segment, jobs)

    total_tokens = 0
    docs = 0
    with open(out_bin, "wb") as dst:
        for tmp in tmp_files:
            with open(tmp, "rb") as f:
                shutil.copyfileobj(f, dst, length=1 << 22)
            total_tokens += tmp.stat().st_size // 2
            tmp.unlink()
    docs = sum(r[2] for r in results)

    if args.max_tokens and total_tokens > args.max_tokens:
        with open(out_bin, "r+b") as f:
            f.truncate(args.max_tokens * 2)
        total_tokens = args.max_tokens
        docs = -1                           # 截断后文档数不再精确

    meta = {
        "source": str(src),
        "encoding": "gpt2",
        "vocab_size": enc.n_vocab,
        "dtype": "uint16",
        "tokens": total_tokens,
        "documents": docs,
        "chars_per_token": round(src.stat().st_size / total_tokens, 3) if total_tokens else None,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / f"{args.split}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"完成：{out_bin}  {total_tokens/1e6:.1f}M tokens  "
          f"{out_bin.stat().st_size/2**20:.0f} MiB  用时 {meta['seconds']}s  "
          f"（{meta['chars_per_token']} 字符/token）")


if __name__ == "__main__":
    main()
