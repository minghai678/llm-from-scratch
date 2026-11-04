"""HuggingFace 大文件多线程下载器（国内单连接被限速时用）。

原理：HTTP Range 请求把文件切成固定大小的块，多线程并发拉取，每个线程
各自重试；进度记在 `<file>.part.json` 里，中断后重跑会跳过已完成的块。

用法（在项目根目录）：
    python scripts/download_hf.py roneneldan/TinyStories TinyStories-valid.txt
    python scripts/download_hf.py roneneldan/TinyStories TinyStories-train.txt --threads 16
    python scripts/download_hf.py <repo> <file> --repo-type dataset --out data/raw

可选环境变量：HF_ENDPOINT（默认 https://huggingface.co，国内可设 https://hf-mirror.com）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CHUNK = 8 << 20          # 8 MB
RETRIES = 6
TIMEOUT = 60


def build_url(repo: str, filename: str, repo_type: str, endpoint: str) -> str:
    prefix = "" if repo_type == "model" else f"{repo_type}s/"
    return f"{endpoint.rstrip('/')}/{prefix}{repo}/resolve/main/{filename}"


def probe(url: str) -> int:
    """返回文件总字节数，同时确认服务端支持 Range。"""
    req = urllib.request.Request(url, method="GET", headers={
        "Range": "bytes=0-0", "User-Agent": "corpus-dl/1.0", "Accept-Encoding": "identity",
    })
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        if r.status == 206:
            return int(r.headers["Content-Range"].split("/")[-1])
        length = r.headers.get("Content-Length")
    if not length:
        raise RuntimeError("服务端未返回 Content-Length，且不支持 Range")
    return int(length)


def fetch_range(url: str, start: int, end: int) -> bytes:
    last_err: Exception | None = None
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(url, headers={
                "Range": f"bytes={start}-{end}",
                "User-Agent": "corpus-dl/1.0",
                "Accept-Encoding": "identity",
            })
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
            last_err = RuntimeError(f"块 {start}-{end} 长度不符：{len(data)}")
        except Exception as e:                     # 网络抖动：退避后重试
            last_err = e
        time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"块 {start}-{end} 重试 {RETRIES} 次仍失败：{last_err}")


def download(url: str, dest: Path, threads: int) -> None:
    total = probe(url)
    if dest.exists() and dest.stat().st_size == total:
        print(f"已存在且大小一致，跳过：{dest} ({total/2**30:.2f} GB)")
        return

    part = dest.with_suffix(dest.suffix + ".part")
    state = part.with_suffix(part.suffix + ".json")
    done: set[int] = set()
    if part.exists() and state.exists():
        try:
            done = set(json.loads(state.read_text())["done"])
            print(f"断点续传：已有 {len(done)} 块")
        except Exception:
            done = set()

    chunk_starts = list(range(0, total, CHUNK))
    todo = [s for s in chunk_starts if s not in done]

    dest.parent.mkdir(parents=True, exist_ok=True)
    if not part.exists():
        part.touch()
    with open(part, "r+b") as f:
        f.truncate(total)                          # 预分配，避免边写边扩

    lock = threading.Lock()
    finished = [len(done)]
    bytes_done = [min(len(done) * CHUNK, total)]
    t0 = time.time()
    last_print = [0.0]

    def save_state() -> None:
        tmp = state.with_suffix(".tmp")
        tmp.write_text(json.dumps({"size": total, "done": sorted(done)}))
        tmp.replace(state)

    def worker(start: int) -> None:
        end = min(start + CHUNK - 1, total - 1)
        data = fetch_range(url, start, end)
        with lock:
            with open(part, "r+b") as f:
                f.seek(start)
                f.write(data)
            done.add(start)
            finished[0] += 1
            bytes_done[0] += len(data)
            if finished[0] % 10 == 0:
                save_state()
            now = time.time()
            if now - last_print[0] >= 1.0:
                last_print[0] = now
                speed = bytes_done[0] / max(now - t0, 1e-6) / 1e6
                pct = bytes_done[0] / total * 100
                print(f"  {pct:5.1f}%  {bytes_done[0]/2**20:7.0f} MiB  {speed:5.2f} MB/s  "
                      f"块 {finished[0]}/{len(chunk_starts)}", flush=True)

    print(f"开始下载 {url}\n  目标 {dest}  共 {total/2**30:.2f} GB，{len(todo)} 块待下载，{threads} 线程")
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = [pool.submit(worker, s) for s in todo]
        for fut in as_completed(futures):
            fut.result()                           # 任一失败直接抛出

    save_state()
    actual = part.stat().st_size
    if actual != total:
        raise RuntimeError(f"大小不符：{actual} != {total}")
    part.replace(dest)
    state.unlink(missing_ok=True)
    dt = time.time() - t0
    print(f"完成：{dest}  {total/2**30:.2f} GB  用时 {dt/60:.1f} 分钟  "
          f"平均 {total/dt/1e6:.2f} MB/s")


def main() -> None:
    ap = argparse.ArgumentParser(description="HuggingFace 多线程下载")
    ap.add_argument("repo", help="如 roneneldan/TinyStories")
    ap.add_argument("filename", help="仓库内文件路径，如 TinyStories-train.txt")
    ap.add_argument("--repo-type", default="dataset", choices=["dataset", "model"])
    ap.add_argument("--out", default="data/raw", help="保存目录")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    args = ap.parse_args()

    dest = Path(args.out) / Path(args.filename).name
    url = build_url(args.repo, args.filename, args.repo_type, args.endpoint)
    try:
        download(url, dest, args.threads)
    except KeyboardInterrupt:
        print("\n已中断，进度已保存，重跑同一命令可续传")
        sys.exit(130)


if __name__ == "__main__":
    main()
