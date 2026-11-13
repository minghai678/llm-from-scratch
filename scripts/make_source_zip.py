"""把报告与代码打成一个可提交的 zip（不含数据与权重）。"""
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "作业三_源代码.zip"

INCLUDE = [
    "README.md", "requirements.txt", "environment.yml",
    "src/*.py", "scripts/*.py", "scripts/*.sh",
    "docs/*.md",
    "outputs/*.json",
    "outputs/figures/*.png",
    "outputs/samples/*",
    "outputs/报告正文.pdf",
]

def main() -> None:
    files = []
    for pat in INCLUDE:
        files += [p for p in ROOT.glob(pat) if p.is_file()]
    files = sorted(set(files))
    total = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
            total += p.stat().st_size
    print(f"{len(files)} files, raw {total/1e6:.1f} MB, zip {OUT.stat().st_size/1e6:.1f} MB")

if __name__ == "__main__":
    main()
