"""数据加载：把 prepare_data.py 产出的 uint16 二进制按需切窗口。

训练时只读 memmap，不把 885 MiB 全读进内存；随机采样 B 个起点，
返回 (x, y)，y 是 x 右移一位，即「用前 T 个 token 预测后 T 个 token」。
"""

from __future__ import annotations

import numpy as np
import torch


class TokenDataset:
    def __init__(self, path: str, block_size: int, device: str = "cpu"):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.block_size = block_size
        self.device = device
        if len(self.data) <= block_size + 1:
            raise ValueError(f"{path} 只有 {len(self.data)} 个 token，不够一个窗口")

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(self, batch_size: int, generator: torch.Generator | None = None):
        ix = torch.randint(
            len(self.data) - self.block_size - 1, (batch_size,), generator=generator
        ).numpy()
        return self._stack(ix)

    def get_batch_at(self, offsets) -> tuple[torch.Tensor, torch.Tensor]:
        """按指定起点取 batch——评估时用它，保证每次评估的样本完全相同。"""
        return self._stack(np.asarray(offsets, dtype=np.int64))

    def _stack(self, ix: np.ndarray):
        T = self.block_size
        x = np.stack([self.data[i:i + T] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1:i + 1 + T] for i in ix]).astype(np.int64)
        return (
            torch.from_numpy(x).to(self.device, non_blocking=True),
            torch.from_numpy(y).to(self.device, non_blocking=True),
        )

    def eval_offsets(self, n_batches: int) -> np.ndarray:
        """在整个文件上均匀取 n_batches 个起点，避免只看开头（开头可能更简单）。"""
        return np.linspace(0, len(self.data) - self.block_size - 2, n_batches, dtype=np.int64)


class SFTDataset(TokenDataset):
    """SFT 数据：多读一个 uint8 掩码文件，mask=1 的位置才算 loss。

    提示词（Features/Words/Summary/Story: 这些行）mask=0，故事正文 mask=1；
    目标 y 在 mask=0 处填 -1，正好被 `F.cross_entropy(ignore_index=-1)` 忽略。
    """

    def __init__(self, token_path: str, mask_path: str, block_size: int, device: str = "cpu"):
        super().__init__(token_path, block_size, device)
        self.mask = np.memmap(mask_path, dtype=np.uint8, mode="r")
        if len(self.mask) != len(self.data):
            raise ValueError(f"掩码长度 {len(self.mask)} 与 token 数 {len(self.data)} 不一致")

    def _stack(self, ix: np.ndarray):
        T = self.block_size
        x = np.stack([self.data[i:i + T] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1:i + 1 + T] for i in ix]).astype(np.int64)
        m = np.stack([self.mask[i + 1:i + 1 + T] for i in ix]).astype(np.int64)
        y = np.where(m > 0, y, -1)
        return (
            torch.from_numpy(x).to(self.device, non_blocking=True),
            torch.from_numpy(y).to(self.device, non_blocking=True),
        )
