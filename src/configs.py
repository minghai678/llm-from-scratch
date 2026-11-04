"""模型结构配置。

设计目标：**同一份代码，改一个名字就能从 30M 换到 124M**。
两个预设刻意保持 head_dim = n_embd / n_head = 64、vocab、block_size 一致，
只让层数与宽度变化，这样数据管线、分词器、训练脚本、评测脚本全部不用改。
"""

from dataclasses import dataclass, asdict, replace


@dataclass
class GPTConfig:
    block_size: int = 1024          # 上下文长度
    vocab_size: int = 50257         # GPT-2 BPE 词表大小
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0            # 预训练 0.0，微调可调到 0.1
    bias: bool = True               # Linear/LayerNorm 是否带 bias（GPT-2 为 True）

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)


# 30M：先跑通全流程用。吞吐约 4 万 tok/s，显存约 3 GB。
PRESETS: dict[str, GPTConfig] = {
    "30m": GPTConfig(n_layer=6, n_head=6, n_embd=384),
    # 124M：正式训练用（GPT-2 small 同构）。bs4×seq1024 实测 5.23 GB / 1.56 万 tok/s。
    "124m": GPTConfig(n_layer=12, n_head=12, n_embd=768),
}


def get_config(name: str, **overrides) -> GPTConfig:
    """按名字取预设，并允许临时覆盖字段（如 dropout、block_size）。"""
    key = name.lower()
    if key not in PRESETS:
        raise KeyError(f"未知配置 {name!r}，可选：{', '.join(PRESETS)}")
    cfg = PRESETS[key]
    return replace(cfg, **overrides) if overrides else cfg


def describe(cfg: GPTConfig) -> str:
    return (f"{cfg.n_layer}L/{cfg.n_head}H/{cfg.n_embd}D "
            f"(head_dim={cfg.head_dim}, ctx={cfg.block_size}, vocab={cfg.vocab_size})")
