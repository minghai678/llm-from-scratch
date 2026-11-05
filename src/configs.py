"""模型结构配置。

设计目标：**同一份代码，改一个名字就能从 30M 换到 124M**。
两个预设刻意保持 head_dim = n_embd / n_head = 64、vocab、block_size 一致，
只让层数与宽度变化，这样数据管线、分词器、训练脚本、评测脚本全部不用改。

另外留了 4 个组件开关（默认全是 GPT-2 原味），用来做「现代 LLM 组件」消融：
    pos_emb: learned（可学习位置编码，GPT-2） | rope（旋转位置编码，LLaMA）
    norm:    layernorm（带 bias）            | rmsnorm（无均值中心化、无 bias）
    mlp:     gelu（4 倍隐层）                 | swiglu（门控，8/3 倍隐层，参数量相当）
    tie_embeddings: 输入/输出词表是否共享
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

    # —— 现代组件开关（消融实验用，默认值 = GPT-2 原味）——
    pos_emb: str = "learned"        # learned | rope
    norm: str = "layernorm"         # layernorm | rmsnorm
    mlp: str = "gelu"               # gelu | swiglu
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.pos_emb not in ("learned", "rope"):
            raise ValueError(f"pos_emb 只能是 learned/rope，收到 {self.pos_emb!r}")
        if self.norm not in ("layernorm", "rmsnorm"):
            raise ValueError(f"norm 只能是 layernorm/rmsnorm，收到 {self.norm!r}")
        if self.mlp not in ("gelu", "swiglu"):
            raise ValueError(f"mlp 只能是 gelu/swiglu，收到 {self.mlp!r}")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)

    def variant(self) -> str:
        """非默认组件的短标签，用于 run 名，如 rope+rmsnorm+swiglu。"""
        tags = []
        if self.pos_emb != "learned":
            tags.append(self.pos_emb)
        if self.norm != "layernorm":
            tags.append(self.norm)
        if self.mlp != "gelu":
            tags.append(self.mlp)
        if not self.tie_embeddings:
            tags.append("untied")
        return "+".join(tags)


# 30M：先跑通全流程用。吞吐约 4 万 tok/s，显存约 3 GB。
PRESETS: dict[str, GPTConfig] = {
    "30m": GPTConfig(n_layer=6, n_head=6, n_embd=384),
    # 124M：正式训练用（GPT-2 small 同构）。bs4×seq1024 实测 5.23 GB / 1.56 万 tok/s。
    "124m": GPTConfig(n_layer=12, n_head=12, n_embd=768),
}


def get_config(name: str, **overrides) -> GPTConfig:
    """按名字取预设，并允许临时覆盖字段（如 dropout、block_size、组件开关）。"""
    key = name.lower()
    if key not in PRESETS:
        raise KeyError(f"未知配置 {name!r}，可选：{', '.join(PRESETS)}")
    cfg = PRESETS[key]
    return replace(cfg, **overrides) if overrides else cfg


def describe(cfg: GPTConfig) -> str:
    base = (f"{cfg.n_layer}L/{cfg.n_head}H/{cfg.n_embd}D "
            f"(head_dim={cfg.head_dim}, ctx={cfg.block_size}, vocab={cfg.vocab_size})")
    tag = cfg.variant()
    return f"{base} [{tag}]" if tag else base
