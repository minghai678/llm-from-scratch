"""GPT 模型定义（decoder-only，Pre-LN）。

默认结构与 GPT-2 small / nanoGPT / LLMs-from-scratch 对齐：
    token embedding + 可学习位置 embedding
    → N × [LayerNorm → CausalSelfAttention → 残差] → [LayerNorm → MLP → 残差]
    → LayerNorm → lm_head（与 token embedding 权重共享）

在此基础上留了消融开关（见 configs.GPTConfig）：
    rope      旋转位置编码，替代可学习位置表；长度外推更好，参数更少
    rmsnorm   RMSNorm，只做缩放不做均值中心化，少一个 bias
    swiglu    SwiGLU 门控前馈，隐层 8/3 倍，参数量与 GELU 版持平
    untied    输出头与词嵌入不共享

默认开关组合与历史 checkpoint 完全兼容（state_dict key 不变）。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .configs import GPTConfig, get_config


class RMSNorm(nn.Module):
    """RMSNorm：x / sqrt(mean(x²) + eps) * g，没有均值中心化，也没有 bias。

    比 LayerNorm 少一次减均值、少一组 bias，LLaMA 系列用它；
    在 fp32 下算平方和，避免 bf16 的精度损失。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x.to(dtype) * self.weight


def make_norm(cfg: GPTConfig) -> nn.Module:
    if cfg.norm == "rmsnorm":
        return RMSNorm(cfg.n_embd)
    return nn.LayerNorm(cfg.n_embd, bias=cfg.bias)


def build_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0):
    """预计算 cos/sin 表，形状 (seq_len, head_dim)，相邻两维存同一个频率。

    θ_i = base^(-2i/d)，位置 t 的第 i 组旋转角是 t·θ_i；
    把 cos/sin 按 [c0,c0,c1,c1,...] 排列，正好与 q/k 的 (x0,x1),(x2,x3) 配对。
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)  # (T, d/2)
    cos = freqs.cos().repeat_interleave(2, dim=-1)
    sin = freqs.sin().repeat_interleave(2, dim=-1)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对 (B, H, T, D) 的 q/k 施加旋转：奇数维取负后与偶数维交换，再做旋转矩阵乘法。"""
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack((-odd, even), dim=-1).reshape_as(x)
    return x * cos + rotated * sin


class CausalSelfAttention(nn.Module):
    """多头因果自注意力。用 PyTorch 融合算子替代手写 mask + softmax。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd 必须能被 n_head 整除"
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj.SCALED_INIT = True      # 残差分支末端做 1/sqrt(2L) 缩放
        self.resid_dropout = nn.Dropout(cfg.dropout)

        self.use_rope = cfg.pos_emb == "rope"
        if self.use_rope:
            cos, sin = build_rope_cache(cfg.block_size, cfg.head_dim)
            # persistent=False：不进 state_dict，换长度/设备时不会和 checkpoint 冲突
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, past_kv=None, pos_offset: int = 0):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if self.use_rope:
            cos = self.rope_cos[pos_offset:pos_offset + T].to(q.dtype)
            sin = self.rope_sin[pos_offset:pos_offset + T].to(q.dtype)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        if past_kv is not None:                 # 推理：把历史 K/V 拼到当前窗口前面
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            # 无缓存时 q/k 等长，需要下三角掩码；
            # 有缓存时 q 只有新 token、k/v 全是历史，不存在「未来」，不能用 is_causal
            is_causal=past_kv is None,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y)), (k, v)


class MLP(nn.Module):
    """前馈网络：默认 4 倍隐层 GELU；swiglu 用 8/3 倍门控，参数量基本持平。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.kind = cfg.mlp
        if cfg.mlp == "swiglu":
            # 3 个矩阵 × (8/3)d² = 8d²，与 GELU 版 2 × 4d² 相同，便于公平对比
            hidden = int(8 * cfg.n_embd / 3)
            hidden = (hidden + 63) // 64 * 64          # 对齐到 64，kernel 更友好
            self.c_fc = nn.Linear(cfg.n_embd, hidden, bias=False)
            self.c_gate = nn.Linear(cfg.n_embd, hidden, bias=False)
            self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=False)
        else:
            self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
            self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj.SCALED_INIT = True
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "swiglu":
            x = F.silu(self.c_fc(x)) * self.c_gate(x)
        else:
            x = F.gelu(self.c_fc(x), approximate="tanh")
        return self.dropout(self.c_proj(x))


class Block(nn.Module):
    """Pre-LN 残差块：归一化放在子层之前，训练更稳。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = make_norm(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, past_kv=None, pos_offset: int = 0):
        attn_out, present = self.attn(self.ln_1(x), past_kv, pos_offset)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, present


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        td = dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            ln_f=make_norm(cfg),
        )
        if cfg.pos_emb == "learned":
            td["wpe"] = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.transformer = nn.ModuleDict(td)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.transformer.wte.weight   # 权重共享，省参数
        self.apply(self._init_weights)
        # 残差分支按 1/sqrt(2*n_layer) 缩放初始化（GPT-2 论文做法），
        # 层数变了这里自动跟着变，所以 30M → 124M 不需要改代码。
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _embed(self, idx: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        B, T = idx.shape
        x = self.transformer.wte(idx)
        if self.cfg.pos_emb == "learned":
            pos = torch.arange(pos_offset, pos_offset + T, device=idx.device)
            x = x + self.transformer.wpe(pos)
        return self.transformer.drop(x)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"序列长 {T} 超过 block_size {self.cfg.block_size}"
        x = self._embed(idx)
        for block in self.transformer.h:
            x, _ = block(x)
        x = self.transformer.ln_f(x)

        if targets is None:
            logits = self.lm_head(x[:, [-1], :])      # 推理时只算最后一个位置
            return logits, None
        logits = self.lm_head(x)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
        )
        return logits, loss

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wte.weight.numel()
            if self.cfg.pos_emb == "learned":
                n -= self.transformer.wpe.weight.numel()
        return n

    def configure_optimizers(self, weight_decay: float, lr: float, betas=(0.9, 0.95)):
        """2 维及以上参数做 weight decay，bias/LayerNorm/RMSNorm 权重不做。"""
        decay, no_decay = [], []
        for _, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused = torch.cuda.is_available()      # 单卡 fused AdamW 更快
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=fused)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None,
                 top_p=None, use_cache=True):
        """自回归采样。use_cache=True 时每步只算 1 个 token（复杂度 O(T)）。

        因果掩码保证历史 K/V 不会变，缓存起来即可；数学结果与全量重算完全一致。
        """
        out = idx
        if use_cache:
            past = None
            cur = idx
            for _ in range(max_new_tokens):
                if out.size(1) >= self.cfg.block_size:      # 到达上下文上限，滚动窗口
                    out = out[:, -self.cfg.block_size:]
                    past, cur = None, out
                logits, past = self.forward_cached(cur, past)
                idx_next = self._sample(logits[:, -1, :], temperature, top_k, top_p)
                out = torch.cat((out, idx_next), dim=1)
                cur = idx_next
            return out

        for _ in range(max_new_tokens):
            idx_cond = out[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            idx_next = self._sample(logits[:, -1, :], temperature, top_k, top_p)
            out = torch.cat((out, idx_next), dim=1)
        return out

    def forward_cached(self, idx: torch.Tensor, past_kvs=None):
        """增量前向：返回最后一个位置的 logits 和新的 K/V 缓存（每层一个 (k, v)）。"""
        B, T = idx.shape
        past_len = 0 if past_kvs is None else past_kvs[0][0].size(2)
        assert past_len + T <= self.cfg.block_size, "缓存 + 新 token 超过 block_size"
        x = self._embed(idx, pos_offset=past_len)
        presents = []
        for i, block in enumerate(self.transformer.h):
            pk = None if past_kvs is None else past_kvs[i]
            x, present = block(x, pk, pos_offset=past_len)
            presents.append(present)
        x = self.transformer.ln_f(x)
        return self.lm_head(x[:, [-1], :]), presents

    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float, top_k, top_p) -> torch.Tensor:
        if temperature <= 1e-5:                       # 贪心
            return logits.argmax(dim=-1, keepdim=True)
        logits = logits / temperature
        if top_k is not None and top_k > 0:
            k = min(top_k, logits.size(-1))
            v, _ = torch.topk(logits, k)
            logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
        if top_p is not None and 0.0 < top_p < 1.0:   # nucleus sampling
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = F.softmax(sorted_logits, dim=-1)
            cum = probs.cumsum(dim=-1)
            remove = cum - probs > top_p             # 保留累计概率刚超过 p 的最小集合
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)


def build_model(name_or_cfg: str | GPTConfig, **overrides) -> GPT:
    cfg = name_or_cfg if isinstance(name_or_cfg, GPTConfig) else get_config(name_or_cfg, **overrides)
    return GPT(cfg)
