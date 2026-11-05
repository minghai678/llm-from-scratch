"""GPT 模型定义（decoder-only，Pre-LN）。

结构对齐 GPT-2 small / nanoGPT / LLMs-from-scratch：
    token embedding + 位置 embedding
    → N × [LayerNorm → CausalSelfAttention → 残差] → [LayerNorm → MLP → 残差]
    → LayerNorm → lm_head（与 token embedding 权重共享）
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .configs import GPTConfig, get_config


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

    def forward(self, x: torch.Tensor, past_kv=None):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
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
    """4 倍隐层的前馈网络，GELU（tanh 近似，与 GPT-2 一致）。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj.SCALED_INIT = True
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = F.gelu(x, approximate="tanh")
        return self.dropout(self.c_proj(x))


class Block(nn.Module):
    """Pre-LN 残差块：归一化放在子层之前，训练更稳。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, past_kv=None):
        attn_out, present = self.attn(self.ln_1(x), past_kv)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, present


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            ln_f=nn.LayerNorm(cfg.n_embd, bias=cfg.bias),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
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

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"序列长 {T} 超过 block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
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
            n -= self.transformer.wpe.weight.numel() + self.transformer.wte.weight.numel()
        return n

    def configure_optimizers(self, weight_decay: float, lr: float, betas=(0.9, 0.95)):
        """2 维及以上参数做 weight decay，bias/LayerNorm 不做。"""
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
        pos = torch.arange(past_len, past_len + T, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        presents = []
        for i, block in enumerate(self.transformer.h):
            pk = None if past_kvs is None else past_kvs[i]
            x, present = block(x, pk)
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
