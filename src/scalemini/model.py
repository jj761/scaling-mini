"""Pre-LN GPT (build plan 6.2): learned positions, tied embeddings, no biases, no dropout."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d: int, n_head: int, mlp_ratio: int = 4):
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(d, bias=False)
        self.ln2 = nn.LayerNorm(d, bias=False)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, mlp_ratio * d, bias=False)
        self.out = nn.Linear(mlp_ratio * d, d, bias=False)

    def attention(self, h: torch.Tensor) -> torch.Tensor:
        """Causal self-attention on an already-normalized input h [B,T,d]; returns proj(y)."""
        B, T, C = h.shape
        q, k, v = self.qkv(h).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln1(x))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, vocab: int, ctx: int, L: int, d: int, head_dim: int = 16,
                 mlp_ratio: int = 4, init_std: float = 0.02):
        super().__init__()
        if d % head_dim:
            raise ValueError(f"d={d} not divisible by head_dim={head_dim}")
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, d // head_dim, mlp_ratio) for _ in range(L)])
        self.ln_f = nn.LayerNorm(d, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, init_std)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("out.weight"):
                nn.init.normal_(p, 0.0, init_std / math.sqrt(2 * L))

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        if T > self.ctx:
            raise ValueError(f"sequence length {T} exceeds context {self.ctx}")
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = F.linear(self.ln_f(x), self.tok.weight)   # tied output head
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def count_params(m: GPT) -> dict:
    """Counts each tensor once (by storage), so a tied head is never double counted."""
    seen, total = set(), 0
    for p in m.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total += p.numel()
    emb = m.tok.weight.numel() + m.pos.weight.numel()
    return {"N_nonemb": total - emb, "N_emb": emb, "N_total": total}


def param_groups(m: GPT, weight_decay: float) -> list[dict]:
    """Decay on 2-D block weights only; LayerNorm, token and position embeddings get none."""
    decay, no_decay = [], []
    for name, p in m.named_parameters():
        (decay if name.startswith("blocks.") and p.dim() == 2 else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]
