"""Analytic parameter and FLOP counts. Pure Python, no torch.

Training FLOPs per token, three conventions (build plan 6.3):
  exact      = 3 * (2*N_nonemb + 2*L*ctx*d + 2*V*d)
               blocks' matmuls, causal-averaged attention (Kaplan Eq. 2.2 form), tied output head
  6N_nonemb  = 6 * N_nonemb
  6N_total   = 6 * N_total
"exact" is a convention: LayerNorm, softmax and GELU are not counted.
"""
from __future__ import annotations

CONVENTIONS = ("exact", "6N_nonemb", "6N_total")


def n_params(L: int, d: int, ctx: int, V: int, mlp_ratio: int = 4) -> dict:
    """Parameter counts of model.GPT (no biases, bias-free LayerNorm, tied head)."""
    attn = 4 * d * d                    # qkv (3d^2) + proj (d^2)
    mlp = 2 * mlp_ratio * d * d         # fc + out
    ln = 2 * d                          # ln1, ln2 weights
    nonemb = L * (attn + mlp + ln) + d  # + final LayerNorm
    emb = (V + ctx) * d                 # token + position; head is tied to token embedding
    return {"N_nonemb": nonemb, "N_emb": emb, "N_total": nonemb + emb}


def fpt(L: int, d: int, ctx: int, V: int, conv: str = "exact", mlp_ratio: int = 4) -> float:
    """Training FLOPs per token under convention `conv`."""
    p = n_params(L, d, ctx, V, mlp_ratio)
    if conv == "exact":
        return 3 * (2 * p["N_nonemb"] + 2 * L * ctx * d + 2 * V * d)
    if conv == "6N_nonemb":
        return 6 * p["N_nonemb"]
    if conv == "6N_total":
        return 6 * p["N_total"]
    raise ValueError(f"unknown convention {conv!r}; expected one of {CONVENTIONS}")


def run_flops(L: int, d: int, ctx: int, V: int, D: float, mlp_ratio: int = 4) -> dict:
    """Total training compute of a run on D tokens, under every convention."""
    return {c: fpt(L, d, ctx, V, c, mlp_ratio) * D for c in CONVENTIONS}
