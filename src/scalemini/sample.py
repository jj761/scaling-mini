"""Text generation from a saved model (P10 demo and samples)."""
from __future__ import annotations

from pathlib import Path

import torch

from .config import load_config
from .grid import RunSpec
from .model import GPT


def load_model(final_pt: Path, V: int) -> GPT:
    blob = torch.load(final_pt, weights_only=False)
    spec = RunSpec.from_dict(blob["spec"])
    cfg = load_config()
    m = GPT(V, cfg.context, spec.L, spec.d, cfg.model.head_dim, cfg.model.mlp_ratio, cfg.model.init_std)
    m.load_state_dict(blob["model"])
    return m.eval()


@torch.inference_mode()
def generate(model: GPT, vocab: list[str], prompt: str, n_chars: int, temperature: float, seed: int) -> str:
    """Autoregressive sampling; the context is cropped to the model's last ctx characters."""
    stoi = {c: i for i, c in enumerate(vocab)}
    unknown = set(prompt) - set(stoi)
    if unknown:
        raise ValueError(f"prompt has characters outside the vocabulary: {sorted(unknown)}")
    g = torch.Generator().manual_seed(seed)
    idx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long)
    for _ in range(n_chars):
        logits, _ = model(idx[:, -model.ctx:])
        probs = torch.softmax(logits[0, -1] / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=g)
        idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
    return "".join(vocab[i] for i in idx[0].tolist())
