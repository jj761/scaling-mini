"""C3: T3 causal mask, T4 initial loss, T5 overfit, T6 param count, T7b FLOP counter, T11 attention."""
import math

import pytest
import torch
import torch.nn.functional as F

from scalemini.config import load_config
from scalemini.flops import n_params
from scalemini.model import GPT, count_params, param_groups

V, CTX = 27, 128
SIZES = load_config().model.sizes


@pytest.fixture(autouse=True)
def _single_thread():
    torch.set_num_threads(1)
    torch.manual_seed(0)


def test_T3_causal_mask():
    m = GPT(V, ctx=32, L=2, d=32).eval()
    T = 32
    idx = torch.randint(0, V, (2, T))
    with torch.no_grad():
        base, _ = m(idx)
        for t in range(1, T):
            alt = idx.clone()
            alt[:, t:] = torch.randint(0, V, (2, T - t))
            out, _ = m(alt)
            torch.testing.assert_close(out[:, :t], base[:, :t], atol=1e-6, rtol=0)
            # control: the perturbed position itself must see its own (changed) token
            if not torch.equal(alt[:, t], idx[:, t]):
                assert not torch.allclose(out[:, t], base[:, t], atol=1e-6)


@pytest.mark.parametrize("L,d", [SIZES[0], SIZES[-1]])
def test_T4_initial_loss_near_ln_vocab(L, d):
    m = GPT(V, CTX, L, d)
    idx = torch.randint(0, V, (8, CTX))
    tgt = torch.randint(0, V, (8, CTX))
    with torch.no_grad():
        _, loss = m(idx, tgt)
    assert abs(loss.item() / math.log(V) - 1) < 0.03


def test_T5_overfit_one_batch():
    m = GPT(V, CTX, L=2, d=32)
    idx = torch.randint(0, V, (2, 33))
    x, y = idx[:, :-1], idx[:, 1:]
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.0)
    for _ in range(300):
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2


@pytest.mark.parametrize("L,d", SIZES)
def test_T6_param_count(L, d):
    m = GPT(V, CTX, L, d)
    got = count_params(m)
    assert got == n_params(L, d, CTX, V)
    # independent count from state_dict: no tied duplicate key, every tensor counted once
    sd = m.state_dict()
    assert sum(t.numel() for t in sd.values()) == got["N_total"]
    ptrs = [p.data_ptr() for p in m.parameters()]
    assert len(ptrs) == len(set(ptrs))
    assert abs(got["N_nonemb"] / (12 * L * d * d) - 1) < 0.01


def test_param_groups_no_decay_on_embeddings_and_ln():
    m = GPT(V, CTX, 2, 32)
    decay, no_decay = param_groups(m, 0.1)
    names = {id(p): n for n, p in m.named_parameters()}
    no_decay_names = {names[id(p)] for p in no_decay["params"]}
    decay_names = {names[id(p)] for p in decay["params"]}
    assert "tok.weight" in no_decay_names and "pos.weight" in no_decay_names
    assert all("ln" not in n for n in decay_names)
    assert len(decay_names) == 2 * 4            # qkv, proj, fc, out per block
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(m.parameters()))


def test_T11_attention_matches_manual():
    m = GPT(V, CTX, 2, 48).eval()
    blk = m.blocks[0]
    h = torch.randn(3, 20, 48)
    with torch.no_grad():
        got = blk.attention(h)
        B, T, C = h.shape
        H = blk.n_head
        q, k, v = blk.qkv(h).split(C, dim=2)
        q, k, v = (t.view(B, T, H, C // H).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(C // H)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        y = F.softmax(scores, dim=-1) @ v
        want = blk.proj(y.transpose(1, 2).reshape(B, T, C))
    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)


@pytest.mark.parametrize("L,d", [SIZES[0], SIZES[3]])
def test_T7b_flop_counter_matches_matmul_terms(L, d):
    """Forward matmul FLOPs/token = 2*(12Ld^2) + 4*L*ctx*d + 2*V*d.

    The counter sees full T x T attention (QK^T and AV, 2*T*d each per token per layer);
    our 'exact' convention halves that term for causal masking.
    The fused CPU attention kernel is invisible to the counter, so the math backend is forced here;
    it decomposes attention into matmuls the counter does see.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode

    m = GPT(V, CTX, L, d).eval()
    B = 2
    idx = torch.randint(0, V, (B, CTX))
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as fc:
        m(idx)
    per_token = fc.get_total_flops() / (B * CTX)
    expected = 2 * 12 * L * d * d + 4 * L * CTX * d + 2 * V * d
    assert per_token == expected
