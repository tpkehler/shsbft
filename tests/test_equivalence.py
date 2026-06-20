"""
The load-bearing test. Every scientific claim in this scaffold depends on the
all-off configuration being a bit-for-bit no-op relative to the plain baseline.
If this fails, every later 'delta' is contaminated by code-path differences and
the ablation lattice means nothing.

We verify:
 1. all-off forward == baseline forward, exactly (same seed, same weights).
 2. each term, when OFF, adds zero parameters vs baseline.
 3. temp=0 draws no RNG (forward is deterministic and identical under two seeds).
 4. aniso_strength=0 is an exact no-op even with aniso=True.
"""
import copy
import torch
from shsbft.model.gpt import GPT, GPTConfig


def _clone_weights(src: GPT, dst: GPT):
    dst.load_state_dict(src.state_dict(), strict=False)


def test_all_off_equals_baseline():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=128, block_size=32, n_layer=3, n_head=4, n_embd=64)
    baseline = GPT(cfg)

    cfg_off = copy.deepcopy(cfg)
    cfg_off.multimetric = False
    cfg_off.aniso = False
    cfg_off.temp = 0.0
    alloff = GPT(cfg_off)
    _clone_weights(baseline, alloff)

    baseline.eval(); alloff.eval()
    idx = torch.randint(0, 128, (2, 32))
    with torch.no_grad():
        lb, _ = baseline(idx)
        lo, _ = alloff(idx)
    max_diff = (lb - lo).abs().max().item()
    assert max_diff == 0.0, f"all-off != baseline, max|diff|={max_diff}"
    return max_diff


def test_off_terms_add_no_params():
    cfg = GPTConfig(vocab_size=128, block_size=32, n_layer=3, n_head=4, n_embd=64)
    base_n = GPT(cfg).num_params()
    # turning a term ON should add params; OFF should not
    for term in ["multimetric", "aniso"]:
        c = copy.deepcopy(cfg); setattr(c, term, False)
        assert GPT(c).num_params() == base_n, f"{term}=off changed param count"
    c_on = copy.deepcopy(cfg); c_on.multimetric = True
    assert GPT(c_on).num_params() > base_n, "multimetric=on did not add params"
    return base_n


def test_temp_zero_is_deterministic():
    cfg = GPTConfig(vocab_size=128, block_size=32, n_layer=2, n_head=4, n_embd=64, temp=0.0)
    m = GPT(cfg); m.train()  # train mode: temp noise would fire if temp>0
    idx = torch.randint(0, 128, (2, 32))
    torch.manual_seed(1); l1, _ = m(idx)
    torch.manual_seed(2); l2, _ = m(idx)
    d = (l1 - l2).abs().max().item()
    assert d == 0.0, f"temp=0 not deterministic across seeds, diff={d}"
    return d


def test_aniso_zero_strength_noop():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=128, block_size=32, n_layer=3, n_head=4, n_embd=64)
    base = GPT(cfg)
    cfg_a = copy.deepcopy(cfg); cfg_a.aniso = True; cfg_a.aniso_strength = 0.0
    am = GPT(cfg_a)
    # aniso adds a kappa param; copy shared weights, ignore kappa
    am.load_state_dict(base.state_dict(), strict=False)
    base.eval(); am.eval()
    idx = torch.randint(0, 128, (2, 32))
    with torch.no_grad():
        lb, _ = base(idx); la, _ = am(idx)
    d = (lb - la).abs().max().item()
    assert d == 0.0, f"aniso strength=0 not a no-op, diff={d}"
    return d


if __name__ == "__main__":
    d0 = test_all_off_equals_baseline()
    print(f"[PASS] all-off == baseline           max|diff| = {d0}")
    n = test_off_terms_add_no_params()
    print(f"[PASS] off terms add no params       baseline params = {n:,}")
    d1 = test_temp_zero_is_deterministic()
    print(f"[PASS] temp=0 deterministic          max|diff| = {d1}")
    d2 = test_aniso_zero_strength_noop()
    print(f"[PASS] aniso strength=0 no-op        max|diff| = {d2}")
    print("\nAll equivalence tests passed. All-off is a true baseline.")
