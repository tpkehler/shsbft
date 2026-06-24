"""
Training harness. Trains a config for N steps across multiple seeds, logging
loss vs tokens-seen AND loss vs FLOPs (the fair efficiency axis), plus the
rank-vs-depth profile at checkpoints.

The harness also constructs the PARAMETER-MATCHED baseline (the comparison most
likely to kill the multimetric claim): given a multimetric config, it builds a
plain baseline widened to the same parameter count, so a win must come from
structure, not from spending the extra parameters the ordinary way.

This file RUNS on CPU for smoke tests; real training is the same code on GPU.
"""
import copy
import gc
import json
import math
import time
from dataclasses import asdict

import torch

from shsbft.model.gpt import GPT, GPTConfig
from shsbft.eval.metrics import flops_per_token, rank_profile


def width_matched_baseline(cfg: GPTConfig) -> GPTConfig:
    """Return a plain (all-off) config whose param count >= cfg's, by widening.

    We widen n_embd in steps of n_head until the baseline matches or exceeds the
    structured model's parameter count. This is the honest control: equal params,
    spent the ordinary way.
    """
    target = GPT(cfg).num_params()
    base = copy.deepcopy(cfg)
    base.multimetric = False
    base.aniso = False
    base.temp = 0.0
    step = base.n_head
    while GPT(base).num_params() < target:
        base.n_embd += step
    return base


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix]).to(device)
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix]).to(device)
    return x, y


def train_one(cfg: GPTConfig, data_train, data_val, *, seed, steps, batch_size,
              lr=3e-3, weight_decay=0.1, eval_interval=50, device="cpu",
              rank_at_eval=True, dtype="bfloat16", grad_accum=1):
    """Train a single (config, seed). Returns a log dict.

    dtype       : "bfloat16" enables torch.autocast (CUDA only; silently
                  ignored on CPU/MPS where it would do harm).  Default bfloat16
                  because on A100 it gives ~2x speed + ~2x memory savings with
                  no quality loss.
    grad_accum  : gradient accumulation steps.  Effective batch =
                  batch_size * grad_accum.  tokens_per_step and flop tracking
                  are scaled accordingly so the loss-vs-compute axis is honest.
    """
    torch.manual_seed(seed)
    model = GPT(cfg).to(device)
    groups = model.param_groups(weight_decay, lr)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))

    fpt = flops_per_token(cfg)
    tokens_per_step = batch_size * cfg.block_size * grad_accum  # effective batch

    # bfloat16 autocast: only meaningful on CUDA; skip silently elsewhere
    _device_type = "cuda" if device.startswith("cuda") else "cpu"
    _use_amp = (dtype == "bfloat16" and _device_type == "cuda")

    log = {"cfg": asdict(cfg), "seed": seed, "params": model.num_params(),
           "flops_per_token": fpt, "grad_accum": grad_accum,
           "dtype": dtype, "history": []}

    model.train()
    t0 = time.time()
    for step in range(steps + 1):
        if step % eval_interval == 0:
            model.eval()
            # Cap eval batch at 8: cross_entropy materialises logits in float32
            # internally; at batch=32, block=1024, vocab=50304 that is 6 GB.
            _eval_bs = min(batch_size, 8)
            with torch.no_grad():
                with torch.autocast(device_type=_device_type,
                                    dtype=torch.bfloat16, enabled=_use_amp):
                    vx, vy = get_batch(data_val, cfg.block_size, _eval_bs, device)
                    _, vloss = model(vx, vy)
                    tx, ty = get_batch(data_train, cfg.block_size, _eval_bs, device)
                    _, tloss = model(tx, ty)
            tokens_seen = step * tokens_per_step
            entry = {
                "step": step,
                "tokens_seen": tokens_seen,
                "train_flops": fpt * tokens_seen * 3.0,  # fwd+bwd
                "train_loss": float(tloss.item()),
                "val_loss": float(vloss.item()),
            }
            if rank_at_eval:
                entry["rank_profile"] = rank_profile(model, vx)
            log["history"].append(entry)
            model.train()

        if step == steps:
            break

        opt.zero_grad(set_to_none=True)
        for _micro in range(grad_accum):
            xb, yb = get_batch(data_train, cfg.block_size, batch_size, device)
            with torch.autocast(device_type=_device_type,
                                dtype=torch.bfloat16, enabled=_use_amp):
                _, loss = model(xb, yb)
            (loss / grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    log["wall_time_s"] = time.time() - t0
    # Explicitly free model + optimizer so Python GC doesn't leave ~1.25 GB of
    # zombie tensors per run on the GPU. Without this, 25+ completed runs can
    # accumulate >30 GB of unreleased CUDA memory across the 45-run lattice.
    del opt, model
    gc.collect()
    if _device_type == "cuda":
        torch.cuda.empty_cache()
    return log


def run_multiseed(cfg, data_train, data_val, *, seeds, **kw):
    """Train across seeds; return list of logs. Variance analysis lives downstream."""
    logs = []
    for s in seeds:
        logs.append(train_one(cfg, data_train, data_val, seed=s, **kw))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return logs


if __name__ == "__main__":
    # smoke test: tiny synthetic data, prove the harness trains and logs.
    torch.manual_seed(0)
    V, N = 64, 20000
    data = torch.randint(0, V, (N,))
    dtr, dva = data[:16000], data[16000:]
    cfg = GPTConfig(vocab_size=V, block_size=32, n_layer=3, n_head=4, n_embd=64)
    log = train_one(cfg, dtr, dva, seed=0, steps=60, batch_size=16,
                    eval_interval=20, device="cpu")
    print(f"params={log['params']:,}  flops/token={log['flops_per_token']:,.0f}")
    for h in log["history"]:
        rp = h.get("rank_profile")
        rp_s = "[" + ",".join(f"{r:.1f}" for r in rp) + "]" if rp else "-"
        print(f"  step {h['step']:3d}  tok {h['tokens_seen']:6d}  "
              f"flops {h['train_flops']:.2e}  val {h['val_loss']:.3f}  rank {rp_s}")
    print("[PASS] harness trains and logs loss-vs-flops + rank profile")
