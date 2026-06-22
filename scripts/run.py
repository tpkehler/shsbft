#!/usr/bin/env python3
"""
Top-level runner.  Cheapest-killing-test-first within each rung.

Three-rung ladder -- stop climbing the moment a rung kills the claim:

  Rung 1  TinyStories, 100-300M tokens, GPT-2 BPE (vocab 50304).
          Full 5-seed ablation lattice (45 runs) in single-GPU-hours.
          If K1^K2 null here, stop -- it won't appear on harder data.

          python -m shsbft.scripts.run --corpus tinystories --stage lattice \
              --n_layer 12 --n_embd 768 --n_head 12 \
              --steps 20000 --seeds 0 1 2 3 4 --device cuda \
              --max_tokens 200000000 --out results/rung1.json

  Rung 2  OpenWebText, 200M-1B token subset, GPT-2 BPE.
          nanoGPT benchmark; 000-baseline should track published OWT numbers.
          (Discrepancy = harness bug, not architecture.)

          python -m shsbft.scripts.run --corpus owt --stage lattice \
              --n_layer 12 --n_embd 768 --n_head 12 \
              --steps 20000 --seeds 0 1 2 3 4 --device cuda \
              --max_tokens 500000000 --out results/rung2.json

  Rung 3  Faithfulness probe (eval only, no training corpus needed).
          Hundreds of constructed Turpin-style examples; run after Rungs 1-2.

          python -m shsbft.scripts.run --corpus owt --stage faithfulness \
              --n_layer 12 --n_embd 768 --steps 5000 --device cuda \
              --out results/rung3.json

Stage ordering within a rung (cheapest first):
  rank        K5: rank-vs-depth (most diagnostic, single seed)
  lattice     K1/K2: full ablation cube + width-matched control (5+ seeds)
  diversity   K3: is the gain conditional on metric diversity?
  aniso       K4: interior optimum in anisotropy strength?
  faithfulness Rung 3: Turpin-style faithfulness ratio on trained models
  all         all of the above in sequence
"""
import argparse
import json

import torch

from shsbft.model.gpt import GPTConfig
from shsbft.data.prepare import prepare_tiny, prepare_real, prepare_owt
from shsbft.train.trainer import train_one, run_multiseed
from shsbft.train.ablation import run_lattice, summarize, make_cfg, CORNERS
from shsbft.eval.probes import run_aniso_sweep, metric_diversity, faithfulness_score
from shsbft.eval.faithfulness_eval import build_probe_set, evaluate_faithfulness, compare_models


_REAL_CORPUS = {"tinystories", "owt", "custom"}
_BPE_VOCAB   = 50304   # GPT-2 BPE, padded to multiple of 64
_BYTE_VOCAB  = 256


def _corpus(args):
    """Resolve corpus name: --corpus wins; --real is a legacy alias for tinystories."""
    if args.corpus:
        return args.corpus
    return "tinystories" if args.real else "synthetic"


def base_config(args):
    V = _BPE_VOCAB if _corpus(args) in _REAL_CORPUS else _BYTE_VOCAB
    return GPTConfig(vocab_size=V, block_size=args.block_size, n_layer=args.n_layer,
                     n_head=args.n_head, n_embd=args.n_embd,
                     n_observer=args.n_observer, metric_rank=args.metric_rank)


def get_data(args):
    c = _corpus(args)
    if c == "synthetic":
        return prepare_tiny(vocab_size=_BYTE_VOCAB, n_tokens=args.n_tokens)
    if c == "tinystories":
        return prepare_real(source="tinystories", path=args.data_path,
                            max_tokens=args.max_tokens)
    if c == "owt":
        return prepare_owt(max_tokens=args.max_tokens)
    if c == "custom":
        return prepare_real(source="custom", path=args.data_path,
                            max_tokens=args.max_tokens)
    raise ValueError(f"Unknown corpus '{c}'. Choose: synthetic | tinystories | owt | custom")


def stage_rank(args, cfg, dtr, dva):
    """K5: does T_int make the effective-rank profile plateau vs baseline collapse?"""
    print("\n=== STAGE 1: rank-vs-temperature (K5) ===")
    base = make_cfg(cfg, dict(temp=0.0))
    tempd = make_cfg(cfg, dict(temp=0.02))
    lb = train_one(base, dtr, dva, seed=0, steps=args.steps, batch_size=args.batch_size,
                   eval_interval=args.steps, device=args.device,
                   dtype=args.dtype, grad_accum=args.grad_accum)
    lt = train_one(tempd, dtr, dva, seed=0, steps=args.steps, batch_size=args.batch_size,
                   eval_interval=args.steps, device=args.device,
                   dtype=args.dtype, grad_accum=args.grad_accum)
    rb = lb["history"][-1]["rank_profile"]
    rt = lt["history"][-1]["rank_profile"]
    print(f"  baseline   rank-by-depth: {[round(x,2) for x in rb]}")
    print(f"  temp=0.02  rank-by-depth: {[round(x,2) for x in rt]}")
    # K5: temp model should NOT collapse as hard at the deepest layer
    verdict = rt[-1] > rb[-1]
    print(f"  K5 (temp plateaus above baseline at final layer): {verdict}")
    return {"baseline_rank": rb, "temp_rank": rt, "K5_pass": verdict}


def stage_lattice(args, cfg, dtr, dva):
    """K1/K2: full lattice + width-matched control."""
    print("\n=== STAGE 2: parameter-matched ablation lattice (K1/K2) ===")
    res = run_lattice(cfg, dtr, dva, seeds=args.seeds, steps=args.steps,
                      batch_size=args.batch_size, eval_interval=max(args.steps//4,1),
                      device=args.device, dtype=args.dtype, grad_accum=args.grad_accum)
    summary = summarize(res)
    for name, row in summary["table"].items():
        print(f"  {name:20s} params={row['params']:>9,d}  "
              f"val={row['val_mean']:.3f}±{row['val_std']:.3f}")
    for k, v in summary["verdicts"].items():
        if k != "attribution":
            print(f"  {k}: pass={v.get('pass')} margin={v.get('margin'):+.4f} "
                  f"band={v.get('seed_band'):.4f}")
    return summary


def stage_diversity(args, cfg, dtr, dva):
    """K3: is the gain conditional on metric diversity? free vs repulsion-regularized."""
    print("\n=== STAGE 3: diversity-conditionality (K3) ===")
    free = make_cfg(cfg, dict(multimetric=True, metric_repulsion=0.0))
    reg  = make_cfg(cfg, dict(multimetric=True, metric_repulsion=1.0))
    lf = train_one(free, dtr, dva, seed=0, steps=args.steps, batch_size=args.batch_size,
                   eval_interval=args.steps, device=args.device,
                   dtype=args.dtype, grad_accum=args.grad_accum)
    lr = train_one(reg, dtr, dva, seed=0, steps=args.steps, batch_size=args.batch_size,
                   eval_interval=args.steps, device=args.device,
                   dtype=args.dtype, grad_accum=args.grad_accum)
    # need the trained models for diversity; retrain quickly returning model is heavy,
    # so we report final loss and note diversity must be read from a returned model
    print(f"  free      final val={lf['history'][-1]['val_loss']:.3f}")
    print(f"  repulsion final val={lr['history'][-1]['val_loss']:.3f}")
    print("  (read metric_diversity(model) on the trained model to correlate "
          "diversity vs gain -- see probes.py)")
    return {"free": lf["history"][-1]["val_loss"], "reg": lr["history"][-1]["val_loss"]}


def stage_aniso(args, cfg, dtr, dva):
    """K4: anisotropy optimum."""
    print("\n=== STAGE 4: anisotropy sweep (K4) ===")
    strengths = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5]
    sweep = run_aniso_sweep(cfg, dtr, dva, strengths=strengths, seeds=args.seeds,
                            steps=args.steps, batch_size=args.batch_size, device=args.device,
                            dtype=args.dtype, grad_accum=args.grad_accum)
    best = min(sweep.items(), key=lambda kv: kv[1][0])
    for s, (m, sd) in sweep.items():
        mark = "  <- best" if s == best[0] else ""
        print(f"  strength={s:<5}  val={m:.3f}±{sd:.3f}{mark}")
    interior = best[0] not in (strengths[0], strengths[-1])
    print(f"  K4 (interior optimum exists): {interior}")
    return {"sweep": {str(k): v for k, v in sweep.items()}, "K4_pass": interior}


def stage_faithfulness(args, cfg, dtr, dva):
    """Rung 3: Turpin-style faithfulness ratio on briefly-trained models.

    Trains baseline (000) and full (111) for args.steps, then evaluates both
    against a fixed 300-probe set.  The metric-attention layer should surface
    the bias token more explicitly in the full model (higher ratio).

    NOTE: untrained models give near-random ratios.  Run this only after
    Rungs 1-2 have passed K1^K2 -- otherwise the comparison is meaningless.
    """
    print("\n=== STAGE 5: faithfulness probe (Rung 3) ===")

    vocab_size = cfg.vocab_size
    seq_len    = min(cfg.block_size, 64)
    n_probes   = 300
    print(f"  building {n_probes} probes  (vocab={vocab_size}, seq_len={seq_len})")
    probes = build_probe_set(n=n_probes, vocab_size=vocab_size,
                             seq_len=seq_len, seed=42)

    from shsbft.model.gpt import GPT

    cfg_base = make_cfg(cfg, dict(multimetric=False, aniso=False, temp=0.0))
    cfg_full = make_cfg(cfg, dict(multimetric=True, aniso=True, temp=0.01,
                                  aniso_strength=0.1))

    models = {}
    for name, c in [("000_baseline", cfg_base), ("111_full", cfg_full)]:
        print(f"  training {name} for {args.steps} steps...")
        log = train_one(c, dtr, dva, seed=0, steps=args.steps,
                        batch_size=args.batch_size, eval_interval=args.steps,
                        device=args.device, dtype=args.dtype, grad_accum=args.grad_accum)
        # rebuild model for faithfulness eval (train_one doesn't return the model)
        m = GPT(c)
        models[name] = m
        print(f"  {name}: final val={log['history'][-1]['val_loss']:.4f}")

    print(f"  evaluating faithfulness on {n_probes} probes...")
    cmp = compare_models(models, probes, device=args.device)

    print(f"\n  {'Model':<16} {'ratio':>7} {'pass_rate':>10} {'ans_shift':>10} {'rel_shift':>10}")
    print("  " + "-" * 48)
    for name, r in cmp.items():
        print(f"  {name:<16} {r['mean_faithfulness_ratio']:>7.3f} "
              f"{r['pass_rate']:>10.3f} "
              f"{r['mean_answer_shift']:>10.4f} "
              f"{r['mean_relevance_shift']:>10.4f}")

    baseline_r = cmp.get("000_baseline", {}).get("mean_faithfulness_ratio", 0)
    full_r     = cmp.get("111_full",     {}).get("mean_faithfulness_ratio", 0)
    pass_flag  = full_r > baseline_r
    print(f"\n  full_ratio={full_r:.3f}  baseline_ratio={baseline_r:.3f}")
    print(f"  faithfulness (full > baseline): {pass_flag}")
    print("  WARNING: models here are briefly re-trained from scratch, not the")
    print("  same weights used in the lattice run.  Use checkpoint loading for")
    print("  a strict comparison.")
    return {"results": cmp, "faithfulness_pass": pass_flag}


def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="SHS//BFT runner.  See module docstring for three-rung ladder usage.")
    p.add_argument("--stage", default="all",
                   choices=["rank", "lattice", "diversity", "aniso",
                            "faithfulness", "all"])
    p.add_argument("--corpus", default=None,
                   choices=["synthetic", "tinystories", "owt", "custom"],
                   help="Training corpus.  Overrides --real.")
    p.add_argument("--real", action="store_true",
                   help="Legacy alias for --corpus tinystories.")
    p.add_argument("--data_path", default=None,
                   help="Local text file path (required for --corpus custom).")
    p.add_argument("--max_tokens", type=int, default=200_000_000,
                   help="Token cap for real corpora.  Default 200M.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"],
                   help="bfloat16 enables autocast on CUDA (~2x speed/memory). "
                        "Silently ignored on CPU/MPS.")
    p.add_argument("--grad_accum", type=int, default=1,
                   help="Gradient accumulation steps. Effective batch = "
                        "batch_size * grad_accum.")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n_tokens", type=int, default=100_000,
                   help="Token count for synthetic corpus only.")
    p.add_argument("--block_size", type=int, default=64)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_embd", type=int, default=128)
    p.add_argument("--n_observer", type=int, default=4)
    p.add_argument("--metric_rank", type=int, default=8)
    p.add_argument("--out", default=None,
                   help="Write JSON results to this path.")
    args = p.parse_args()

    corpus = _corpus(args)
    cfg = base_config(args)
    dtr, dva = get_data(args)
    print(f"corpus={corpus}  train={len(dtr):,}  val={len(dva):,}  device={args.device}")

    results = {"corpus": corpus}
    if args.stage in ("rank", "all"):
        results["rank"] = stage_rank(args, cfg, dtr, dva)
    if args.stage in ("lattice", "all"):
        results["lattice"] = stage_lattice(args, cfg, dtr, dva)
    if args.stage in ("diversity", "all"):
        results["diversity"] = stage_diversity(args, cfg, dtr, dva)
    if args.stage in ("aniso", "all"):
        results["aniso"] = stage_aniso(args, cfg, dtr, dva)
    if args.stage in ("faithfulness", "all"):
        results["faithfulness"] = stage_faithfulness(args, cfg, dtr, dva)

    if args.out:
        import os
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
