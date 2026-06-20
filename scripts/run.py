#!/usr/bin/env python3
"""
Top-level runner. Sequences the program cheapest-killing-test-first:

  stage1  rank-vs-temperature on tiny data   (K5: most likely early win/kill)
  stage2  parameter-matched lattice          (K1/K2: most likely to kill claim)
  stage3  diversity-conditionality           (K3: is the gain conditional?)
  stage4  aniso sweep                         (K4: is there an optimum?)
  stage5  faithfulness probe                  (transparency half of performance)

Usage:
  python -m shsbft.scripts.run --stage rank   --device cpu  --steps 200
  python -m shsbft.scripts.run --stage lattice --device cuda --steps 2000 --real
  python -m shsbft.scripts.run --stage all

Real training: add --real (uses TinyStories) and run on GPU. Everything here
runs on CPU at tiny scale for validation.
"""
import argparse
import json

import torch

from shsbft.model.gpt import GPTConfig
from shsbft.data.prepare import prepare_tiny, prepare_real
from shsbft.train.trainer import train_one, run_multiseed
from shsbft.train.ablation import run_lattice, summarize, make_cfg, CORNERS
from shsbft.eval.probes import run_aniso_sweep, metric_diversity, faithfulness_score


def base_config(args):
    V = 50304 if args.real else 256
    return GPTConfig(vocab_size=V, block_size=args.block_size, n_layer=args.n_layer,
                     n_head=args.n_head, n_embd=args.n_embd,
                     n_observer=args.n_observer, metric_rank=args.metric_rank)


def get_data(args):
    if args.real:
        return prepare_real(path=args.data_path, vocab_size=50304)
    return prepare_tiny(vocab_size=256, n_tokens=args.n_tokens)


def stage_rank(args, cfg, dtr, dva):
    """K5: does T_int make the effective-rank profile plateau vs baseline collapse?"""
    print("\n=== STAGE 1: rank-vs-temperature (K5) ===")
    base = make_cfg(cfg, dict(temp=0.0))
    tempd = make_cfg(cfg, dict(temp=0.02))
    lb = train_one(base, dtr, dva, seed=0, steps=args.steps, batch_size=args.batch_size,
                   eval_interval=args.steps, device=args.device)
    lt = train_one(tempd, dtr, dva, seed=0, steps=args.steps, batch_size=args.batch_size,
                   eval_interval=args.steps, device=args.device)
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
                      device=args.device)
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
                   eval_interval=args.steps, device=args.device)
    lr = train_one(reg, dtr, dva, seed=0, steps=args.steps, batch_size=args.batch_size,
                   eval_interval=args.steps, device=args.device)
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
                            steps=args.steps, batch_size=args.batch_size, device=args.device)
    best = min(sweep.items(), key=lambda kv: kv[1][0])
    for s, (m, sd) in sweep.items():
        mark = "  <- best" if s == best[0] else ""
        print(f"  strength={s:<5}  val={m:.3f}±{sd:.3f}{mark}")
    interior = best[0] not in (strengths[0], strengths[-1])
    print(f"  K4 (interior optimum exists): {interior}")
    return {"sweep": {str(k): v for k, v in sweep.items()}, "K4_pass": interior}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all",
                   choices=["rank", "lattice", "diversity", "aniso", "all"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--real", action="store_true")
    p.add_argument("--data_path", default=None)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n_tokens", type=int, default=100_000)
    p.add_argument("--block_size", type=int, default=64)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_embd", type=int, default=128)
    p.add_argument("--n_observer", type=int, default=4)
    p.add_argument("--metric_rank", type=int, default=8)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    cfg = base_config(args)
    dtr, dva = get_data(args)
    print(f"data: train={len(dtr):,} val={len(dva):,}  device={args.device}")

    results = {}
    if args.stage in ("rank", "all"):
        results["rank"] = stage_rank(args, cfg, dtr, dva)
    if args.stage in ("lattice", "all"):
        results["lattice"] = stage_lattice(args, cfg, dtr, dva)
    if args.stage in ("diversity", "all"):
        results["diversity"] = stage_diversity(args, cfg, dtr, dva)
    if args.stage in ("aniso", "all"):
        results["aniso"] = stage_aniso(args, cfg, dtr, dva)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
