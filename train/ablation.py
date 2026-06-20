"""
The ablation lattice. This is the scientific deliverable: a cube whose corners
turn each restored term on/off independently, plus the parameter-matched
baseline control. The winning corner is meaningless without the cube, because
only the cube attributes any gain to a specific term.

Corners (term order: multimetric, aniso, temp):
    000  baseline (Geshkovski collapse limit)
    100  multimetric only
    010  aniso only
    001  temp only
    110, 101, 011  pairs
    111  full SHS//BFT model
plus:
    WM   width-matched all-off baseline (equal params to 111) -- the kill control

Kill-criteria (evaluated by summarize()):
  K1  full(111) must beat width-matched baseline at equal COMPUTE  -> else efficiency dead
  K2  full(111) must beat on val-loss at convergence               -> else performance dead
  K3  the gain must vanish under metric collapse (Stage 2)         -> else capacity artifact
  K4  aniso strength must show an optimum (run_aniso_sweep)        -> else capacity theory false
  K5  temp must make rank plateau vs baseline collapse             -> else mechanism absent
"""
import copy
from dataclasses import asdict

import torch

from shsbft.model.gpt import GPTConfig
from shsbft.train.trainer import run_multiseed, width_matched_baseline


CORNERS = {
    "000_baseline":   dict(multimetric=False, aniso=False, temp=0.0),
    "100_metric":     dict(multimetric=True,  aniso=False, temp=0.0),
    "010_aniso":      dict(multimetric=False, aniso=True,  temp=0.0, aniso_strength=0.1),
    "001_temp":       dict(multimetric=False, aniso=False, temp=0.01),
    "110_metric_aniso": dict(multimetric=True, aniso=True, temp=0.0, aniso_strength=0.1),
    "101_metric_temp":  dict(multimetric=True, aniso=False, temp=0.01),
    "011_aniso_temp":   dict(multimetric=False, aniso=True, temp=0.01, aniso_strength=0.1),
    "111_full":       dict(multimetric=True,  aniso=True,  temp=0.01, aniso_strength=0.1),
}


def make_cfg(base: GPTConfig, overrides: dict) -> GPTConfig:
    c = copy.deepcopy(base)
    for k, v in overrides.items():
        setattr(c, k, v)
    return c


def run_lattice(base_cfg, data_train, data_val, *, seeds, steps, batch_size,
                device="cpu", include_width_matched=True, **kw):
    """Run all 8 corners (+ width-matched control) across seeds.

    Returns {corner_name: [logs across seeds]}.
    """
    results = {}
    for name, ov in CORNERS.items():
        cfg = make_cfg(base_cfg, ov)
        results[name] = run_multiseed(cfg, data_train, data_val,
                                      seeds=seeds, steps=steps,
                                      batch_size=batch_size, device=device, **kw)
    if include_width_matched:
        full_cfg = make_cfg(base_cfg, CORNERS["111_full"])
        wm = width_matched_baseline(full_cfg)
        results["WM_width_matched"] = run_multiseed(
            wm, data_train, data_val, seeds=seeds, steps=steps,
            batch_size=batch_size, device=device, **kw)
    return results


# ----------------------------- variance + summary -----------------------------

def _final_val(logs):
    """Mean and spread of final val loss across seeds."""
    finals = [lg["history"][-1]["val_loss"] for lg in logs]
    t = torch.tensor(finals)
    return float(t.mean()), float(t.std(unbiased=False)), finals


def _loss_at_flops(logs, target_flops):
    """Interpolated val loss at a given compute budget, averaged over seeds."""
    vals = []
    for lg in logs:
        hist = lg["history"]
        fs = [h["train_flops"] for h in hist]
        ls = [h["val_loss"] for h in hist]
        # nearest checkpoint at or beyond target
        chosen = ls[-1]
        for f, l in zip(fs, ls):
            if f >= target_flops:
                chosen = l
                break
        vals.append(chosen)
    t = torch.tensor(vals)
    return float(t.mean()), float(t.std(unbiased=False))


def summarize(results):
    """Produce the kill-criteria verdicts. Returns a dict of verdicts + table."""
    table = {}
    for name, logs in results.items():
        m, s, _ = _final_val(logs)
        table[name] = {"val_mean": m, "val_std": s, "params": logs[0]["params"]}

    verdicts = {}

    # K1: efficiency -- full beats WM at the WM's final compute budget
    if "WM_width_matched" in results and "111_full" in results:
        wm_budget = results["WM_width_matched"][0]["history"][-1]["train_flops"]
        full_m, full_s = _loss_at_flops(results["111_full"], wm_budget)
        wm_m, wm_s = _loss_at_flops(results["WM_width_matched"], wm_budget)
        margin = wm_m - full_m  # positive => full is better (lower loss)
        band = full_s + wm_s
        verdicts["K1_efficiency"] = {
            "full_loss_at_wm_budget": full_m,
            "wm_loss_at_wm_budget": wm_m,
            "margin": margin,
            "seed_band": band,
            "pass": margin > band,  # must clear the seed noise band
        }

    # K2: performance -- full beats baseline(000) at convergence, clearing band
    if "111_full" in results and "000_baseline" in results:
        fm, fs, _ = _final_val(results["111_full"])
        bm, bs, _ = _final_val(results["000_baseline"])
        margin = bm - fm
        band = fs + bs
        verdicts["K2_performance"] = {
            "full_final": fm, "baseline_final": bm,
            "margin": margin, "seed_band": band,
            "pass": margin > band,
        }

    # attribution: does removing each term from 111 move it toward baseline?
    attribution = {}
    if "111_full" in results:
        full_m, _, _ = _final_val(results["111_full"])
        for term, drop in [("metric", "011_aniso_temp"),
                           ("aniso", "101_metric_temp"),
                           ("temp", "110_metric_aniso")]:
            if drop in results:
                drop_m, _, _ = _final_val(results[drop])
                # if dropping the term worsens loss, the term contributes
                attribution[term] = {"full": full_m, "without": drop_m,
                                     "contributes": drop_m > full_m}
    verdicts["attribution"] = attribution

    return {"table": table, "verdicts": verdicts}


if __name__ == "__main__":
    # smoke: run the full lattice on tiny structured data so loss actually moves.
    torch.manual_seed(0)
    V = 64
    # structured data: a repeating-ish pattern so there IS something to learn
    base = torch.randint(0, V, (200,))
    data = base.repeat(120)[:24000]
    dtr, dva = data[:18000], data[18000:]
    cfg = GPTConfig(vocab_size=V, block_size=32, n_layer=3, n_head=4, n_embd=64,
                    n_observer=3, metric_rank=4)
    res = run_lattice(cfg, dtr, dva, seeds=[0, 1], steps=80, batch_size=16,
                      eval_interval=40, device="cpu")
    summary = summarize(res)
    print("corner                 params     val_mean  val_std")
    for name, row in summary["table"].items():
        print(f"  {name:20s} {row['params']:8,d}  {row['val_mean']:7.3f}  {row['val_std']:6.3f}")
    print("\nverdicts:")
    for k, v in summary["verdicts"].items():
        if k == "attribution":
            for term, a in v.items():
                print(f"  attribution[{term}]: contributes={a['contributes']} "
                      f"(full {a['full']:.3f} vs without {a['without']:.3f})")
        else:
            print(f"  {k}: pass={v.get('pass')}  margin={v.get('margin'):+.4f} "
                  f"band={v.get('seed_band'):.4f}")
    print("\n[PASS] lattice runs end-to-end and emits kill-criteria verdicts")
