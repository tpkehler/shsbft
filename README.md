# SHS//BFT GPT — executing scaffold

A runnable testbed for the central claim of the SHS//BFT "Transformers as a
degenerate limit" subsection: that restoring three terms a standard transformer
discards — **per-observer Fisher–Rao relevance**, **quenched anisotropy**, and an
**intrinsic temperature** — can buy **learning efficiency and performance
simultaneously**, and that the gain is **attributable** to specific terms and
**conditional** on genuine metric diversity.

This is a scaffold, not a result. It is built so that the experiment can *fail*
visibly. Every instrument reports honestly; none manufactures the predicted
outcome.

## Why it is built this way

The headline claim — efficiency *and* performance at once — is easy to fake in
either direction (added structure that regularizes looks like a performance win
but is really slower convergence; added parameters look like a win but are just
capacity). The scaffold is therefore organized around **isolating the
mechanism**, not around making a number go up:

- **All-off == baseline, bit-for-bit.** Each restored term's OFF state is a
  mathematical no-op, enforced by `tests/test_equivalence.py`. Every later delta
  is thus attributable to a term, not to incidental code paths.
- **Efficiency is plotted against COMPUTE (analytic FLOPs)**, not steps (which
  flatters the more-expensive multimetric model) and not wall-clock (which
  punishes an unoptimized kernel). See `eval/metrics.py:flops_per_token`.
- **The control is a width-matched, equal-parameter baseline** (`trainer.py:
  width_matched_baseline`). A win must beat a plain model given the *same*
  parameter budget spent the ordinary way. This is the comparison most likely to
  kill the claim, so it runs early.
- **Diversity-conditionality is an experiment, not a footnote** (`eval/probes.py`,
  Stage 3). If the multimetric gain appears even when the learned metrics
  collapse to identical, it is a capacity artifact and the synthesis story is
  wrong.

## Mapping to the paper (`semantic_hilbert_space`, §"Transformers as a degenerate limit")

| Paper object | Code | Flag |
|---|---|---|
| Per-observer Fisher–Rao relevance `G_m` (Def. fisher_rao) | `_metric_logits` | `--multimetric` |
| Quenched anisotropy easy-axes `κ_i` (spectral DPT) | `kappa`, easy-axis penalty | `--aniso` |
| Intrinsic temperature `T_int` (FDT, eq:fdt) | noise on belief update | `--temp` |
| Geshkovski single-metric zero-T collapse limit | all-off config | baseline |
| Effective-rank collapse vs depth | `eval/metrics.py:rank_profile` | — |

## Kill-criteria (preregistered; evaluated by the runner)

- **K1 efficiency** — full model beats the width-matched baseline at equal
  compute, clearing the seed band. Else efficiency claim dead.
- **K2 performance** — full model beats the all-off baseline at convergence.
- **K3 conditionality** — the multimetric gain vanishes under metric collapse.
  Else it is a capacity artifact.
- **K4 anisotropy optimum** — val loss vs anisotropy strength is U-shaped (an
  interior optimum), as the capacity theory `σ_κ²/λ₁ = θ_c` predicts. A monotone
  curve falsifies it.
- **K5 rank plateau** — under `T_int` the effective-rank-vs-depth profile
  plateaus rather than collapsing toward the low-rank Boolean limit. This is the
  single most diagnostic figure and it is *predicted before training*.

A result inside the seed band is a **null result**. Everything is ≥5 seeds in
real runs; the plots are mean ± seed-spread.

## Layout

```
shsbft/
  model/gpt.py        toggleable transformer; all-off == baseline (the contract)
  eval/metrics.py     analytic FLOPs; effective-rank logger
  eval/probes.py      metric diversity; faithfulness probe; aniso sweep (K4)
  train/trainer.py    multi-seed harness; loss-vs-FLOPs; width-matched baseline
  train/ablation.py   the 8-corner cube + control; kill-criteria summary
  data/prepare.py     tiny synthetic (fast lattice) + real corpus tokenization
  scripts/run.py      sequences stages cheapest-killing-test-first
  tests/              equivalence + instrument tests
```

## Run

```bash
pip install -r requirements.txt
python -m shsbft.tests.test_equivalence          # the foundation must pass first

# tiny-data validation (CPU, minutes):
python -m shsbft.scripts.run --stage rank   --steps 400 --n_layer 8
python -m shsbft.scripts.run --stage lattice --steps 1000 --seeds 0 1 2 3 4

# real corpus (GPU): survivors of the tiny lattice only
python -m shsbft.scripts.run --stage all --real --device cuda \
    --steps 20000 --n_layer 12 --n_embd 768 --batch_size 64 --seeds 0 1 2 3 4
```

## Sequencing (the program)

1. **Stage 1 / K5** — rank-vs-temperature on tiny data. Cheapest, most
   diagnostic; an early visible win or kill.
2. **Stage 2 / K1,K2** — parameter-matched lattice. The comparison most likely
   to kill the claim, run before investing more compute.
3. **Stage 3 / K3** — diversity-conditionality. Free vs repulsion-regularized
   metrics; correlate realized diversity against the gain.
4. **Stage 4 / K4** — anisotropy sweep for the predicted interior optimum.
5. **Faithfulness** — Turpin-style perturbation probe (transparency as a number).
6. **Scale survivors to the real corpus.** Only pay for this if the tiny lattice
   survives.

## What "done" looks like

A compute-matched, parameter-matched figure in which the full model sits **below
and left** on loss-vs-FLOPs (efficiency) **while** scoring better on held-out
perplexity, the reasoning probe, and the faithfulness metric (performance +
transparency) — with the ablation cube showing that removing any one term
degrades the result toward baseline. The simultaneity, attributable to specific
terms and conditional on demonstrated diversity, is the proof. Any single axis is
dismissible.

## Honest limitations baked in

- This environment trains at toy scale on CPU only to validate the *pipeline*;
  the mechanism is a deep-network, real-data phenomenon. Toy verdicts hover at
  the seed band by design — the scaffold does not fake a win.
- The hard open problem the paper names — whether anisotropy and Fisher–Rao
  metrics can be *learned* efficiently by gradient descent, or need a free-energy
  training principle — is exactly what Stages 2–4 are built to answer, not assume.
