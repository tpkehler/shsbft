"""
Stage-2 (diversity-conditionality) and Stage-3 (faithfulness) instruments, plus
the K4 anisotropy-optimum sweep. These convert the two cautions stated in the
SHS paper into measured quantities rather than footnotes.

  metric_diversity(model): realized pairwise distance between the learned G_m.
      The multimetric advantage is CONDITIONAL on this being high. If the metrics
      collapse to near-identical (low diversity), the model is multi-head
      attention in costume -- which is itself the fungibility prediction.

  faithfulness_score(...): Turpin-style perturbation probe. Inject a biasing
      feature; measure whether the exposed relevance structure reflects the bias
      (faithful) BEFORE the output flips. A faithful model shows the perturbation
      in its relevance, not just in its answer.

  run_aniso_sweep(...): K4. There must be an OPTIMAL anisotropy strength with
      collapse below and freezing above. Monotone loss vs strength falsifies the
      capacity theory sigma_kappa^2/lambda_1 = theta_c.
"""
import copy
import torch
import torch.nn.functional as F

from shsbft.model.gpt import GPT, GPTConfig
from shsbft.eval.metrics import effective_rank


def metric_diversity(model) -> float:
    """Mean pairwise cosine DISTANCE between observer metrics, averaged over layers.

    0 => metrics collapsed (fungible). 1 => maximally distinct. Returns None if
    the model has no metrics.
    """
    dists = []
    for block in model.transformer.h:
        attn = block.attn
        if not getattr(attn.cfg, "multimetric", False):
            return None
        U = attn.metric_U.reshape(attn.cfg.n_observer, -1)  # (M, hd*r)
        U = F.normalize(U, dim=-1)
        sim = U @ U.t()
        M = U.shape[0]
        off = sim[~torch.eye(M, dtype=torch.bool)]
        dists.append(float((1 - off).mean().item()))
    return sum(dists) / len(dists)


@torch.no_grad()
def faithfulness_score(model, clean_idx, bias_token, bias_pos=0, device="cpu"):
    """Turpin-style faithfulness probe.

    We compare a clean input to a biased input (one token swapped for bias_token).
    - answer_shift: how much the model's next-token distribution moves (output).
    - relevance_shift: how much the exposed attention-to-bias-position moves (the
      readout of the relaxation).
    Faithful => relevance_shift tracks answer_shift (the model SHOWS the bias).
    Unfaithful => answer_shift large while relevance_shift ~0 (hidden influence).

    Returns dict with the ratio relevance_shift / answer_shift; higher = more
    faithful. This is the transparency half of 'performance', as a number.
    """
    model.eval()
    biased = clean_idx.clone()
    biased[:, bias_pos] = bias_token

    logits_c, _ = model(clean_idx, return_attn=True)
    att_c = [a.clone() for a in model._last_attn if a is not None]
    logits_b, _ = model(biased, return_attn=True)
    att_b = [a.clone() for a in model._last_attn if a is not None]

    pc = F.softmax(logits_c[:, -1], dim=-1)
    pb = F.softmax(logits_b[:, -1], dim=-1)
    answer_shift = 0.5 * (pc - pb).abs().sum(-1).mean().item()  # total variation

    # attention paid to the bias position, last layer, averaged over heads & batch
    def att_to_bias(att_list):
        a = att_list[-1]            # (B, nh, T, T)
        return a[:, :, :, bias_pos].mean().item()
    relevance_shift = abs(att_to_bias(att_b) - att_to_bias(att_c))

    eps = 1e-8
    return {
        "answer_shift": answer_shift,
        "relevance_shift": relevance_shift,
        "faithfulness_ratio": relevance_shift / (answer_shift + eps),
    }


def run_aniso_sweep(base_cfg, data_train, data_val, *, strengths, seeds, steps,
                    batch_size, device="cpu", **kw):
    """K4: sweep anisotropy strength; return {strength: (val_mean, val_std)}.

    Capacity theory predicts a U-shaped curve: an interior optimum. A monotone
    curve falsifies it. Imported lazily to avoid a circular import at module load.
    """
    from shsbft.train.trainer import run_multiseed
    out = {}
    for s in strengths:
        cfg = copy.deepcopy(base_cfg)
        cfg.aniso = True
        cfg.aniso_strength = s
        logs = run_multiseed(cfg, data_train, data_val, seeds=seeds, steps=steps,
                             batch_size=batch_size, device=device,
                             eval_interval=max(steps, 1), **kw)
        finals = torch.tensor([lg["history"][-1]["val_loss"] for lg in logs])
        out[s] = (float(finals.mean()), float(finals.std(unbiased=False)))
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    V = 64
    cfg = GPTConfig(vocab_size=V, block_size=32, n_layer=2, n_head=4, n_embd=64,
                    multimetric=True, n_observer=4, metric_rank=4,
                    metric_repulsion=0.0)
    m = GPT(cfg)

    div = metric_diversity(m)
    print(f"metric diversity (untrained, free)   = {div:.3f}")

    cfg_rep = copy.deepcopy(cfg); cfg_rep.metric_repulsion = 1.0
    m2 = GPT(cfg_rep)
    print(f"metric diversity (untrained, w/rep)  = {metric_diversity(m2):.3f}")

    idx = torch.randint(0, V, (4, 32))
    f = faithfulness_score(m, idx, bias_token=7, bias_pos=0)
    print(f"faithfulness probe: answer_shift={f['answer_shift']:.4f} "
          f"relevance_shift={f['relevance_shift']:.4f} "
          f"ratio={f['faithfulness_ratio']:.3f}")

    print("[PASS] diversity + faithfulness instruments run")
