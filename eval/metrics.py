"""
Measurement instruments. Two things must be measured correctly or the headline
claim is unfalsifiable:

  flops_per_token(cfg): analytic FLOPs so that 'learning efficiency' is plotted
      against COMPUTE, not steps (which flatters multi-metric) and not wall-clock
      (which punishes an unoptimized kernel). Compute-matched loss curves are the
      only fair efficiency axis.

  effective_rank(att): participation-ratio rank of the attention matrix. The
      Geshkovski collapse predicts baseline rank falls with depth toward the
      low-rank Boolean limit; the T_int model should plateau at finite rank.
      This is the single most diagnostic figure and it is PREDICTED, not fitted.
"""
import math
import torch


def flops_per_token(cfg) -> float:
    """Analytic forward FLOPs per token (multiply-add counted as 2).

    Includes the extra cost of restored terms so efficiency comparisons are
    honest. Backward is ~2x forward; training step ~3x. We report forward and
    let the harness multiply.
    """
    L, H, d = cfg.n_layer, cfg.n_head, cfg.n_embd
    T = cfg.block_size
    hd = d // H

    # --- baseline per layer ---
    qkv = 2 * d * 3 * d                 # input projection
    attn_scores = 2 * d * T            # q@k^T  (per token, over T keys)
    attn_values = 2 * d * T            # att@v
    proj = 2 * d * d                   # output projection
    mlp = 2 * (2 * d * 4 * d)          # two matmuls in the 4x MLP
    per_layer = qkv + attn_scores + attn_values + proj + mlp

    extra = 0.0
    # --- multimetric: M low-rank corrections q@U, k@U, and (qU)@(kU)^T ---
    if getattr(cfg, "multimetric", False):
        M, r = cfg.n_observer, cfg.metric_rank
        qU = 2 * hd * r * H            # project q to r dims, all heads
        kU = 2 * hd * r * H
        corr = 2 * r * T * H          # (qU)@(kU)^T per token over T
        extra += M * (qU + kU + corr)
    # --- aniso: two dot products + an outer-product bias, cheap ---
    if getattr(cfg, "aniso", False) and cfg.aniso_strength != 0.0:
        extra += 2 * hd * H + 2 * T * H
    # --- temp: one elementwise add of noise, negligible but counted ---
    if getattr(cfg, "temp", 0.0) > 0.0:
        extra += d

    per_layer += extra
    head = 2 * d * cfg.vocab_size      # lm_head (amortized per token)
    return L * per_layer + head


def effective_rank(att: torch.Tensor, eps: float = 1e-12) -> float:
    """Participation-ratio effective rank of an attention matrix.

    att: (B, nh, T, T) softmaxed attention. We compute the effective rank of the
    averaged attention operator via its singular value spectrum:
        erank = (sum s_i)^2 / sum s_i^2     (participation ratio)
    A rank-1 (full collapse / single leader) operator gives erank -> 1.
    A uniform / high-rank operator gives erank -> T.
    """
    # average over batch and heads to get a representative operator
    A = att.mean(dim=(0, 1))            # (T, T)
    # singular values
    s = torch.linalg.svdvals(A.float())
    s = s[s > eps]
    if s.numel() == 0:
        return 0.0
    pr = (s.sum() ** 2) / (s.pow(2).sum() + eps)
    return float(pr.item())


def rank_profile(model, idx) -> list:
    """Effective rank at each layer for a batch. Returns [erank_layer0, ...].

    Run under no_grad in eval mode. This produces the rank-vs-depth curve that
    is the architecture's central mechanism made visible.
    """
    was_training = model.training
    model.eval()
    # Use a single sample: rank profile is a model property, not batch-dependent.
    # This avoids materialising 12 × (B, nh, T, T) att tensors in float32 at eval.
    single = idx[:1]
    device_type = "cuda" if single.device.type == "cuda" else "cpu"
    with torch.no_grad():
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16,
                            enabled=(single.device.type == "cuda")):
            model(single, return_attn=True)
        profile = [effective_rank(a) for a in model._last_attn if a is not None]
    if was_training:
        model.train()
    return profile


def estimate_mfu_flops(cfg, tokens_seen: int, train_step_factor: float = 3.0) -> float:
    """Total training FLOPs after `tokens_seen` tokens (fwd+bwd ~3x fwd)."""
    return flops_per_token(cfg) * tokens_seen * train_step_factor
