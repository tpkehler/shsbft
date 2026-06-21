"""
SHS//BFT GPT: a nanoGPT-class decoder in which the three restored terms
(anisotropy, intrinsic temperature, per-observer Fisher-Rao relevance) are
INDEPENDENTLY TOGGLEABLE.

Design contract (enforced by tests/test_equivalence.py):
    With cfg.aniso=False, cfg.temp=0.0, cfg.multimetric=False the forward pass
    is bit-for-bit identical to the plain baseline transformer. Every restored
    term is written so that its OFF state is a mathematical no-op, not an
    approximate one. This is what makes every later delta attributable to a
    specific term rather than to incidental code-path differences.

Mapping to the SHS//BFT paper (semantic_hilbert_space, sec. "Transformers as a
degenerate limit"):
    --multimetric  : per-observer Fisher-Rao relevance G_m  (Def. fisher_rao)
    --aniso        : quenched anisotropy easy-axes kappa_i  (spectral DPT)
    --temp         : intrinsic temperature T_int            (FDT / eq:fdt)
The baseline (all off) is the Geshkovski et al. single-metric, zero-temperature
collapse limit.
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    # --- baseline architecture ---
    vocab_size: int = 50304
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = False

    # --- restored term 1: per-observer Fisher-Rao relevance ---
    multimetric: bool = False
    n_observer: int = 4            # M: number of observer metrics
    metric_rank: int = 8          # low-rank perturbation rank for each G_m (cost control)
    metric_lr_mult: float = 1.0   # learning-rate multiplier for metric params

    # --- restored term 2: quenched anisotropy ---
    aniso: bool = False
    aniso_strength: float = 0.0   # lambda: easy-axis penalty weight (the theta_c knob)
    aniso_quenched: bool = True   # True => slow/frozen axes (quenched); False => annealed
    aniso_lr_mult: float = 0.01   # if quenched-but-trainable, axes move much slower

    # --- restored term 3: intrinsic temperature ---
    temp: float = 0.0             # T_int: injected noise scale (0.0 => exact baseline)

    # --- diversity regularization (Stage 2) ---
    metric_repulsion: float = 0.0  # penalty encouraging the G_m to stay distinct

    def head_dim(self) -> int:
        assert self.n_embd % self.n_head == 0
        return self.n_embd // self.n_head


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention with three optional restored terms.

    All-off path is the standard scaled-dot-product attention. Each term guards
    its own code with a config flag so the OFF graph contains none of its ops.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.hd = cfg.head_dim()

        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(
                1, 1, cfg.block_size, cfg.block_size
            ),
            persistent=False,
        )

        # ---- restored term 3 (multimetric): per-observer metrics G_m = I + U_m U_m^T ----
        # Parameterized as low-rank PD perturbations of identity, applied in the
        # query/key head space. M observers each carry a (hd x metric_rank) factor.
        if cfg.multimetric:
            M, hd, r = cfg.n_observer, self.hd, cfg.metric_rank
            # one metric per observer, broadcast across heads
            self.metric_U = nn.Parameter(0.02 * torch.randn(M, hd, r))
            # mixing weights that combine observer relevance fields by SYNTHESIS
            # (a learned, per-head convex-ish combination), not concat-collapse.
            self.observer_mix = nn.Parameter(torch.zeros(self.n_head, M))

        # ---- restored term 1 (aniso): quenched easy-axes in head space ----
        if cfg.aniso:
            # one easy-axis per head; quenched => low-LR or frozen (handled by optimizer groups)
            self.kappa = nn.Parameter(F.normalize(torch.randn(self.n_head, self.hd), dim=-1))
            if cfg.aniso_quenched and cfg.aniso_lr_mult == 0.0:
                self.kappa.requires_grad_(False)

    def _metric_logits(self, q, k):
        """Per-observer Fisher-Rao relevance, synthesized across observers.

        q,k : (B, nh, T, hd). Returns att logits (B, nh, T, T).
        Baseline single-metric is exactly recovered if multimetric is off (this
        method is only called when on).
        """
        B, nh, T, hd = q.shape
        M = self.cfg.n_observer
        # G_m = I + U_m U_m^T  =>  q^T G_m k = q^T k + (q U_m)(k U_m)^T
        base = q @ k.transpose(-2, -1)  # (B,nh,T,T) shared identity part
        # per-observer corrections
        mix = torch.softmax(self.observer_mix, dim=-1)  # (nh, M)
        corr = 0.0
        for m in range(M):
            U = self.metric_U[m]              # (hd, r)
            qU = q @ U                        # (B,nh,T,r)
            kU = k @ U                        # (B,nh,T,r)
            cm = qU @ kU.transpose(-2, -1)    # (B,nh,T,T)
            corr = corr + mix[:, m].view(1, nh, 1, 1) * cm
        return base + corr

    def forward(self, x, return_attn=False):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.cfg.n_embd, dim=2)
        q = q.reshape(B, T, self.n_head, self.hd).transpose(1, 2)  # (B,nh,T,hd)
        k = k.reshape(B, T, self.n_head, self.hd).transpose(1, 2)
        v = v.reshape(B, T, self.n_head, self.hd).transpose(1, 2)

        # Flash attention is available when:
        #   - standard dot-product attention only (no custom logits)
        #   - return_attn=False (rank profiling / faithfulness eval need the matrix)
        # All other cases fall through to the explicit O(T^2) path.
        _needs_custom_logits = self.cfg.multimetric or (
            self.cfg.aniso and self.cfg.aniso_strength != 0.0)
        _use_flash = (
            not _needs_custom_logits
            and not return_attn
            and hasattr(F, "scaled_dot_product_attention")
        )

        if _use_flash:
            # O(T) memory; uses CUDA flash attention or a fused CPU kernel.
            # Equivalent to softmax((QK^T/sqrt(d)) + causal_mask) V.
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=True,
            )
            att = None   # not materialised; rank profiling must use return_attn=True

        else:
            # ---- relevance computation ----
            if self.cfg.multimetric:
                att = self._metric_logits(q, k) / math.sqrt(self.hd)
            else:
                att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)  # baseline

            # ---- anisotropy: easy-axis bias on the value update ----
            if self.cfg.aniso and self.cfg.aniso_strength != 0.0:
                qk = (q * self.kappa.view(1, self.n_head, 1, self.hd)).sum(-1)  # (B,nh,T)
                kk = (k * self.kappa.view(1, self.n_head, 1, self.hd)).sum(-1)  # (B,nh,T)
                aniso_term = self.cfg.aniso_strength * (qk.unsqueeze(-1) * kk.unsqueeze(-2))
                att = att - aniso_term

            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v  # (B,nh,T,hd)

        # ---- intrinsic temperature: calibrated noise on the belief update ----
        if self.training and self.cfg.temp > 0.0:
            y = y + self.cfg.temp * torch.randn_like(y)

        y = y.transpose(1, 2).contiguous().reshape(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y, att  # att is None when flash path was used

    def metric_repulsion_loss(self):
        """Stage-2 diversity regularizer: keep the G_m distinct.

        Returns 0 if multimetric off or repulsion weight 0 (no graph contribution).
        """
        if not self.cfg.multimetric or self.cfg.metric_repulsion == 0.0:
            return x_zero()
        U = self.metric_U  # (M, hd, r)
        M = U.shape[0]
        # Gram of flattened metrics; penalize off-diagonal similarity
        flat = U.reshape(M, -1)
        flat = F.normalize(flat, dim=-1)
        sim = flat @ flat.t()  # (M,M)
        off = sim - torch.diag(torch.diagonal(sim))
        return self.cfg.metric_repulsion * (off ** 2).sum() / (M * (M - 1) + 1)


def x_zero():
    return torch.zeros((), requires_grad=False)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x, return_attn=False):
        a, att = self.attn(self.ln_1(x), return_attn=return_attn)
        x = x + a
        x = x + self.mlp(self.ln_2(x))
        return x, att


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            ln_f=nn.LayerNorm(cfg.n_embd, bias=cfg.bias),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying

        self.apply(self._init_weights)
        # nanoGPT-style scaled init on residual projections
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

        self._last_attn = []  # filled each forward for the rank logger

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, return_attn=False):
        B, T = idx.shape
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))

        self._last_attn = []
        for block in self.transformer.h:
            x, att = block(x, return_attn=return_attn)
            self._last_attn.append(att.detach() if att is not None else None)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
            )
            # add diversity regularizer if active
            rep = sum(b.attn.metric_repulsion_loss() for b in self.transformer.h)
            if isinstance(rep, torch.Tensor) and rep.requires_grad:
                loss = loss + rep
        return logits, loss

    # ---------- parameter groups for quenched anisotropy + metric LR ----------
    def param_groups(self, weight_decay, base_lr):
        decay, no_decay, slow, metric = [], [], [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "kappa" in n:
                slow.append(p)
            elif "metric_U" in n or "observer_mix" in n:
                metric.append(p)
            elif p.dim() >= 2:
                decay.append(p)
            else:
                no_decay.append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay, "lr": base_lr},
            {"params": no_decay, "weight_decay": 0.0, "lr": base_lr},
        ]
        if slow:
            groups.append({"params": slow, "weight_decay": 0.0,
                           "lr": base_lr * self.cfg.aniso_lr_mult})
        if metric:
            groups.append({"params": metric, "weight_decay": 0.0,
                           "lr": base_lr * self.cfg.metric_lr_mult})
        return groups

    @torch.no_grad()
    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n
