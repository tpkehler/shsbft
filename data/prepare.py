"""
Data preparation. Three rungs, cheapest first:

  prepare_tiny()        synthetic Markov+motif corpus, CPU/minutes, vocab=256
  prepare_real()        real corpus via HuggingFace or local file (TinyStories default)
  prepare_owt()         OpenWebText, GPT-2 BPE, nanoGPT benchmark corpus
  make_synthetic_lattice()  convenience wrapper returning a single tensor (notebook use)

Three-rung ladder (stop climbing the moment a rung kills the claim):
  Rung 1  TinyStories  ~100-300M tokens, GPT-2 BPE.  Single-GPU-hours for
          the full 5-seed lattice (45 runs).  If K1^K2 null here, stop.
  Rung 2  OpenWebText  ~200M-1B token subset. Standard nanoGPT benchmark;
          baseline corner should track published OWT numbers (harness check).
  Rung 3  Faithfulness probe set (eval/faithfulness_eval.py) -- hundreds of
          constructed examples, not a training corpus.

All functions return 1-D LongTensors (train, val). Set vocab_size in the config
to match the corpus (50304 for GPT-2 BPE, 256 for byte/synthetic).
"""
import os
import torch


def prepare_tiny(vocab_size=256, n_tokens=200_000, seed=0, period=512):
    """Structured synthetic corpus with learnable long-range regularities.

    Not random noise: a base motif with periodic recurrence plus local Markov
    structure, so there is real signal a transformer can compress -- which is
    what makes loss curves separate. For pipeline validation and fast lattices.
    """
    g = torch.Generator().manual_seed(seed)
    # local Markov chain over a small alphabet
    trans = torch.softmax(torch.randn(vocab_size, vocab_size, generator=g) * 2, dim=-1)
    motif = torch.randint(0, vocab_size, (period,), generator=g)
    data = torch.empty(n_tokens, dtype=torch.long)
    prev = 0
    for i in range(n_tokens):
        if i % period < period // 4:
            data[i] = motif[i % period]          # recurring motif region
        else:
            data[i] = torch.multinomial(trans[prev], 1, generator=g).item()
        prev = int(data[i])
    n_val = n_tokens // 10
    return data[:-n_val], data[-n_val:]


def prepare_real(source="tinystories", path=None, max_tokens=200_000_000,
                 vocab_size=50304, cache_dir="shsbft/data/cache"):
    """Tokenize a real corpus.  Returns (train, val) 1-D LongTensors.

    source:
      'tinystories'  roneneldan/TinyStories via HF streaming, GPT-2 BPE.
                     Right first real corpus: small models learn genuine
                     competence; full 5-seed lattice fits in single-GPU-hours.
                     Subset: 100-300M tokens is plenty.
      'owt'          OpenWebText -- delegates to prepare_owt().
      'custom'       Local UTF-8 file; `path` must be provided.
    """
    if source == "owt":
        return prepare_owt(max_tokens=max_tokens, cache_dir=cache_dir)

    os.makedirs(cache_dir, exist_ok=True)

    if source == "tinystories":
        hf_dataset = "roneneldan/TinyStories"
        tag = f"tinystories_{max_tokens // 1_000_000}M"
    elif source == "custom":
        if path is None:
            raise ValueError("source='custom' requires path=<local text file>")
        hf_dataset = None
        tag = os.path.splitext(os.path.basename(path))[0]
    else:
        raise ValueError(f"Unknown source '{source}'. Choose: tinystories | owt | custom")

    cache = os.path.join(cache_dir, f"{tag}.pt")
    if os.path.exists(cache):
        data = torch.load(cache, weights_only=True)
    else:
        text = _load_text(path, hf_dataset, "train", max_chars=max_tokens * 5)
        ids = _encode(text, vocab_size)
        data = torch.tensor(ids[:max_tokens], dtype=torch.long)
        torch.save(data, cache)
        print(f"  cached {len(data):,} {source} tokens → {cache}")
    n_val = len(data) // 50
    return data[:-n_val], data[-n_val:]


def prepare_owt(max_tokens=200_000_000, cache_dir="shsbft/data/cache"):
    """OpenWebText via HuggingFace datasets, GPT-2 BPE (tiktoken). vocab_size=50304.

    nanoGPT reference: GPT-2-small (124M params) on the full ~9B-token OWT corpus
    reaches ~2.85 val loss after 300B token-steps.  For ablation comparison a
    200M-1B token subset is sufficient.  The 000-baseline corner should
    roughly track published nanoGPT-on-OWT numbers — if it doesn't, the
    training harness has a bug, not the architecture.

    Requires: pip install datasets tiktoken
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, f"owt_{max_tokens // 1_000_000}M.pt")

    if os.path.exists(cache):
        print(f"  loading cached OWT from {cache}")
        data = torch.load(cache, weights_only=True)
    else:
        try:
            from datasets import load_dataset
            import tiktoken
        except ImportError:
            raise RuntimeError(
                "OWT requires `datasets` and `tiktoken`.  "
                "Install: pip install datasets tiktoken")

        enc = tiktoken.get_encoding("gpt2")
        eot = enc.eot_token
        print(f"  streaming openwebtext (target {max_tokens:,} tokens)...")
        ds = load_dataset("openwebtext", split="train", streaming=True,
                          trust_remote_code=True)
        all_ids = []
        total = 0
        milestone = 10_000_000
        for ex in ds:
            ids = enc.encode_ordinary(ex["text"])
            ids.append(eot)
            all_ids.extend(ids)
            total += len(ids)
            if total >= milestone:
                print(f"    {total:,} tokens...")
                milestone += 10_000_000
            if total >= max_tokens:
                break

        data = torch.tensor(all_ids[:max_tokens], dtype=torch.long)
        torch.save(data, cache)
        print(f"  cached {len(data):,} OWT tokens → {cache}")

    n_val = len(data) // 50
    return data[:-n_val], data[-n_val:]


def make_synthetic_lattice(n_tokens=200_000, vocab_size=256, block_size=None, seed=0):
    """Convenience wrapper returning a single concatenated tensor (notebook use).

    block_size accepted for call-site compatibility but ignored (data is 1-D).
    Split manually: split = int(0.85 * len(data)); dtr, dva = data[:split], data[split:]
    """
    tr, va = prepare_tiny(vocab_size=vocab_size, n_tokens=n_tokens, seed=seed)
    return torch.cat([tr, va])


def _load_text(path, hf_dataset, split, max_chars):
    if path:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()[:max_chars]
    try:
        from datasets import load_dataset
        ds = load_dataset(hf_dataset, split=split, streaming=True)
        chunks, total = [], 0
        for ex in ds:
            t = ex.get("text", "") or ex.get("story", "")
            chunks.append(t); total += len(t)
            if total >= max_chars:
                break
        return "".join(chunks)[:max_chars]
    except Exception as e:
        raise RuntimeError(
            f"Could not load real corpus ({e}). Provide a local --data_path "
            f"text file, or `pip install datasets`.")


def _encode(text, vocab_size):
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return enc.encode_ordinary(text)
    except Exception:
        # byte-level fallback; set vocab_size>=256
        return list(text.encode("utf-8"))


if __name__ == "__main__":
    tr, va = prepare_tiny(vocab_size=128, n_tokens=20000)
    print(f"tiny: train={len(tr):,} val={len(va):,} vocab<=128 "
          f"unique={len(tr.unique())}")
    data = make_synthetic_lattice(n_tokens=10000, vocab_size=128)
    print(f"make_synthetic_lattice: {len(data):,} tokens combined")
    print("[PASS] tiny data prep works (real prep needs network/datasets)")
