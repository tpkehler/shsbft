"""
Data preparation. Two scales, per the program's sequencing:

  prepare_tiny():  a small structured corpus that converges in CPU/single-GPU
                   minutes, used to run the full ablation lattice many times for
                   variance. If the mechanism doesn't show here it won't show on
                   real data -- and you learned that 100x cheaper.

  prepare_real():  tokenize a real corpus (default: a HuggingFace streaming
                   dataset, or a local text file) for the survivors of the tiny
                   lattice. This is where the efficiency claim meets real language.

Both return 1-D LongTensors (train, val). The model is tokenizer-agnostic; set
vocab_size in the config to match.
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


def prepare_real(path=None, hf_dataset="roneneldan/TinyStories", split="train",
                 max_tokens=20_000_000, vocab_size=50304, cache_dir="shsbft/data/cache"):
    """Tokenize a real corpus. Tries GPT-2 BPE via tiktoken; falls back to bytes.

    If `path` is given, reads a local UTF-8 text file. Otherwise streams the HF
    dataset. Caches the token tensor. Returns (train, val).
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, "real_tokens.pt")
    if os.path.exists(cache):
        data = torch.load(cache)
    else:
        text = _load_text(path, hf_dataset, split, max_chars=max_tokens * 4)
        ids = _encode(text, vocab_size)
        data = torch.tensor(ids[:max_tokens], dtype=torch.long)
        torch.save(data, cache)
    n_val = len(data) // 50
    return data[:-n_val], data[-n_val:]


def _load_text(path, hf_dataset, split, max_chars):
    if path:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()[:max_chars]
    try:
        from datasets import load_dataset
        ds = load_dataset(hf_dataset, split=split, streaming=True)
        chunks, total = [], 0
        for ex in ds:
            t = ex.get("text", "")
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
    print("[PASS] tiny data prep works (real prep needs network/datasets)")
